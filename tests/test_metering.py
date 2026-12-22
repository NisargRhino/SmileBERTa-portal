#!/usr/bin/env python3
"""Metering: limits, pooling, period boundaries, and failing closed.

The brief: "Limits that fail open cost real money." These run against a real
SQLite database in a temporary directory, so the SQL is exercised rather than
mocked. No network, no SDK.

    python3 tests/test_metering.py
"""
import importlib
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import pricing as P                                    # noqa: E402


class MeteringCase(unittest.TestCase):
    """Each test gets its own database file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ['SB_SQLITE_PATH'] = os.path.join(self._tmp.name, 'meter.db')
        os.environ.pop('DATABASE_URL', None)
        import db
        importlib.reload(db)
        self.db = db
        db.init_db()
        import entitlements
        importlib.reload(entitlements)
        self.ent = entitlements
        self.ent._cache.clear()

    def tearDown(self):
        os.environ.pop('SB_SQLITE_PATH', None)
        self._tmp.cleanup()

    def make_user(self, name='someone'):
        with self.db.connect() as conn:
            uid = conn.insert('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                              (name, 'x'))
            conn.commit()
        return {'id': uid, 'username': name}

    def subscribe(self, plan, user_id=None, org_id=None, days_ago=3):
        start = datetime.now(timezone.utc) - timedelta(days=days_ago)
        with self.db.connect() as conn:
            conn.execute(
                'INSERT INTO subscriptions (user_id, org_id, plan, status, '
                'current_period_start, current_period_end) VALUES (?, ?, ?, ?, ?, ?)',
                (user_id, org_id, plan, 'active', start, start + timedelta(days=30)))
            conn.commit()
        self.ent._cache.clear()


class Limits(MeteringCase):
    def test_free_plan_by_default(self):
        ent = self.ent.get_entitlements(user_id=None)
        self.assertEqual(ent['plan'], 'free')
        self.assertEqual(ent['limits']['bert_messages_per_month'],
                         P.TIERS['free']['bert_messages_per_month'])

    def test_allowance_is_consumed_and_then_denied(self):
        ident = 'client:abc'
        limit = P.TIERS['free']['docking_jobs_per_month']
        for i in range(limit):
            self.ent.check(self.ent.DOCKING, ident)
            self.ent.record(self.ent.DOCKING, ident)
        st = self.ent.state(self.ent.DOCKING, ident)
        self.assertEqual(st['used'], limit)
        self.assertEqual(st['remaining'], 0)
        self.assertFalse(st['allowed'])
        with self.assertRaises(self.ent.LimitExceeded):
            self.ent.check(self.ent.DOCKING, ident)

    def test_warns_at_eighty_percent(self):
        ident = 'client:warn'
        limit = P.TIERS['free']['docking_jobs_per_month']
        for _ in range(int(limit * 0.8)):
            self.ent.record(self.ent.DOCKING, ident)
        self.assertTrue(self.ent.state(self.ent.DOCKING, ident)['warn'])

    def test_a_paid_plan_raises_the_cap(self):
        user = self.make_user('paid')
        self.subscribe('researcher', user_id=user['id'])
        st = self.ent.state(self.ent.BERT, 'user:%s' % user['id'], user=user)
        self.assertEqual(st['limit'], P.TIERS['researcher']['bert_messages_per_month'])
        self.assertEqual(st['plan'], 'researcher')

    def test_unlimited_fields_are_unlimited(self):
        user = self.make_user('unl')
        self.subscribe('researcher', user_id=user['id'])
        ent = self.ent.get_entitlements(user)
        self.assertIsNone(ent['limits']['saved_sessions'])

    def test_usage_is_per_identity(self):
        for _ in range(P.TIERS['free']['docking_jobs_per_month']):
            self.ent.record(self.ent.DOCKING, 'client:one')
        self.assertFalse(self.ent.state(self.ent.DOCKING, 'client:one')['allowed'])
        self.assertTrue(self.ent.state(self.ent.DOCKING, 'client:two')['allowed'])

    def test_overage_grant_extends_the_cap(self):
        user = self.make_user('over')
        ident = 'user:%s' % user['id']
        limit = P.TIERS['free']['docking_jobs_per_month']
        for _ in range(limit):
            self.ent.record(self.ent.DOCKING, ident, user=user)
        self.assertFalse(self.ent.state(self.ent.DOCKING, ident, user=user)['allowed'])
        with self.db.connect() as conn:
            conn.execute('INSERT INTO overage_grants (user_id, resource, units) '
                         'VALUES (?, ?, ?)', (user['id'], self.ent.DOCKING, 100))
            conn.commit()
        self.ent._cache.clear()
        st = self.ent.state(self.ent.DOCKING, ident, user=user)
        self.assertTrue(st['allowed'])
        self.assertEqual(st['granted'], 100)


class Pooling(MeteringCase):
    def test_lab_usage_pools_across_the_org(self):
        a = self.make_user('a')
        b = self.make_user('b')
        with self.db.connect() as conn:
            org_id = conn.insert('INSERT INTO orgs (name, owner_id, seats) VALUES (?, ?, ?)',
                                 ('Test Lab', a['id'], 10))
            for u in (a, b):
                conn.execute('INSERT INTO org_members (org_id, user_id) VALUES (?, ?)',
                             (org_id, u['id']))
            conn.commit()
        self.subscribe('lab', org_id=org_id)

        ent_a = self.ent.get_entitlements(a)
        self.assertTrue(ent_a['pooled'])
        self.assertEqual(ent_a['plan'], 'lab')

        self.ent.record(self.ent.DOCKING, 'user:%s' % a['id'], user=a, units=7)
        self.ent._cache.clear()
        # b sees a's usage, because the allowance is the org's.
        st_b = self.ent.state(self.ent.DOCKING, 'user:%s' % b['id'], user=b)
        self.assertEqual(st_b['used'], 7)
        self.assertTrue(st_b['pooled'])


class Periods(MeteringCase):
    def test_period_follows_the_subscription_anniversary(self):
        user = self.make_user('anniv')
        self.subscribe('researcher', user_id=user['id'], days_ago=20)
        ent = self.ent.get_entitlements(user)
        age = (datetime.now(timezone.utc) - ent['period_start']).days
        self.assertGreaterEqual(age, 19)
        self.assertLessEqual(age, 21)

    def test_usage_before_the_period_start_does_not_count(self):
        user = self.make_user('old')
        self.subscribe('researcher', user_id=user['id'], days_ago=5)
        ident = 'user:%s' % user['id']
        old = datetime.now(timezone.utc) - timedelta(days=40)
        with self.db.connect() as conn:
            conn.execute(
                'INSERT INTO usage_events (user_id, ident, resource, units, created_at) '
                'VALUES (?, ?, ?, ?, ?)', (user['id'], ident, self.ent.BERT, 500, old))
            conn.commit()
        self.ent._cache.clear()
        self.assertEqual(self.ent.state(self.ent.BERT, ident, user=user)['used'], 0)

    def test_daily_resources_use_a_day_window(self):
        self.assertEqual(self.ent.LIMIT_FIELDS[self.ent.PREDICTION][1], 'day')
        ident = 'client:daily'
        yesterday = datetime.now(timezone.utc) - timedelta(days=1, hours=1)
        with self.db.connect() as conn:
            conn.execute(
                'INSERT INTO usage_events (ident, resource, units, created_at) '
                'VALUES (?, ?, ?, ?)', (ident, self.ent.PREDICTION, 40, yesterday))
            conn.commit()
        self.ent._cache.clear()
        self.assertEqual(self.ent.state(self.ent.PREDICTION, ident)['used'], 0)


class FailsClosed(MeteringCase):
    """The brief: an open meter is an unbounded bill."""

    def _break_the_ledger(self):
        real = self.ent.used

        def boom(*a, **k):
            raise RuntimeError('ledger down')
        self.ent.used = boom
        self.addCleanup(lambda: setattr(self.ent, 'used', real))

    def test_cost_bearing_resources_fail_closed(self):
        self._break_the_ledger()
        for resource in (self.ent.BERT, self.ent.DOCKING, self.ent.API_CALLS):
            with self.assertRaises(self.ent.MeterUnavailable, msg=resource):
                self.ent.check(resource, 'client:x')

    def test_zero_cost_resources_fail_open_but_say_so(self):
        """A database blip must not take free tools down for no saving."""
        self._break_the_ledger()
        st = self.ent.state(self.ent.PREDICTION, 'client:x')
        self.assertTrue(st['allowed'])
        self.assertTrue(st.get('degraded'))

    def test_the_exception_list_is_only_zero_cost_resources(self):
        self.assertEqual(self.ent.ZERO_MARGINAL_COST, {self.ent.PREDICTION})


class Summary(MeteringCase):
    def test_summary_covers_every_metered_resource(self):
        out = self.ent.summary('client:sum')
        self.assertEqual(sorted(out['resources']), sorted(self.ent.LIMIT_FIELDS))
        self.assertEqual(out['plan'], 'free')

    def test_summary_is_json_safe(self):
        import json
        json.dumps(self.ent.summary('client:json'))


class RouteCoverage(unittest.TestCase):
    """Every route that costs money must carry the decorator."""

    def test_cost_bearing_routes_are_metered(self):
        src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
        must = ['/dock', '/dock/validate', '/predict_fragment', '/classify_smiles',
                '/pharmacophore', '/admet', '/combine']
        for path in must:
            i = src.find("@app.route('%s', methods=" % path)
            self.assertNotEqual(i, -1, 'route %s vanished' % path)
            window = src[i:i + 260]
            self.assertIn('@metered(', window, '%s is not metered' % path)

    def test_max_mode_checks_its_own_allowance(self):
        """The free tier allows zero Max messages, so total messages is not enough."""
        src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
        i = src.index('def bert_chat():')
        head = src[i:src.index('return Response(', i)]
        self.assertIn('entitlements.BERT_LARGE', head)
        self.assertEqual(P.TIERS['free']['large_model_messages_per_month'], 0)

    def test_bert_is_metered_before_the_stream_opens(self):
        """Once SSE has started there is no way to answer with a 429."""
        src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
        i = src.index("def bert_chat():")
        head = src[i:src.index('return Response(', i)]
        self.assertIn('entitlements.check(entitlements.BERT', head)
        self.assertLess(head.index('entitlements.check'), head.index('bert.run'))


class BillingLifecycle(MeteringCase):
    """Phase 5.3: what a payment state actually entitles someone to."""

    def _sub(self, plan='researcher', status='active', period_end_days=20,
             updated_days_ago=0):
        now = datetime.now(timezone.utc)
        with self.db.connect() as conn:
            conn.execute(
                'INSERT INTO subscriptions (user_id, plan, status, '
                'current_period_start, current_period_end, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (self.user['id'], plan, status, now - timedelta(days=10),
                 now + timedelta(days=period_end_days),
                 now - timedelta(days=updated_days_ago)))
            conn.commit()
        self.ent._cache.clear()

    def setUp(self):
        super().setUp()
        self.user = self.make_user('payer')

    def test_active_gets_the_plan(self):
        self._sub(status='active')
        self.assertEqual(self.ent.get_entitlements(self.user)['plan'], 'researcher')

    def test_past_due_keeps_access_during_the_grace_period(self):
        """Cutting someone off on the first failed charge loses the retry."""
        self._sub(status='past_due', updated_days_ago=2)
        ent = self.ent.get_entitlements(self.user)
        self.assertEqual(ent['plan'], 'researcher')
        self.assertTrue(ent['payment_problem'])

    def test_past_due_falls_back_after_the_grace_period(self):
        self._sub(status='past_due', updated_days_ago=self.ent.GRACE_DAYS + 2)
        self.assertEqual(self.ent.get_entitlements(self.user)['plan'], 'free')

    def test_cancelled_keeps_access_until_the_period_ends(self):
        """They paid for the period. It runs out when it runs out."""
        self._sub(status='canceled', period_end_days=9)
        self.assertEqual(self.ent.get_entitlements(self.user)['plan'], 'researcher')

    def test_cancelled_drops_to_free_after_the_period(self):
        self._sub(status='canceled', period_end_days=-1)
        ent = self.ent.get_entitlements(self.user)
        self.assertEqual(ent['plan'], 'free')
        self.assertTrue(ent['downgraded'])

    def test_downgrade_never_deletes_saved_work(self):
        """The brief: never delete their data on downgrade."""
        with self.db.connect() as conn:
            conn.execute('INSERT INTO items (user_id, kind, name, data) '
                         'VALUES (?, ?, ?, ?)',
                         (self.user['id'], 'molecule', 'keepme', '{}'))
            conn.commit()
        self._sub(status='canceled', period_end_days=-5)
        self.assertEqual(self.ent.get_entitlements(self.user)['plan'], 'free')
        with self.db.connect() as conn:
            row = conn.one('SELECT name FROM items WHERE user_id = ?', (self.user['id'],))
        self.assertEqual(row['name'], 'keepme')

    def test_unknown_status_is_not_trusted(self):
        self._sub(status='something_new')
        self.assertEqual(self.ent.get_entitlements(self.user)['plan'], 'free')


class Webhooks(MeteringCase):
    """Phase 5.2. Stripe retries, so a double grant is a real bug."""

    def setUp(self):
        super().setUp()
        import billing
        importlib.reload(billing)
        self.billing = billing

    def test_an_event_is_processed_once(self):
        self.assertFalse(self.billing._already_seen('evt_1'))
        self.assertTrue(self.billing._already_seen('evt_1'))
        self.assertFalse(self.billing._already_seen('evt_2'))

    def test_duplicate_delivery_is_ignored(self):
        event = {'id': 'evt_dup', 'type': 'invoice.paid',
                 'data': {'object': {'amount_paid': 900}}}
        first = self.billing.handle(event)
        second = self.billing.handle(event)
        self.assertTrue(first.get('ok'))
        self.assertIn('duplicate', second)

    def test_a_pack_is_granted_once_not_twice(self):
        user = self.make_user('packbuyer')
        event = {'id': 'evt_pack', 'type': 'checkout.session.completed',
                 'data': {'object': {'mode': 'payment', 'metadata': {
                     'smileberta_user_id': str(user['id']), 'pack': 'bert_100'}}}}
        self.billing.handle(event)
        self.billing.handle(event)
        with self.db.connect() as conn:
            rows = conn.all('SELECT units FROM overage_grants WHERE user_id = ?',
                            (user['id'],))
        self.assertEqual(len(rows), 1, 'a retried webhook granted the pack twice')
        self.assertEqual(rows[0]['units'], 100)

    def test_unhandled_event_types_are_ignored(self):
        out = self.billing.handle({'id': 'evt_x', 'type': 'customer.created',
                                   'data': {'object': {}}})
        self.assertIn('ignored', out)

    def test_webhook_requires_a_secret(self):
        """An unverified event must never be trusted."""
        self.billing.WEBHOOK_SECRET = ''
        with self.assertRaises(self.billing.BillingError):
            self.billing.verify(b'{}', 'sig')

    def test_dark_without_a_key(self):
        self.billing.SECRET_KEY = ''
        st = self.billing.available()
        self.assertFalse(st['available'])
        self.assertEqual(st['reason'], 'no_key')
        self.assertTrue(st['message'])

    def test_no_card_form_anywhere_in_the_frontend(self):
        """Card data must never touch this server."""
        import re
        root = os.path.join(ROOT, 'frontend')
        bad = re.compile(r'card[-_]?number|cardnumber|cvc|cvv', re.I)
        for folder, _dirs, files in os.walk(root):
            for f in files:
                if not f.endswith(('.html', '.js')):
                    continue
                path = os.path.join(folder, f)
                with open(path, encoding='utf-8', errors='replace') as fh:
                    text = fh.read()
                self.assertIsNone(bad.search(text),
                                  'possible card field in %s' % os.path.relpath(path, ROOT))



if __name__ == '__main__':
    unittest.main(verbosity=2)
