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


if __name__ == '__main__':
    unittest.main(verbosity=2)
