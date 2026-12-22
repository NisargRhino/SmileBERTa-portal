"""Phase 10.1: business metrics.

Every test seeds known rows and asserts the arithmetic, because a metrics
page that is quietly wrong is worse than no metrics page: it gets quoted in
a pitch.
"""
import datetime as dt
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_TMP = tempfile.mkdtemp(prefix='sb-metrics-test-')
os.environ['SB_SQLITE_PATH'] = os.path.join(_TMP, 'test.db')
os.environ.pop('DATABASE_URL', None)

import db                                             # noqa: E402
import metrics                                        # noqa: E402
from config import pricing as PRICING                 # noqa: E402


def ago(**kw):
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(**kw)).strftime('%Y-%m-%d %H:%M:%S')


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert 'sb-metrics-test-' in db.SQLITE_PATH, db.SQLITE_PATH
        db.init_db()
        db.run_migrations()

    def setUp(self):
        self.conn = db.connect()
        for t in ('usage_events', 'subscriptions', 'bert_messages', 'items', 'users'):
            self.conn.execute('DELETE FROM %s' % t)
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def user(self, created=None):
        uid = self.conn.insert(
            'INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)',
            ('u%d' % self.conn.one('SELECT COALESCE(MAX(id), 0) + 1 AS n FROM users')['n'],
             'x', created or ago(days=1)))
        self.conn.commit()
        return uid

    def used(self, uid, when=None, resource='prediction_tools'):
        self.conn.execute(
            'INSERT INTO usage_events (user_id, ident, resource, units, created_at) '
            'VALUES (?, ?, ?, 1, ?)', (uid, 'u:%d' % uid, resource, when or ago(hours=1)))
        self.conn.commit()

    def subscribe(self, uid, plan='researcher', status='active', updated=None):
        self.conn.execute(
            'INSERT INTO subscriptions (user_id, plan, status, updated_at) '
            'VALUES (?, ?, ?, ?)', (uid, plan, status, updated or ago(days=1)))
        self.conn.commit()


class Parsing(unittest.TestCase):
    def test_parses_the_timestamp_shapes_both_engines_produce(self):
        for text in ('2026-12-22 10:19:19', '2026-12-22T10:19:19',
                     '2026-12-22 10:19:19.711124', '2026-12-22'):
            self.assertIsNotNone(metrics._parse(text), text)

    def test_unparseable_input_is_none_not_a_crash(self):
        for bad in (None, '', 'not a date', 12345):
            self.assertIsNone(metrics._parse(bad) if not isinstance(bad, int)
                              else metrics._parse(str(bad)) or None)

    def test_naive_datetimes_are_treated_as_utc(self):
        got = metrics._parse(dt.datetime(2026, 12, 22, 10, 0, 0))
        self.assertIsNotNone(got.tzinfo)


class Activation(Base):
    def test_a_run_inside_the_window_activates(self):
        uid = self.user(created=ago(hours=10))
        self.used(uid, when=ago(hours=9))
        a = metrics.activation(self.conn)
        self.assertEqual(a['activated'], 1)
        self.assertEqual(a['percent'], 100.0)

    def test_a_run_after_the_window_does_not(self):
        uid = self.user(created=ago(days=5))
        self.used(uid, when=ago(hours=1))       # 5 days later, outside 24h
        a = metrics.activation(self.conn)
        self.assertEqual(a['activated'], 0)
        self.assertEqual(a['percent'], 0.0)

    def test_no_users_gives_none_not_zero_percent(self):
        a = metrics.activation(self.conn)
        self.assertEqual(a['users'], 0)
        self.assertIsNone(a['percent'],
                          'no users means undefined, not 0% activation')

    def test_mixed_cohort_percentage(self):
        for _ in range(3):
            uid = self.user(created=ago(hours=5))
            self.used(uid, when=ago(hours=4))
        self.user(created=ago(hours=5))
        a = metrics.activation(self.conn)
        self.assertEqual(a['users'], 4)
        self.assertEqual(a['activated'], 3)
        self.assertEqual(a['percent'], 75.0)


class WeeklyActive(Base):
    def test_counts_distinct_users_in_the_window(self):
        a = self.user()
        self.used(a, when=ago(days=1))
        self.used(a, when=ago(days=2))
        b = self.user()
        self.used(b, when=ago(days=3))
        self.assertEqual(metrics.weekly_active(self.conn), 2)

    def test_ignores_runs_older_than_the_window(self):
        uid = self.user()
        self.used(uid, when=ago(days=30))
        self.assertEqual(metrics.weekly_active(self.conn), 0)

    def test_anonymous_usage_is_not_counted_as_a_user(self):
        self.conn.execute(
            'INSERT INTO usage_events (user_id, ident, resource, units, created_at) '
            'VALUES (NULL, ?, ?, 1, ?)', ('ip:1.2.3.4', 'prediction_tools', ago(days=1)))
        self.conn.commit()
        self.assertEqual(metrics.weekly_active(self.conn), 0)


class Revenue(Base):
    def test_mrr_sums_monthly_prices(self):
        self.subscribe(self.user(), 'researcher')
        self.subscribe(self.user(), 'researcher')
        self.subscribe(self.user(), 'lab')
        expected = 2 * PRICING.TIERS['researcher']['price_monthly'] \
            + PRICING.TIERS['lab']['price_monthly']
        self.assertAlmostEqual(metrics.mrr(self.conn)['total'], expected, places=2)

    def test_cancelled_subscriptions_do_not_count_as_revenue(self):
        self.subscribe(self.user(), 'researcher', status='canceled')
        self.assertEqual(metrics.mrr(self.conn)['total'], 0.0)

    def test_past_due_still_counts_during_grace(self):
        self.subscribe(self.user(), 'researcher', status='past_due')
        self.assertGreater(metrics.mrr(self.conn)['total'], 0)

    def test_free_plan_rows_are_not_revenue(self):
        self.subscribe(self.user(), 'free')
        self.assertEqual(metrics.mrr(self.conn)['total'], 0.0)

    def test_conversion_is_paid_over_all_users(self):
        paid = self.user()
        self.subscribe(paid, 'researcher')
        for _ in range(3):
            self.user()
        c = metrics.conversion(self.conn)
        self.assertEqual(c['users'], 4)
        self.assertEqual(c['paid'], 1)
        self.assertEqual(c['percent'], 25.0)

    def test_conversion_with_no_users_is_none(self):
        self.assertIsNone(metrics.conversion(self.conn)['percent'])


class Churn(Base):
    def test_recent_cancellations_count(self):
        self.subscribe(self.user(), 'researcher', status='canceled', updated=ago(days=3))
        self.subscribe(self.user(), 'researcher', status='active')
        ch = metrics.churn(self.conn)
        self.assertEqual(ch['lost'], 1)
        self.assertEqual(ch['base'], 2)
        self.assertEqual(ch['percent'], 50.0)

    def test_old_cancellations_fall_out_of_the_window(self):
        self.subscribe(self.user(), 'researcher', status='canceled', updated=ago(days=90))
        self.assertEqual(metrics.churn(self.conn)['lost'], 0)

    def test_no_subscriptions_gives_none(self):
        self.assertIsNone(metrics.churn(self.conn)['percent'])


class UnitEconomics(Base):
    def spend(self, usd, when=None):
        # ident, day and model are all NOT NULL on this table.
        stamp = when or ago(days=1)
        self.conn.execute(
            'INSERT INTO bert_messages (ident, day, model, cost_usd, created_at) '
            'VALUES (?, ?, ?, ?, ?)',
            ('u:test', stamp[:10], 'claude-sonnet-5-5', usd, stamp))
        self.conn.commit()

    def test_spend_sums_the_ledger(self):
        self.spend(0.01)
        self.spend(0.02)
        s = metrics.bert_spend(self.conn)
        self.assertAlmostEqual(s['usd'], 0.03, places=4)
        self.assertEqual(s['messages'], 2)
        self.assertAlmostEqual(s['per_message'], 0.015, places=4)

    def test_old_spend_is_outside_the_window(self):
        self.spend(5.0, when=ago(days=60))
        self.assertEqual(metrics.bert_spend(self.conn)['usd'], 0.0)

    def test_no_messages_gives_none_per_message_not_a_divide_by_zero(self):
        self.assertIsNone(metrics.bert_spend(self.conn)['per_message'])

    def test_gross_margin_is_revenue_minus_measured_spend(self):
        uid = self.user()
        self.subscribe(uid, 'researcher')        # 9.00
        self.used(uid)
        self.spend(0.90)
        u = metrics.unit_economics(self.conn)
        self.assertAlmostEqual(u['mrr'], 9.00, places=2)
        self.assertAlmostEqual(u['gross_margin_percent'], 90.0, places=1)

    def test_no_revenue_gives_no_margin_rather_than_minus_infinity(self):
        self.spend(1.0)
        self.assertIsNone(metrics.unit_economics(self.conn)['gross_margin_percent'])

    def test_no_active_users_gives_no_cost_per_user(self):
        self.spend(1.0)
        self.assertIsNone(metrics.unit_economics(self.conn)['cost_per_active_user'])


class Funnel(Base):
    def test_steps_descend_and_report_both_ratios(self):
        a, b, c = self.user(), self.user(), self.user()
        self.used(a)
        self.used(b)
        self.conn.insert('INSERT INTO items (user_id, kind, name, data) VALUES (?, ?, ?, ?)',
                         (a, 'molecule', 'x', '{}'))
        self.subscribe(a, 'researcher')
        self.conn.commit()
        f = metrics.funnel(self.conn)
        self.assertEqual([s['count'] for s in f], [3, 2, 1, 1])
        self.assertEqual(f[0]['of_total'], 100.0)
        self.assertEqual(f[1]['of_previous'], 66.7)

    def test_empty_database_does_not_divide_by_zero(self):
        for step in metrics.funnel(self.conn):
            self.assertEqual(step['count'], 0)
            self.assertIsNone(step['of_total'])


class SignupsPerWeek(Base):
    def test_every_week_in_the_window_appears_even_when_empty(self):
        rows = metrics.signups_per_week(self.conn, weeks=6)
        self.assertGreaterEqual(len(rows), 6)
        self.assertTrue(all(r['signups'] == 0 for r in rows))

    def test_a_signup_lands_in_a_bucket(self):
        self.user(created=ago(days=2))
        rows = metrics.signups_per_week(self.conn, weeks=4)
        self.assertEqual(sum(r['signups'] for r in rows), 1)

    def test_weeks_are_in_chronological_order(self):
        rows = metrics.signups_per_week(self.conn, weeks=8)
        weeks = [r['week'] for r in rows]
        self.assertEqual(weeks, sorted(weeks))


class Summary(Base):
    def test_summary_runs_on_an_empty_database(self):
        s = metrics.summary(self.conn)
        for key in ('signups_per_week', 'activation', 'weekly_active', 'conversion',
                    'mrr', 'churn', 'bert_spend', 'unit_economics', 'funnel',
                    'definitions'):
            self.assertIn(key, s)

    def test_every_headline_metric_has_a_written_definition(self):
        d = metrics.DEFINITIONS
        for key in ('signups', 'activation', 'weekly_active', 'conversion',
                    'mrr', 'churn', 'cost_per_user', 'gross_margin'):
            self.assertIn(key, d)
            self.assertTrue(d[key].strip())

    def test_summary_is_json_serialisable(self):
        import json
        json.dumps(metrics.summary(self.conn))


if __name__ == '__main__':
    unittest.main(verbosity=2)
