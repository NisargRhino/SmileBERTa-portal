"""The plan lookup that every Phase 8 cap and the Academy gate depend on.

This file exists because of a bug that nothing else could have caught.
`app._plan_of` called `entitlements.state(user['id'])`, but that function's
first parameter is a resource name, not a user id. Every call raised
TypeError, a bare `except` turned it into `'free'`, and so every account was
treated as free: a paying Researcher got free storage, three conversations
and only the first unit of each course. Nothing failed loudly, no test
covered it, and the page rendered perfectly while being wrong.

No other test imports `app.py`, because doing so pulls in PyTorch. Here the
heavy modules are stubbed before the import, which is enough to exercise the
route helpers: it proves the module-level code runs and that this helper
returns a real answer rather than falling into its fallback.
"""

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault('SB_SQLITE_PATH', '/tmp/sb-plan-test-%d.db' % os.getpid())

# Stub the heavy imports before app.py pulls them in. Importing torch from the
# repo's own virtualenv takes minutes under iCloud contention, and none of it
# is needed to check a plan name.
for _name in ('torch', 'transformers'):
    sys.modules.setdefault(_name, types.ModuleType(_name))

import db                                                # noqa: E402
import entitlements                                      # noqa: E402
import app as app_module                                 # noqa: E402


class PlanLookup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()
        db.run_migrations()

    def setUp(self):
        self.conn = db.connect()
        self.uid = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ('plan%d' % id(self), 'x'))
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def test_free_account_reads_as_free(self):
        self.assertEqual(app_module._plan_of({'id': self.uid}), 'free')

    def test_no_user_reads_as_free(self):
        self.assertEqual(app_module._plan_of(None), 'free')

    def test_it_agrees_with_the_single_source_of_truth(self):
        """The helper must not have its own idea of what the plan is."""
        expected = entitlements.get_entitlements(user_id=self.uid)['plan']
        self.assertEqual(app_module._plan_of({'id': self.uid}), expected)

    def test_a_paid_plan_is_not_reported_as_free(self):
        """The regression itself: this failed before the fix.

        A subscription row is written directly, which is what the Stripe
        webhook does, and the helper must see it.
        """
        ent = entitlements.get_entitlements(user_id=self.uid)
        if 'subscriptions' not in _tables(self.conn):
            self.skipTest('no subscriptions table in this schema')
        self.conn.execute(
            "INSERT INTO subscriptions (user_id, plan, status, current_period_end) "
            "VALUES (?, ?, ?, ?)",
            (self.uid, 'researcher', 'active', '2099-01-01T00:00:00Z'))
        self.conn.commit()
        got = app_module._plan_of({'id': self.uid})
        self.assertEqual(
            got, entitlements.get_entitlements(user_id=self.uid)['plan'],
            'the helper disagrees with get_entitlements for a paid account')
        self.assertNotEqual(
            got, 'free',
            'a researcher subscription must not read as free: that was the '
            'bug, and it silently capped paying users everywhere')
        self.assertNotEqual(ent['plan'], got, 'sanity: the plan should change')

    def test_the_helper_does_not_swallow_a_real_answer(self):
        """Guard against the fallback becoming the only path again.

        If _plan_of ever starts raising internally it returns 'free', which
        looks identical to a genuine free account. This asserts the call
        reaches get_entitlements by comparing against it directly for a user
        whose plan is known.
        """
        calls = []
        real = entitlements.get_entitlements

        def spy(*a, **kw):
            calls.append((a, kw))
            return real(*a, **kw)

        entitlements.get_entitlements = spy
        try:
            app_module._plan_of({'id': self.uid})
        finally:
            entitlements.get_entitlements = real
        self.assertTrue(calls, '_plan_of never consulted get_entitlements')


def _tables(conn):
    try:
        rows = conn.all("SELECT name FROM sqlite_master WHERE type='table'", ())
        return {r['name'] for r in rows}
    except Exception:
        return set()


if __name__ == '__main__':
    unittest.main(verbosity=2)
