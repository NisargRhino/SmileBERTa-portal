"""Organisations: seats, invites, pooling and the instructor view.

The Lab tier advertised ten seats from the day the pricing page shipped and
nothing could create an organisation, so `seats` sat in `pricing.UNBUILT`.
These tests are what let it come out of that set, so they check the promise
the pricing table now makes: a seat is a real thing that pools a plan.

No network and no Flask: this drives orgs.py against a temporary SQLite file.
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_fd, _path = tempfile.mkstemp(suffix='.sqlite3')
os.close(_fd)
os.environ['SQLITE_PATH'] = _path
os.environ.pop('DATABASE_URL', None)

import db                                                  # noqa: E402
import orgs                                                # noqa: E402
import academy                                             # noqa: E402
import entitlements                                        # noqa: E402
from config import pricing as PRICING                      # noqa: E402


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()

    def setUp(self):
        self.conn = db.connect()
        for t in ('org_invites', 'org_members', 'orgs', 'subscriptions',
                  'items', 'users'):
            self.conn.execute('DELETE FROM %s' % t)
        self.conn.commit()
        self.owner = self._user('owner')
        self.alice = self._user('alice')
        self.bob = self._user('bob')
        entitlements.invalidate_all()

    def tearDown(self):
        self.conn.close()

    def _user(self, name):
        return self.conn.insert(
            'INSERT INTO users (username, password_hash) VALUES (?, ?)',
            (name, 'x'))

    def _lab_subscription(self, user_id):
        self.conn.insert(
            'INSERT INTO subscriptions (user_id, plan, status, '
            "current_period_start, current_period_end) VALUES (?, ?, ?, "
            "datetime('now'), datetime('now', '+30 days'))",
            (user_id, 'lab', 'active'))
        self.conn.commit()

    def _org(self):
        self._lab_subscription(self.owner)
        return orgs.create_org(self.conn, self.owner, 'Test Lab', 'lab')


class Creating(Base):
    def test_a_one_seat_plan_cannot_make_an_organisation(self):
        """An org of one is a worse version of an ordinary account."""
        for plan in ('free', 'researcher'):
            with self.assertRaises(orgs.OrgError):
                orgs.create_org(self.conn, self.owner, 'Solo', plan)

    def test_the_seat_count_comes_from_the_tier(self):
        org_id = self._org()
        row = self.conn.one('SELECT seats FROM orgs WHERE id = ?', (org_id,))
        self.assertEqual(row['seats'], PRICING.TIERS['lab']['seats'])

    def test_the_creator_is_the_owner(self):
        org_id = self._org()
        state = orgs.state(self.conn, self.owner, 'lab')
        self.assertTrue(state['is_owner'])
        self.assertEqual(state['members'][0]['role'], orgs.OWNER)

    def test_the_subscription_moves_onto_the_organisation(self):
        """Pooling works through entitlements only if the org owns the row."""
        org_id = self._org()
        row = self.conn.one('SELECT org_id FROM subscriptions WHERE user_id = ?',
                            (self.owner,))
        self.assertEqual(row['org_id'], org_id)

    def test_nobody_is_in_two_organisations(self):
        self._org()
        with self.assertRaises(orgs.OrgError):
            orgs.create_org(self.conn, self.owner, 'Another', 'lab')

    def test_a_name_is_required(self):
        self._lab_subscription(self.owner)
        with self.assertRaises(orgs.OrgError):
            orgs.create_org(self.conn, self.owner, '   ', 'lab')


class Inviting(Base):
    def test_only_the_owner_invites(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        with self.assertRaises(orgs.OrgError):
            orgs.invite(self.conn, org_id, self.alice, 'c@d.test')

    def test_an_email_is_required(self):
        org_id = self._org()
        for bad in ('', '   ', 'not-an-address'):
            with self.assertRaises(orgs.OrgError):
                orgs.invite(self.conn, org_id, self.owner, bad)

    def test_the_address_is_stored_lowercase(self):
        """Otherwise the duplicate check misses Alice@ against alice@."""
        org_id = self._org()
        orgs.invite(self.conn, org_id, self.owner, 'Alice@Example.TEST')
        self.assertEqual(orgs.pending_invites(self.conn, org_id)[0]['email'],
                         'alice@example.test')
        with self.assertRaises(orgs.OrgError):
            orgs.invite(self.conn, org_id, self.owner, 'alice@example.test')

    def test_an_unaccepted_invite_holds_a_seat(self):
        """Counting only accepted members would oversell every org."""
        org_id = self._org()
        before = orgs.seats_in_use(self.conn, org_id)
        orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        self.assertEqual(orgs.seats_in_use(self.conn, org_id), before + 1)

    def test_seats_cannot_be_oversold(self):
        org_id = self._org()
        seats = PRICING.TIERS['lab']['seats']
        for i in range(seats - 1):           # owner already holds one
            orgs.invite(self.conn, org_id, self.owner, 'p%d@b.test' % i)
        self.assertEqual(orgs.seats_in_use(self.conn, org_id), seats)
        with self.assertRaises(orgs.OrgError) as cm:
            orgs.invite(self.conn, org_id, self.owner, 'one-too-many@b.test')
        self.assertIn('seats', str(cm.exception))

    def test_revoking_gives_the_seat_back(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        used = orgs.seats_in_use(self.conn, org_id)
        orgs.revoke_invite(self.conn, org_id, self.owner, inv['id'])
        self.assertEqual(orgs.seats_in_use(self.conn, org_id), used - 1)

    def test_a_revoked_link_stops_working(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.revoke_invite(self.conn, org_id, self.owner, inv['id'])
        with self.assertRaises(orgs.OrgError):
            orgs.accept(self.conn, self.alice, inv['code'])

    def test_an_accepted_invite_cannot_be_revoked(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        with self.assertRaises(orgs.OrgError):
            orgs.revoke_invite(self.conn, org_id, self.owner, inv['id'])

    def test_codes_are_not_guessable(self):
        org_id = self._org()
        a = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')['code']
        b = orgs.invite(self.conn, org_id, self.owner, 'b@b.test')['code']
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a), 20)
        for part in (str(org_id), 'a@b.test'):
            self.assertNotIn(part, a)

    def test_members_are_not_shown_the_codes(self):
        """A code is the capability to join, so only the owner sees one."""
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        orgs.invite(self.conn, org_id, self.owner, 'b@b.test')
        self.assertEqual(orgs.state(self.conn, self.alice, 'lab')['invites'], [])
        self.assertTrue(orgs.state(self.conn, self.owner, 'lab')['invites'])


class Accepting(Base):
    def test_a_bad_code_is_refused(self):
        self._org()
        with self.assertRaises(orgs.OrgError):
            orgs.accept(self.conn, self.alice, 'not-a-real-code')

    def test_a_code_works_once(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        with self.assertRaises(orgs.OrgError):
            orgs.accept(self.conn, self.bob, inv['code'])

    def test_who_accepted_is_recorded(self):
        """accepted_at alone cannot tell an owner who took which seat."""
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        row = self.conn.one('SELECT accepted_by FROM org_invites WHERE id = ?',
                            (inv['id'],))
        self.assertEqual(row['accepted_by'], self.alice)

    def test_signed_out_is_told_to_sign_in(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        with self.assertRaises(orgs.OrgError) as cm:
            orgs.accept(self.conn, None, inv['code'])
        self.assertIn('Sign in', str(cm.exception))


class PooledLimits(Base):
    """The thing the Lab price is actually selling."""

    def test_a_member_draws_on_the_organisations_plan(self):
        org_id = self._org()
        before = entitlements.get_entitlements(user_id=self.alice)
        self.assertEqual(before['plan'], 'free')

        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])

        after = entitlements.get_entitlements(user_id=self.alice)
        self.assertEqual(after['plan'], 'lab')
        self.assertTrue(after['pooled'])
        self.assertEqual(after['org_id'], org_id)
        self.assertEqual(after['limits']['bert_messages_per_month'],
                         PRICING.TIERS['lab']['bert_messages_per_month'])

    def test_leaving_returns_them_to_their_own_plan(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        orgs.remove_member(self.conn, org_id, self.owner, self.alice)
        self.assertEqual(entitlements.get_entitlements(user_id=self.alice)['plan'],
                         'free')

    def test_members_share_one_billing_period(self):
        """Pooled limits are meaningless if everyone resets on their own day."""
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        a = entitlements.get_entitlements(user_id=self.owner)
        b = entitlements.get_entitlements(user_id=self.alice)
        self.assertEqual(a['period_start'], b['period_start'])
        self.assertEqual(a['period_end'], b['period_end'])


class Removing(Base):
    def test_the_owner_cannot_be_removed(self):
        org_id = self._org()
        with self.assertRaises(orgs.OrgError):
            orgs.remove_member(self.conn, org_id, self.owner, self.owner)

    def test_a_member_can_remove_themselves(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        orgs.remove_member(self.conn, org_id, self.alice, self.alice)
        self.assertIsNone(orgs.org_for_user(self.conn, self.alice))

    def test_a_member_cannot_remove_another(self):
        org_id = self._org()
        for who, email in ((self.alice, 'a@b.test'), (self.bob, 'b@b.test')):
            inv = orgs.invite(self.conn, org_id, self.owner, email)
            orgs.accept(self.conn, who, inv['code'])
        with self.assertRaises(orgs.OrgError):
            orgs.remove_member(self.conn, org_id, self.alice, self.bob)

    def test_removal_never_deletes_their_work(self):
        """Same rule as deleting a project: unlink, never destroy."""
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, bytes) '
            'VALUES (?, ?, ?, ?, ?)', (self.alice, 'docking', 'keep me', '{}', 5))
        self.conn.commit()
        orgs.remove_member(self.conn, org_id, self.owner, self.alice)
        self.assertEqual(
            self.conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?',
                          (self.alice,))['n'], 1)

    def test_a_removed_seat_can_be_reused(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        used = orgs.seats_in_use(self.conn, org_id)
        orgs.remove_member(self.conn, org_id, self.owner, self.alice)
        self.assertEqual(orgs.seats_in_use(self.conn, org_id), used - 1)


class InstructorView(Base):
    def test_only_the_owner_sees_progress(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        with self.assertRaises(orgs.OrgError):
            orgs.progress_report(self.conn, org_id, self.alice, academy)

    def test_it_lists_every_member_against_every_course(self):
        org_id = self._org()
        inv = orgs.invite(self.conn, org_id, self.owner, 'a@b.test')
        orgs.accept(self.conn, self.alice, inv['code'])
        rep = orgs.progress_report(self.conn, org_id, self.owner, academy)
        self.assertEqual(len(rep['members']), 2)
        slugs = {c['slug'] for c in rep['courses']}
        for m in rep['members']:
            self.assertEqual(set(m['courses']), slugs)

    def test_unit_totals_are_counts_not_lists(self):
        """A loaded course's `units` is the list; summing it gave int + list."""
        org_id = self._org()
        rep = orgs.progress_report(self.conn, org_id, self.owner, academy)
        self.assertIsInstance(rep['total_units'], int)
        self.assertGreater(rep['total_units'], 0)
        for c in rep['courses']:
            self.assertIsInstance(c['units'], int)

    def test_it_does_not_expose_answers(self):
        """An instructor sees who is stuck, not what anybody wrote."""
        org_id = self._org()
        rep = orgs.progress_report(self.conn, org_id, self.owner, academy)
        # `basis` is prose that says answers are not shown, so it names them.
        # Checking it would fail on the sentence promising the opposite.
        rep.pop('basis', None)
        blob = repr(rep).lower()
        for leak in ('answer', 'score', 'submitted', 'correct'):
            self.assertNotIn(leak, blob,
                             'the instructor view must not carry %r' % leak)


class ThePricingTableIsNowTrue(unittest.TestCase):
    def test_seats_is_no_longer_unbuilt(self):
        self.assertNotIn('seats', PRICING.UNBUILT)

    def test_the_lab_tier_still_sells_more_than_one_seat(self):
        self.assertGreater(PRICING.TIERS['lab']['seats'], 1)
        self.assertEqual(PRICING.TIERS['researcher']['seats'], 1)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        try:
            os.unlink(_path)
        except OSError:
            pass
