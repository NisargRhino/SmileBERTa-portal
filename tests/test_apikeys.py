"""API keys: the thing that made `api_calls_per_month` a real pricing row.

Two properties matter more than the rest.

A key is stored only as a hash, so a leak of this table cannot be used to
call anything. If somebody later "helpfully" stores the plain value so it can
be shown again, these tests fail.

A revoked key stops working immediately. That is what revoking means, and it
is the only control a person has after a key has leaked.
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
import apikeys                                             # noqa: E402
import entitlements                                        # noqa: E402
from config import pricing as PRICING                      # noqa: E402


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()

    def setUp(self):
        self.conn = db.connect()
        self.conn.execute('DELETE FROM api_keys')
        self.conn.execute('DELETE FROM users')
        self.conn.commit()
        self.uid = self.conn.insert(
            'INSERT INTO users (username, password_hash) VALUES (?, ?)',
            ('keyholder', 'x'))
        self.other = self.conn.insert(
            'INSERT INTO users (username, password_hash) VALUES (?, ?)',
            ('someone-else', 'x'))
        self.conn.commit()

    def tearDown(self):
        self.conn.close()


class Minting(Base):
    def test_a_key_resolves_to_its_owner(self):
        made = apikeys.create(self.conn, self.uid, 'laptop')
        who = apikeys.resolve(self.conn, made['key'])
        self.assertEqual(who['id'], self.uid)
        self.assertEqual(who['username'], 'keyholder')

    def test_the_plain_key_is_never_stored(self):
        """A leak of this table must be worth nothing."""
        made = apikeys.create(self.conn, self.uid)
        row = self.conn.one('SELECT * FROM api_keys WHERE id = ?', (made['id'],))
        for value in row.values():
            if isinstance(value, str):
                self.assertNotIn(made['key'], value,
                                 'the plain key is recoverable from the row')
        # The stored prefix is short on purpose: enough to tell keys apart,
        # useless for calling anything.
        self.assertLess(len(row['prefix']), len(made['key']) - 10)

    def test_keys_are_unique_and_long(self):
        a = apikeys.create(self.conn, self.uid)['key']
        b = apikeys.create(self.conn, self.uid)['key']
        self.assertNotEqual(a, b)
        self.assertGreater(len(a), 30)

    def test_keys_are_recognisable_without_a_lookup(self):
        """Session tokens and keys share one header; something must choose."""
        made = apikeys.create(self.conn, self.uid)
        self.assertTrue(apikeys.looks_like_key(made['key']))
        for not_a_key in ('5zHpnjSG0v5esuetT2ILHgQJXvt5oTH0', '', None, 123):
            self.assertFalse(apikeys.looks_like_key(not_a_key))

    def test_there_is_a_ceiling_on_live_keys(self):
        for _ in range(apikeys.MAX_KEYS_PER_USER):
            apikeys.create(self.conn, self.uid)
        with self.assertRaises(apikeys.KeyError_):
            apikeys.create(self.conn, self.uid)

    def test_revoking_frees_a_slot(self):
        made = [apikeys.create(self.conn, self.uid)
                for _ in range(apikeys.MAX_KEYS_PER_USER)]
        apikeys.revoke(self.conn, self.uid, made[0]['id'])
        apikeys.create(self.conn, self.uid)      # must not raise

    def test_signed_out_cannot_mint(self):
        with self.assertRaises(apikeys.KeyError_):
            apikeys.create(self.conn, None)


class Revoking(Base):
    def test_a_revoked_key_stops_resolving(self):
        made = apikeys.create(self.conn, self.uid)
        self.assertIsNotNone(apikeys.resolve(self.conn, made['key']))
        apikeys.revoke(self.conn, self.uid, made['id'])
        self.assertIsNone(apikeys.resolve(self.conn, made['key']))

    def test_a_revoked_key_is_kept_in_the_list(self):
        """"Did I turn that one off" is a question a missing row cannot answer."""
        made = apikeys.create(self.conn, self.uid)
        apikeys.revoke(self.conn, self.uid, made['id'])
        rows = apikeys.listing(self.conn, self.uid)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['revoked_at'])

    def test_nobody_revokes_somebody_elses_key(self):
        made = apikeys.create(self.conn, self.uid)
        with self.assertRaises(apikeys.KeyError_):
            apikeys.revoke(self.conn, self.other, made['id'])
        self.assertIsNotNone(apikeys.resolve(self.conn, made['key']))

    def test_revoking_twice_is_refused(self):
        made = apikeys.create(self.conn, self.uid)
        apikeys.revoke(self.conn, self.uid, made['id'])
        with self.assertRaises(apikeys.KeyError_):
            apikeys.revoke(self.conn, self.uid, made['id'])


class Resolving(Base):
    def test_an_unknown_key_resolves_to_nobody(self):
        self.assertIsNone(apikeys.resolve(self.conn, 'sb_' + 'x' * 32))

    def test_a_session_token_is_not_accepted_here(self):
        """The two token types must not be interchangeable."""
        self.assertIsNone(apikeys.resolve(self.conn, 'not-prefixed-at-all'))

    def test_it_returns_the_same_shape_as_a_session(self):
        """A handler must not be able to tell the difference."""
        made = apikeys.create(self.conn, self.uid)
        who = apikeys.resolve(self.conn, made['key'])
        for field in ('id', 'username', 'created_at', 'train_consent'):
            self.assertIn(field, who)
        self.assertIn('api_key_id', who)


class Bookkeeping(Base):
    def test_use_is_recorded(self):
        made = apikeys.create(self.conn, self.uid)
        apikeys.note_use(self.conn, made['id'])
        row = self.conn.one('SELECT calls, last_used_at FROM api_keys WHERE id = ?',
                            (made['id'],))
        self.assertEqual(row['calls'], 1)
        self.assertIsNotNone(row['last_used_at'])

    def test_bookkeeping_never_raises(self):
        """It must not be able to fail a request that already succeeded."""
        apikeys.note_use(self.conn, 999999)
        apikeys.note_use(self.conn, None)


class ThePricingTableIsNowTrue(unittest.TestCase):
    def test_api_calls_is_no_longer_unbuilt(self):
        self.assertNotIn('api_calls_per_month', PRICING.UNBUILT)

    def test_the_allowances_are_what_the_tiers_say(self):
        self.assertEqual(PRICING.TIERS['free']['api_calls_per_month'], 0)
        self.assertGreater(PRICING.TIERS['researcher']['api_calls_per_month'], 0)
        self.assertGreater(PRICING.TIERS['lab']['api_calls_per_month'],
                           PRICING.TIERS['researcher']['api_calls_per_month'])

    def test_the_resource_the_limit_is_measured_against_exists(self):
        self.assertEqual(entitlements.API_CALLS, 'api_calls')
        self.assertIn(entitlements.API_CALLS, entitlements.LIMIT_FIELDS)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        try:
            os.unlink(_path)
        except OSError:
            pass
