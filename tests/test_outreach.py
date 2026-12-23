"""Activation and nudge emails: who gets one, and who never does.

The message is the easy part. These tests are about the four rules that stop
an outreach feature becoming a spam cannon: one email ever per person per
reason, never to somebody who already did the thing, never to a cold address,
and an unsubscribe that works without an account.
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
import outreach                                            # noqa: E402


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()

    def setUp(self):
        self.conn = db.connect()
        for t in ('outreach_log', 'academy_progress', 'usage_events', 'items', 'users'):
            self.conn.execute('DELETE FROM %s' % t)
        self.conn.commit()
        self.sent = []

    def tearDown(self):
        self.conn.close()

    def send(self, to, subject, text):
        self.sent.append({'to': to, 'subject': subject, 'text': text})
        return True

    def user(self, name, ago='-2 days'):
        uid = self.conn.insert(
            'INSERT INTO users (username, password_hash, created_at) '
            "VALUES (?, ?, datetime('now', ?))", (name, 'x', ago))
        self.conn.commit()
        return uid

    def ran(self, uid, tool='admet'):
        self.conn.execute(
            'INSERT INTO usage_events (user_id, ident, resource, tool, units) '
            'VALUES (?, ?, ?, ?, ?)',
            (uid, 'u:%d' % uid, 'prediction_tools', tool, 1))
        self.conn.commit()

    def progress(self, uid, course, unit, completed, ago='-9 days'):
        self.conn.execute(
            'INSERT INTO academy_progress (user_id, course, unit, completed, '
            "attempts, updated_at) VALUES (?, ?, ?, ?, 1, datetime('now', ?))",
            (uid, course, unit, completed, ago))
        self.conn.commit()

    def due(self):
        return sorted(u['username'] for u in outreach.due_activation(self.conn))


class WhoGetsAnActivationEmail(Base):
    def test_signed_up_and_ran_nothing(self):
        self.user('idle@example.test')
        self.assertEqual(self.due(), ['idle@example.test'])

    def test_not_somebody_who_ran_something(self):
        """The whole point of the email is already achieved."""
        uid = self.user('active@example.test')
        self.ran(uid)
        self.assertEqual(self.due(), [])

    def test_not_somebody_who_saved_something(self):
        uid = self.user('saver@example.test')
        self.conn.execute(
            'INSERT INTO items (user_id, kind, name, data, bytes) '
            'VALUES (?, ?, ?, ?, ?)', (uid, 'docking', 'x', '{}', 5))
        self.conn.commit()
        self.assertEqual(self.due(), [])

    def test_not_before_the_window(self):
        self.user('fresh@example.test', ago='-1 hours')
        self.assertEqual(self.due(), [])

    def test_not_long_after_it(self):
        """Mail to a cold address is how a sending domain earns a reputation."""
        self.user('cold@example.test', ago='-60 days')
        self.assertEqual(self.due(), [])

    def test_not_without_an_address(self):
        """Usernames here are often not email addresses."""
        self.user('plainname')
        self.assertEqual(self.due(), [])

    def test_not_after_unsubscribing(self):
        uid = self.user('gone@example.test')
        self.conn.execute(
            'UPDATE users SET unsubscribed_at = CURRENT_TIMESTAMP WHERE id = ?',
            (uid,))
        self.conn.commit()
        self.assertEqual(self.due(), [])


class WhoGetsANudge(Base):
    def test_a_student_who_stalled_mid_course(self):
        uid = self.user('stalled@example.test', ago='-30 days')
        self.progress(uid, 'admet', 'absorption', 1)
        self.progress(uid, 'admet', 'dme', 0)
        self.assertEqual([u['username'] for u in outreach.due_course_nudge(self.conn)],
                         ['stalled@example.test'])

    def test_not_a_student_who_finished(self):
        uid = self.user('done@example.test', ago='-30 days')
        self.progress(uid, 'admet', 'absorption', 1)
        self.assertEqual(outreach.due_course_nudge(self.conn), [])

    def test_not_a_student_who_was_here_yesterday(self):
        uid = self.user('busy@example.test', ago='-30 days')
        self.progress(uid, 'admet', 'absorption', 0, ago='-1 days')
        self.progress(uid, 'admet', 'dme', 0, ago='-1 days')
        self.assertEqual(outreach.due_course_nudge(self.conn), [])

    def test_not_a_student_who_stalled_months_ago(self):
        uid = self.user('ancient@example.test', ago='-200 days')
        self.progress(uid, 'admet', 'absorption', 0, ago='-150 days')
        self.progress(uid, 'admet', 'dme', 0, ago='-150 days')
        self.assertEqual(outreach.due_course_nudge(self.conn), [])

    def test_not_somebody_who_never_opened_a_course(self):
        self.user('browser@example.test', ago='-30 days')
        self.assertEqual(outreach.due_course_nudge(self.conn), [])


class OneEmailEver(Base):
    """The rule a cron firing twice must not be able to break."""

    def test_a_second_run_sends_nothing(self):
        self.user('idle@example.test')
        uid = self.user('stalled@example.test', ago='-30 days')
        self.progress(uid, 'admet', 'absorption', 1)
        self.progress(uid, 'admet', 'dme', 0)

        first = outreach.run(self.conn, self.send, 'https://example.test')
        self.assertEqual(len(first['activation']), 1)
        self.assertEqual(len(first['course_nudge']), 1)

        second = outreach.run(self.conn, self.send, 'https://example.test')
        self.assertEqual(second['activation'], [])
        self.assertEqual(second['course_nudge'], [])
        self.assertEqual(len(self.sent), 2)

    def test_the_log_enforces_it_even_if_the_check_is_skipped(self):
        """The unique index is the real guarantee, not the Python check."""
        uid = self.user('idle@example.test')
        outreach.record(self.conn, uid, outreach.ACTIVATION)
        with self.assertRaises(Exception):
            outreach.record(self.conn, uid, outreach.ACTIVATION)

    def test_a_send_is_recorded_even_when_delivery_fails(self):
        """A bounce must not become a second attempt tomorrow."""
        self.user('idle@example.test')
        outreach.run(self.conn, lambda *a: False, 'https://example.test')
        self.assertEqual(outreach.run(self.conn, self.send,
                                      'https://example.test')['activation'], [])


class DryRun(Base):
    def test_it_sends_nothing_and_records_nothing(self):
        self.user('idle@example.test')
        preview = outreach.run(self.conn, None, 'https://example.test', dry_run=True)
        self.assertEqual(preview['activation'], ['idle@example.test'])
        self.assertEqual(self.sent, [])
        # Still due afterwards, which is what makes a preview a preview.
        self.assertEqual(self.due(), ['idle@example.test'])


class Unsubscribing(Base):
    def test_every_email_carries_a_working_link(self):
        self.user('idle@example.test')
        outreach.run(self.conn, self.send, 'https://example.test')
        self.assertIn('/unsubscribe?t=', self.sent[0]['text'])

    def test_the_token_turns_outreach_off(self):
        uid = self.user('idle@example.test')
        token = outreach.token_for(self.conn, uid)
        self.assertEqual(outreach.unsubscribe(self.conn, token), 'idle@example.test')
        self.assertTrue(outreach.unsubscribed(self.conn, uid))

    def test_a_token_is_stable_once_minted(self):
        uid = self.user('idle@example.test')
        self.assertEqual(outreach.token_for(self.conn, uid),
                         outreach.token_for(self.conn, uid))

    def test_tokens_are_not_guessable(self):
        a = outreach.token_for(self.conn, self.user('a@example.test'))
        b = outreach.token_for(self.conn, self.user('b@example.test'))
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(len(a), 20)

    def test_an_unknown_token_changes_nothing(self):
        uid = self.user('idle@example.test')
        self.assertIsNone(outreach.unsubscribe(self.conn, 'not-a-token'))
        self.assertIsNone(outreach.unsubscribe(self.conn, None))
        self.assertFalse(outreach.unsubscribed(self.conn, uid))


class TheMessages(Base):
    def test_activation_names_one_thing_to_do(self):
        subject, text = outreach.activation_message('https://example.test',
                                                    'https://example.test/u')
        self.assertIn('Subject:', subject)
        self.assertIn('3PTB', text)
        self.assertIn('https://example.test/u', text)
        self.assertLess(len(text), 900, 'a long activation email is an unread one')

    def test_the_nudge_promises_to_be_the_only_one(self):
        _subject, text = outreach.nudge_message('https://example.test', 'admet',
                                                'https://example.test/u')
        self.assertIn('only reminder', text)
        self.assertIn('https://example.test/u', text)


class TheWindowsMatchTheBrief(unittest.TestCase):
    def test_twenty_four_hours_and_seven_days(self):
        self.assertEqual(outreach.ACTIVATION_AFTER_HOURS, 24)
        self.assertEqual(outreach.NUDGE_AFTER_DAYS, 7)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        try:
            os.unlink(_path)
        except OSError:
            pass
