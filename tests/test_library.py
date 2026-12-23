"""Phase 8: conversations, saved prompts, projects and storage accounting.

These run against a scratch SQLite file, never the dev database. An earlier
mistake in this project wrote test rows into the real one, so the path is set
before db is imported and asserted afterwards.
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_TMP = tempfile.mkdtemp(prefix='sb-library-test-')
os.environ['SB_SQLITE_PATH'] = os.path.join(_TMP, 'test.db')
os.environ.pop('DATABASE_URL', None)

import db                                              # noqa: E402
import library                                         # noqa: E402
from config import pricing as PRICING                  # noqa: E402


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert 'sb-library-test-' in db.SQLITE_PATH, \
            'tests must not touch the real database: %s' % db.SQLITE_PATH
        db.init_db()
        db.run_migrations()

    def setUp(self):
        self.conn = db.connect()
        self.uid = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ('u%d' % id(self), 'x'))
        self.conn.commit()

    def tearDown(self):
        self.conn.close()


class Conversations(Base):
    def test_create_append_and_read_back(self):
        cid = library.create_conversation(self.conn, self.uid, 'EGFR work')
        library.append_message(self.conn, self.uid, cid, 'user', 'dock aspirin')
        library.append_message(self.conn, self.uid, cid, 'assistant', 'Docking.',
                               [{'name': 'dock', 'args': {'pdb_id': '1M17'}}])
        conv = library.get_conversation(self.conn, self.uid, cid)
        self.assertEqual(conv['title'], 'EGFR work')
        self.assertEqual(len(conv['messages']), 2)
        self.assertEqual(conv['messages'][0]['content'], 'dock aspirin')
        self.assertEqual(conv['messages'][1]['tool_calls'][0]['name'], 'dock')

    def test_message_count_tracks_appends(self):
        cid = library.create_conversation(self.conn, self.uid)
        for i in range(4):
            library.append_message(self.conn, self.uid, cid, 'user', 'm%d' % i)
        conv = library.get_conversation(self.conn, self.uid, cid)
        self.assertEqual(conv['message_n'], 4)

    def test_another_user_cannot_read_or_write(self):
        cid = library.create_conversation(self.conn, self.uid, 'private')
        other = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)", ('other', 'x'))
        self.conn.commit()
        with self.assertRaises(library.LibraryError):
            library.get_conversation(self.conn, other, cid)
        with self.assertRaises(library.LibraryError):
            library.append_message(self.conn, other, cid, 'user', 'inject')
        with self.assertRaises(library.LibraryError):
            library.delete_conversation(self.conn, other, cid)
        with self.assertRaises(library.LibraryError):
            library.rename_conversation(self.conn, other, cid, 'hijacked')

    def test_ids_are_distinct(self):
        a = library.create_conversation(self.conn, self.uid, 'a')
        b = library.create_conversation(self.conn, self.uid, 'b')
        self.assertNotEqual(a, b)

    def test_search_matches_title_and_body(self):
        a = library.create_conversation(self.conn, self.uid, 'Kinase screen')
        b = library.create_conversation(self.conn, self.uid, 'Something else')
        library.append_message(self.conn, self.uid, b, 'user', 'tell me about imatinib')
        by_title = library.list_conversations(self.conn, self.uid, query='Kinase')
        self.assertEqual([c['id'] for c in by_title], [a])
        by_body = library.list_conversations(self.conn, self.uid, query='imatinib')
        self.assertEqual([c['id'] for c in by_body], [b])

    def test_delete_removes_messages_too(self):
        cid = library.create_conversation(self.conn, self.uid)
        library.append_message(self.conn, self.uid, cid, 'user', 'hi')
        library.delete_conversation(self.conn, self.uid, cid)
        left = self.conn.one('SELECT COUNT(*) AS n FROM conversation_messages '
                             'WHERE conversation_id = ?', (cid,))
        self.assertEqual(left['n'], 0)

    def test_export_markdown_contains_both_sides_and_tools(self):
        cid = library.create_conversation(self.conn, self.uid, 'Export me')
        library.append_message(self.conn, self.uid, cid, 'user', 'dock it')
        library.append_message(self.conn, self.uid, cid, 'assistant', 'Done.',
                               [{'name': 'dock', 'args': {'pdb_id': '1M17'}}])
        md = library.export_markdown(self.conn, self.uid, cid)
        self.assertIn('# Export me', md)
        self.assertIn('dock it', md)
        self.assertIn('**dock**', md)
        self.assertIn('1M17', md)


class Prompts(Base):
    def test_variables_are_extracted_in_order_without_duplicates(self):
        v = library.prompt_variables('dock {ligand} into {pdb_id}, then {ligand} again')
        self.assertEqual(v, ['ligand', 'pdb_id'])

    def test_fill_substitutes_and_leaves_missing_visible(self):
        out = library.fill_prompt('dock {ligand} into {pdb_id}', {'ligand': 'aspirin'})
        self.assertEqual(out, 'dock aspirin into {pdb_id}')

    def test_empty_value_is_treated_as_missing(self):
        out = library.fill_prompt('dock {ligand}', {'ligand': ''})
        self.assertEqual(out, 'dock {ligand}')

    def test_create_requires_name_and_body(self):
        with self.assertRaises(library.LibraryError):
            library.create_prompt(self.conn, self.uid, '', 'text')
        with self.assertRaises(library.LibraryError):
            library.create_prompt(self.conn, self.uid, 'name', '   ')

    def test_another_user_cannot_delete(self):
        library.create_prompt(self.conn, self.uid, 'mine', 'dock {x}')
        pid = library.list_prompts(self.conn, self.uid)[0]['id']
        other = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)", ('o2', 'x'))
        self.conn.commit()
        with self.assertRaises(library.LibraryError):
            library.delete_prompt(self.conn, other, pid)

    def test_starter_prompts_all_parse(self):
        self.assertGreaterEqual(len(library.STARTER_PROMPTS), 8)
        for name, template in library.STARTER_PROMPTS:
            self.assertTrue(name.strip())
            self.assertTrue(library.prompt_variables(template),
                            'starter %r has no variables' % name)


class Projects(Base):
    def test_delete_keeps_the_work(self):
        library.create_project(self.conn, self.uid, 'Kinases')
        pid = library.list_projects(self.conn, self.uid)[0]['id']
        item = self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, project_id) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'aspirin', '{}', pid))
        self.conn.commit()
        library.delete_project(self.conn, self.uid, pid)
        row = self.conn.one('SELECT project_id FROM items WHERE id = ?', (item,))
        self.assertIsNotNone(row, 'deleting a project must not delete its items')
        self.assertIsNone(row['project_id'])

    def test_cannot_assign_into_another_users_project(self):
        library.create_project(self.conn, self.uid, 'Mine')
        pid = library.list_projects(self.conn, self.uid)[0]['id']
        other = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)", ('o3', 'x'))
        theirs = self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data) VALUES (?, ?, ?, ?)',
            (other, 'molecule', 'theirs', '{}'))
        self.conn.commit()
        with self.assertRaises(library.LibraryError):
            library.assign(self.conn, other, pid, 'item', theirs)

    def test_counts_reported(self):
        library.create_project(self.conn, self.uid, 'Counted')
        pid = library.list_projects(self.conn, self.uid)[0]['id']
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, project_id) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'x', '{}', pid))
        self.conn.commit()
        proj = [p for p in library.list_projects(self.conn, self.uid) if p['id'] == pid][0]
        self.assertEqual(proj['items'], 1)


class Storage(Base):
    def test_item_bytes_counts_utf8_not_characters(self):
        self.assertEqual(library.item_bytes('a', '', ''), 1)
        # A multi-byte character must cost what it actually costs on disk.
        self.assertEqual(library.item_bytes('é', '', ''), 2)

    def test_used_sums_the_bytes_column(self):
        for n in (100, 250):
            self.conn.insert(
                'INSERT INTO items (user_id, kind, name, data, bytes) VALUES (?, ?, ?, ?, ?)',
                (self.uid, 'molecule', 'x', '{}', n))
        self.conn.commit()
        self.assertEqual(library.storage_used(self.conn, self.uid), 350)

    def test_limits_match_the_tiers(self):
        self.assertEqual(library.storage_limit('free'), 100 * 1024 * 1024)
        self.assertEqual(library.storage_limit('researcher'), 2048 * 1024 * 1024)
        self.assertEqual(library.storage_limit('lab'), 20480 * 1024 * 1024)

    def test_unknown_plan_falls_back_to_free_not_unlimited(self):
        self.assertEqual(library.storage_limit('enterprise'),
                         library.storage_limit('free'))

    def test_over_cap_is_reported_never_deleted(self):
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, bytes) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'big', '{}', 200 * 1024 * 1024))
        self.conn.commit()
        st = library.storage_state(self.conn, self.uid, 'free')
        self.assertTrue(st['over'])
        self.assertEqual(st['remaining'], 0)
        still = self.conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?', (self.uid,))
        self.assertEqual(still['n'], 1, 'storage_state must never delete anything')

    def test_warn_band_before_the_cap(self):
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, bytes) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'most', '{}', int(0.85 * 100 * 1024 * 1024)))
        self.conn.commit()
        st = library.storage_state(self.conn, self.uid, 'free')
        self.assertTrue(st['warn'])
        self.assertFalse(st['over'])


class LockedConversations(Base):
    """The library tells the user old conversations are read-only.

    That sentence is a promise, so the server has to keep it. Before this was
    enforced the API accepted an append to a locked conversation with a 200,
    which also bumped updated_at and floated it back above the cap, making the
    advertised limit meaningless.
    """

    def _fill(self, n):
        ids = []
        for i in range(n):
            cid = library.create_conversation(self.conn, self.uid, 'c%d' % i)
            # updated_at has one-second resolution in SQLite, so order by it
            # explicitly rather than trusting insertion speed.
            self.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                ('2026-12-%02d 00:00:00' % (i + 1), cid))
            ids.append(cid)
        self.conn.commit()
        return ids

    def test_nothing_locked_inside_the_cap(self):
        self._fill(3)
        self.assertEqual(library.locked_conversations(self.conn, self.uid, 'free'),
                         set())

    def test_oldest_locks_once_over_the_cap(self):
        ids = self._fill(5)
        locked = library.locked_conversations(self.conn, self.uid, 'free')
        self.assertEqual(locked, {ids[0], ids[1]},
                         'the two oldest are past a cap of 3')

    def test_locked_set_matches_what_the_list_marks(self):
        self._fill(5)
        rows = library.list_conversations(self.conn, self.uid)
        keep = library.conversation_limit('free')
        from_list = {r['id'] for r in rows[keep:]}
        self.assertEqual(from_list,
                         library.locked_conversations(self.conn, self.uid, 'free'),
                         'the padlock and the refusal must agree')

    def test_append_to_a_locked_conversation_is_refused(self):
        ids = self._fill(5)
        with self.assertRaises(library.ConversationLocked):
            library.check_writable(self.conn, self.uid, ids[0], 'free')

    def test_writable_inside_the_cap(self):
        ids = self._fill(5)
        library.check_writable(self.conn, self.uid, ids[-1], 'free')

    def test_unlimited_plan_locks_nothing(self):
        ids = self._fill(5)
        self.assertEqual(
            library.locked_conversations(self.conn, self.uid, 'researcher'), set())
        library.check_writable(self.conn, self.uid, ids[0], 'researcher')

    def test_the_refusal_says_nothing_was_deleted(self):
        ids = self._fill(5)
        try:
            library.check_writable(self.conn, self.uid, ids[0], 'free')
        except library.ConversationLocked as e:
            self.assertIn('Nothing has been deleted', str(e))
        before = self.conn.one('SELECT COUNT(*) AS n FROM conversations '
                               'WHERE user_id = ?', (self.uid,))
        self.assertEqual(before['n'], 5, 'a refusal must never remove a row')

    def test_locked_is_a_library_error_so_routes_still_catch_it(self):
        self.assertTrue(issubclass(library.ConversationLocked, library.LibraryError))


class TierPromises(unittest.TestCase):
    """The pricing table must not promise a limit the code cannot read."""

    def test_every_tier_declares_the_phase_8_limits(self):
        for name, tier in PRICING.TIERS.items():
            for key in ('conversations', 'saved_prompts', 'storage_mb', 'seats'):
                self.assertIn(key, tier, '%s is missing %s' % (name, key))

    def test_conversation_limit_reads_the_tier(self):
        self.assertEqual(library.conversation_limit('free'), 3)
        self.assertIsNone(library.conversation_limit('researcher'))
        self.assertIsNone(library.conversation_limit('lab'))

    def test_limits_never_shrink_as_price_rises(self):
        order = ['free', 'researcher', 'lab']
        for key in ('storage_mb', 'seats'):
            vals = [PRICING.TIERS[t][key] for t in order]
            for a, b in zip(vals, vals[1:]):
                self.assertLessEqual(a, b, '%s shrinks between tiers' % key)


class SSEPersistence(unittest.TestCase):
    """The persisted transcript must match what the browser was shown."""

    def frame(self, event, data):
        return 'event: %s\ndata: %s\n\n' % (event, json.dumps(data))

    def test_text_frames_concatenate_in_order(self):
        parts, calls = [], []
        for word in ('Dock', 'ing ', 'now.'):
            library.collect_sse(self.frame('text', {'text': word}), parts, calls)
        self.assertEqual(''.join(parts), 'Docking now.')
        self.assertEqual(calls, [])

    def test_tool_start_is_captured_with_its_arguments(self):
        parts, calls = [], []
        library.collect_sse(
            self.frame('tool_start', {'id': 'a', 'name': 'dock',
                                      'input': {'pdb_id': '1M17'}}), parts, calls)
        self.assertEqual(calls, [{'name': 'dock', 'args': {'pdb_id': '1M17'}}])

    def test_other_events_are_ignored(self):
        parts, calls = [], []
        for ev in ('done', 'model', 'tool_end', 'error'):
            library.collect_sse(self.frame(ev, {'text': 'no', 'name': 'no'}), parts, calls)
        self.assertEqual((parts, calls), ([], []))

    def test_malformed_frames_never_raise(self):
        parts, calls = [], []
        for bad in ('', 'garbage', 'event: text\n', 'event: text\ndata: {oops\n\n',
                    'data: {}\n\n', 'event: text\nnotdata: {}\n\n'):
            library.collect_sse(bad, parts, calls)
        self.assertEqual((parts, calls), ([], []))

    def test_title_from_short_and_long(self):
        self.assertEqual(library.title_from('dock aspirin'), 'dock aspirin')
        self.assertEqual(library.title_from(''), 'New conversation')
        self.assertEqual(library.title_from(None), 'New conversation')
        long = library.title_from('x' * 200)
        self.assertLessEqual(len(long), 61)
        self.assertTrue(long.endswith('\u2026'))

    def test_title_collapses_whitespace(self):
        self.assertEqual(library.title_from('  dock\n\taspirin  '), 'dock aspirin')

    def test_a_real_stream_round_trips(self):
        parts, calls = [], []
        stream = [
            self.frame('model', {'model': 'claude-sonnet-5-5'}),
            self.frame('text', {'text': 'Let me dock that. '}),
            self.frame('tool_start', {'id': '1', 'name': 'dock',
                                      'input': {'smiles': 'CCO', 'pdb_id': '1M17'}}),
            self.frame('tool_end', {'id': '1', 'name': 'dock', 'result': {'score': -7.1}}),
            self.frame('text', {'text': 'Best score was -7.1.'}),
            self.frame('done', {'tool_calls': 1}),
        ]
        for f in stream:
            library.collect_sse(f, parts, calls)
        self.assertEqual(''.join(parts), 'Let me dock that. Best score was -7.1.')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['name'], 'dock')


class SavingARunNobodySaved(Base):
    """library.save_run, the path a Bert-initiated dock takes.

    The brief lists "every tool run saves to the library, including
    Bert-initiated docking" on the Phase 8 checklist and calls the docking
    case out by name. Only the tool pages called POST /items, so a dock Bert
    ran was reported in the chat and then lost.
    """

    def test_a_run_lands_in_the_workspace(self):
        item_id, reason = library.save_run(
            self.conn, self.uid, 'free', 'docking', '3PTB + benzamidine',
            'Docked by Bert.', {'source': 'bert', 'poses': [{'affinity': -7.1}]})
        self.assertIsNone(reason)
        row = self.conn.one('SELECT kind, name, data, bytes FROM items WHERE id = ?',
                            (item_id,))
        self.assertEqual(row['kind'], 'docking')
        self.assertEqual(json.loads(row['data'])['source'], 'bert')
        self.assertGreater(row['bytes'], 0, 'storage must be accounted, or the cap is a lie')

    def test_it_uses_the_same_kind_as_the_docking_page(self):
        """Otherwise the workspace filter would not show it."""
        item_id, _ = library.save_run(self.conn, self.uid, 'free', 'docking',
                                      'x', 'y', {})
        self.assertEqual(
            self.conn.one('SELECT kind FROM items WHERE id = ?', (item_id,))['kind'],
            'docking')

    def test_over_the_storage_cap_it_refuses_and_says_why(self):
        limit = library.storage_limit('free')
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, bytes) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'big', '{}', limit))
        self.conn.commit()
        item_id, reason = library.save_run(self.conn, self.uid, 'free', 'docking',
                                           'x', 'y', {'poses': []})
        self.assertIsNone(item_id)
        self.assertIn('storage limit', reason)

    def test_a_refusal_deletes_nothing(self):
        """The brief: nothing is removed without warning."""
        limit = library.storage_limit('free')
        self.conn.insert(
            'INSERT INTO items (user_id, kind, name, data, bytes) VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'molecule', 'big', '{}', limit))
        self.conn.commit()
        library.save_run(self.conn, self.uid, 'free', 'docking', 'x', 'y', {})
        self.assertEqual(
            self.conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?',
                          (self.uid,))['n'], 1)

    def test_signed_out_is_a_reason_not_a_crash(self):
        item_id, reason = library.save_run(self.conn, None, 'free', 'docking',
                                           'x', 'y', {})
        self.assertIsNone(item_id)
        self.assertIn('signed in', reason)

    def test_an_unlimited_plan_is_not_treated_as_a_zero_cap(self):
        """storage_limit returns None for no limit; None is not 0."""
        self.assertIsNotNone(library.storage_limit('free'))
        item_id, reason = library.save_run(self.conn, self.uid, 'lab', 'docking',
                                           'x', 'y', {'poses': []})
        self.assertIsNone(reason)
        self.assertIsNotNone(item_id)


if __name__ == '__main__':
    unittest.main(verbosity=2)
