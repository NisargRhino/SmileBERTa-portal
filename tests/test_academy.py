"""Phase 9: content parsing, grading, progress and certificates.

The content tests run against the real course files, so a typo in a lesson
fails the suite rather than reaching a student.
"""
import glob
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_TMP = tempfile.mkdtemp(prefix='sb-academy-test-')
os.environ['SB_SQLITE_PATH'] = os.path.join(_TMP, 'test.db')
os.environ.pop('DATABASE_URL', None)

import db                                             # noqa: E402
import academy                                        # noqa: E402


class RealContent(unittest.TestCase):
    """Every shipped course must parse and be internally consistent."""

    @classmethod
    def setUpClass(cls):
        cls.courses = academy.load_all(force=True)

    def test_the_published_courses_still_ship(self):
        """No course that has shipped may quietly disappear.

        This used to pin the exact set of three, so it failed on every
        addition. A test that has to be edited each time you add content
        trains whoever adds content to edit it without thinking, and then it
        is protecting nothing. What genuinely needs protecting is the other
        direction: a course that vanishes is a dead link from the Academy and
        a student's saved progress pointing at nothing.
        """
        slugs = set(c['slug'] for c in self.courses)
        for required in ('foundations', 'admet', 'docking', 'research'):
            self.assertIn(required, slugs,
                          'the %s course has gone missing from '
                          'content/academy/' % required)

    # ── Guessability ────────────────────────────────────────────────────
    #
    # The first draft of this content could be passed without reading it.
    # 61 of 69 correct answers sat at index 1 and 62 of 69 were the longest
    # option, because the explanation had been written into the correct
    # choice. Always picking the second option passed 13 of 15 units against
    # a pass mark of 80%. A certificate earned that way is worth nothing, so
    # these two properties are now asserted rather than assumed.

    def _choice_questions(self):
        for c in self.courses:
            for u in c['units']:
                qs = [q for q in u['questions']
                      if q.get('kind', 'choice') == 'choice']
                if qs:
                    yield '%s/%s' % (c['slug'], u['slug']), qs

    def test_no_correct_option_is_visibly_the_longest(self):
        """A learner who cannot read the material must not be able to see
        the answer by its length. Small differences are unavoidable and
        invisible; a clear margin over the runner-up is a tell."""
        for name, qs in self._choice_questions():
            for i, q in enumerate(qs):
                lens = sorted(((len(o), j) for j, o in enumerate(q['options'])),
                              reverse=True)
                if lens[0][1] != q['answer']:
                    continue
                self.assertLess(
                    lens[0][0] - lens[1][0], 8,
                    '%s q%d: the correct option is %d characters longer than '
                    'the next longest, which gives it away'
                    % (name, i, lens[0][0] - lens[1][0]))

    def test_no_fixed_position_passes_any_unit(self):
        """Answering every question with the same option number must fail.

        This used to allow a quarter of the units to be passable this way, on
        the reasoning that one unit clustering by coincidence is harmless.
        With five questions a unit, coincidence is common: four units sat at
        four of five on one index, so a student could clear four units without
        reading a word, and the allowance was wide enough to hide it.

        Zero is achievable, so zero is the bar.
        `scripts/balance_quizzes.py --fix` spreads the answers by swapping
        options within a question, which cannot change which option is right.
        """
        units = list(self._choice_questions())
        guessable = []
        for pick in range(4):
            for name, qs in units:
                if sum(1 for q in qs if q['answer'] == pick) / len(qs) \
                        >= academy.PASS_MARK:
                    guessable.append('%s (option %d)' % (name, pick))
        self.assertEqual(
            guessable, [],
            'these units can be passed by always picking one option: %s\n'
            'Run: python3 scripts/balance_quizzes.py --fix'
            % ', '.join(guessable))

    def test_answers_are_spread_across_the_positions(self):
        counts = [0, 0, 0, 0]
        for _, qs in self._choice_questions():
            for q in qs:
                counts[q['answer']] += 1
        total = sum(counts)
        for pos, n in enumerate(counts):
            self.assertGreater(
                n, total * 0.05,
                'option %d is correct only %d of %d times, so it reads as a '
                'decoy slot' % (pos, n, total))
            self.assertLess(
                n, total * 0.45,
                'option %d is correct %d of %d times, which is a pattern a '
                'learner can exploit' % (pos, n, total))

    def test_every_course_has_units_and_questions(self):
        for c in self.courses:
            self.assertGreaterEqual(len(c['units']), 4, c['slug'])
            self.assertGreater(c['question_count'], 0, c['slug'])
            self.assertTrue(c['title'].strip())
            self.assertTrue(c['summary'].strip())

    def test_unit_slugs_unique_within_a_course(self):
        for c in self.courses:
            slugs = [u['slug'] for u in c['units']]
            self.assertEqual(len(slugs), len(set(slugs)), c['slug'])

    def test_units_are_ordered_by_their_filename_prefix(self):
        for c in self.courses:
            orders = [u['order'] for u in c['units']]
            self.assertEqual(orders, sorted(orders), c['slug'])
            self.assertEqual(len(set(orders)), len(orders),
                             '%s has duplicate unit numbers' % c['slug'])

    def test_every_answer_index_is_in_range(self):
        for c in self.courses:
            for u in c['units']:
                for i, q in enumerate(u['questions']):
                    if q['kind'] != 'choice':
                        continue
                    self.assertTrue(0 <= q['answer'] < len(q['options']),
                                    '%s/%s question %d' % (c['slug'], u['slug'], i + 1))

    def test_every_question_explains_itself(self):
        """A question with no explanation teaches nothing when it is missed."""
        for c in self.courses:
            for u in c['units']:
                for i, q in enumerate(u['questions']):
                    self.assertTrue(q['why'].strip(),
                                    '%s/%s question %d has no explanation'
                                    % (c['slug'], u['slug'], i + 1))

    def test_the_questions_block_is_stripped_from_the_prose(self):
        for c in self.courses:
            for u in c['units']:
                self.assertNotIn('```questions', u['body'])
                self.assertNotIn('"answer"', u['body'])

    def test_embedded_tools_name_real_tools(self):
        from config import tools as TOOLS
        known = {t['slug'] for t in TOOLS.enabled_tools()}
        for c in self.courses:
            for u in c['units']:
                if u['tool']:
                    self.assertIn(u['tool'], known,
                                  '%s/%s embeds unknown tool %r'
                                  % (c['slug'], u['slug'], u['tool']))

    def test_practical_items_have_a_tolerance_band(self):
        found = 0
        for c in self.courses:
            for u in c['units']:
                for q in u['questions']:
                    if q['kind'] == 'practical':
                        found += 1
                        self.assertGreater(q['tolerance'], 0)
                        self.assertTrue(q['unit'], 'practical item needs a unit label')
        self.assertGreater(found, 0, 'the brief requires practical items')

    def test_no_answers_reach_the_client(self):
        for c in self.courses:
            for u in c['units']:
                for q in academy.public_unit(u)['questions']:
                    self.assertNotIn('answer', q)
                    self.assertNotIn('why', q)

    def test_public_course_hides_answers_and_marks_locks(self):
        c = academy.course('foundations')
        pub = academy.public_course(c, unlocked=False)
        self.assertFalse(pub['unit_list'][0]['locked'], 'first unit must be free')
        self.assertTrue(pub['unit_list'][1]['locked'])
        unlocked = academy.public_course(c, unlocked=True)
        self.assertFalse(any(u['locked'] for u in unlocked['unit_list']))


class Parsing(unittest.TestCase):
    def write(self, text, name='01-x.md'):
        d = tempfile.mkdtemp(dir=_TMP)
        p = os.path.join(d, name)
        with open(p, 'w', encoding='utf-8') as fh:
            fh.write(text)
        return p

    def test_missing_front_matter_is_an_error(self):
        p = self.write('no front matter here')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_missing_title_is_an_error(self):
        p = self.write('---\nsummary: x\n---\n\nbody')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_bad_json_in_questions_is_an_error(self):
        p = self.write('---\ntitle: T\n---\n\nbody\n\n```questions\n[{oops}]\n```\n')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_out_of_range_answer_is_an_error(self):
        p = self.write('---\ntitle: T\n---\n\nb\n\n```questions\n'
                       '[{"q":"x","options":["a","b"],"answer":5}]\n```\n')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_single_option_question_is_an_error(self):
        p = self.write('---\ntitle: T\n---\n\nb\n\n```questions\n'
                       '[{"q":"x","options":["a"],"answer":0}]\n```\n')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_practical_without_an_answer_is_an_error(self):
        p = self.write('---\ntitle: T\n---\n\nb\n\n```questions\n'
                       '[{"q":"x","kind":"practical"}]\n```\n')
        with self.assertRaises(academy.ContentError):
            academy.parse_unit(p)

    def test_order_comes_from_the_filename(self):
        p = self.write('---\ntitle: T\n---\n\nbody', name='07-later.md')
        u = academy.parse_unit(p)
        self.assertEqual(u['order'], 7)
        self.assertEqual(u['slug'], 'later')


class Grading(unittest.TestCase):
    def setUp(self):
        self.unit = {'questions': [
            {'kind': 'choice', 'q': 'a', 'options': ['x', 'y'], 'answer': 1, 'why': 'w'},
            {'kind': 'choice', 'q': 'b', 'options': ['x', 'y'], 'answer': 0, 'why': 'w'},
            {'kind': 'choice', 'q': 'c', 'options': ['x', 'y'], 'answer': 0, 'why': 'w'},
            {'kind': 'choice', 'q': 'd', 'options': ['x', 'y'], 'answer': 0, 'why': 'w'},
            {'kind': 'choice', 'q': 'e', 'options': ['x', 'y'], 'answer': 0, 'why': 'w'},
        ]}

    def test_all_correct_passes(self):
        r = academy.grade(self.unit, {'0': 1, '1': 0, '2': 0, '3': 0, '4': 0})
        self.assertEqual(r['percent'], 100)
        self.assertTrue(r['passed'])

    def test_a_list_of_answers_grades_the_same_as_an_object(self):
        """The pages post an object, but a list is an equally natural shape
        for a client to send and used to raise AttributeError inside the
        grader, which Flask turned into a 500 on the live endpoint."""
        as_list = academy.grade(self.unit, [1, 0, 0, 0, 0])
        as_dict = academy.grade(self.unit, {'0': 1, '1': 0, '2': 0, '3': 0, '4': 0})
        self.assertEqual(as_list['percent'], 100)
        self.assertEqual(as_list['percent'], as_dict['percent'])

    def test_junk_submissions_score_zero_instead_of_raising(self):
        """Grading is the one place that touches untrusted input directly."""
        for junk in (None, 'cheat', 7, 3.5, [], {}, True, [[1]], {'x': 'y'}):
            with self.subTest(junk=junk):
                r = academy.grade(self.unit, junk)
                self.assertFalse(r['passed'])
                self.assertEqual(len(r['results']), len(self.unit['questions']),
                                 'every question still needs a verdict')

    def test_a_partial_list_grades_the_answers_it_has(self):
        r = academy.grade(self.unit, [1, 0])
        self.assertEqual(r['percent'], 40)
        self.assertFalse(r['passed'])

    def test_eighty_percent_is_the_pass_mark(self):
        r = academy.grade(self.unit, {'0': 1, '1': 0, '2': 0, '3': 0, '4': 1})
        self.assertEqual(r['percent'], 80)
        self.assertTrue(r['passed'], '80% must pass, per the brief')

    def test_just_below_eighty_fails(self):
        r = academy.grade(self.unit, {'0': 1, '1': 0, '2': 0, '3': 1, '4': 1})
        self.assertEqual(r['percent'], 60)
        self.assertFalse(r['passed'])

    def test_missing_and_junk_answers_are_wrong_not_crashes(self):
        r = academy.grade(self.unit, {'0': None, '1': 'abc', '2': [], '3': 0})
        self.assertEqual(r['correct'], 1)
        self.assertFalse(r['passed'])

    def test_no_answers_at_all(self):
        r = academy.grade(self.unit, {})
        self.assertEqual(r['correct'], 0)
        self.assertFalse(r['passed'])

    def test_feedback_explains_every_question(self):
        r = academy.grade(self.unit, {'0': 1})
        self.assertEqual(len(r['results']), 5)
        for item in r['results']:
            self.assertEqual(item['why'], 'w')

    def test_practical_accepts_within_tolerance_and_rejects_outside(self):
        u = {'questions': [{'kind': 'practical', 'q': 'score?', 'answer': -6.0,
                            'tolerance': 1.5, 'unit': 'kcal/mol', 'why': 'w'}]}
        self.assertTrue(academy.grade(u, {'0': -7.4})['passed'])
        self.assertTrue(academy.grade(u, {'0': -6.0})['passed'])
        self.assertFalse(academy.grade(u, {'0': -3.0})['passed'])
        self.assertFalse(academy.grade(u, {'0': 'not a number'})['passed'])

    def test_mastery_covers_every_question_in_the_course(self):
        c = academy.course('foundations')
        pub = academy.public_mastery(c)
        self.assertEqual(len(pub['questions']), c['question_count'])
        self.assertTrue(all('unit' in q for q in pub['questions']))
        for q in pub['questions']:
            self.assertNotIn('answer', q)


class ProgressAndCertificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert 'sb-academy-test-' in db.SQLITE_PATH, db.SQLITE_PATH
        db.init_db()
        db.run_migrations()

    def setUp(self):
        self.conn = db.connect()
        self.uid = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ('a%d' % id(self), 'x'))
        self.conn.commit()
        self.course = academy.course('foundations')

    def tearDown(self):
        self.conn.close()

    def passing(self):
        return {'score': 1.0, 'passed': True}

    def failing(self):
        return {'score': 0.2, 'passed': False}

    def test_attempt_is_recorded_once_not_per_retake(self):
        for _ in range(4):
            academy.record_attempt(self.conn, self.uid, 'foundations', 'targets',
                                   self.failing())
        rows = self.conn.all('SELECT attempts FROM academy_progress WHERE user_id = ?',
                             (self.uid,))
        self.assertEqual(len(rows), 1, 'retakes must upsert, not add rows')
        self.assertEqual(rows[0]['attempts'], 4)

    def test_best_score_is_kept_and_a_pass_is_not_undone(self):
        academy.record_attempt(self.conn, self.uid, 'foundations', 'targets',
                               self.passing())
        academy.record_attempt(self.conn, self.uid, 'foundations', 'targets',
                               self.failing())
        p = academy.progress(self.conn, self.uid, 'foundations')['foundations']['targets']
        self.assertEqual(p['best_score'], 1.0)
        self.assertTrue(p['completed'], 'a later bad attempt must not revoke a pass')

    def test_course_progress_counts_and_points_at_the_next_unit(self):
        first = self.course['units'][0]['slug']
        academy.record_attempt(self.conn, self.uid, 'foundations', first, self.passing())
        cp = academy.course_progress(self.conn, self.uid, self.course)
        self.assertEqual(cp['completed'], 1)
        self.assertEqual(cp['total'], len(self.course['units']))
        self.assertEqual(cp['next'], self.course['units'][1]['slug'])
        self.assertFalse(cp['finished'])

    def test_finishing_every_unit_marks_the_course_finished(self):
        for u in self.course['units']:
            academy.record_attempt(self.conn, self.uid, 'foundations', u['slug'],
                                   self.passing())
        cp = academy.course_progress(self.conn, self.uid, self.course)
        self.assertTrue(cp['finished'])
        self.assertEqual(cp['percent'], 100)
        self.assertIsNone(cp['next'])

    def test_progress_is_per_user(self):
        academy.record_attempt(self.conn, self.uid, 'foundations', 'targets',
                               self.passing())
        other = self.conn.insert(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)", ('b', 'x'))
        self.conn.commit()
        self.assertEqual(academy.progress(self.conn, other), {})

    def test_certificate_code_is_long_and_unguessable(self):
        cert = academy.issue_certificate(self.conn, self.uid, 'foundations', 0.9)
        self.assertGreaterEqual(len(cert['code']), 16)
        self.assertTrue(all(ch in '0123456789abcdef' for ch in cert['code']))

    def test_reissuing_returns_the_same_code(self):
        a = academy.issue_certificate(self.conn, self.uid, 'foundations', 0.9)
        b = academy.issue_certificate(self.conn, self.uid, 'foundations', 1.0)
        self.assertEqual(a['code'], b['code'],
                         'a shared verification URL must keep working')
        rows = self.conn.all('SELECT id FROM academy_certificates WHERE user_id = ?',
                             (self.uid,))
        self.assertEqual(len(rows), 1)

    def test_verification_returns_the_holder_and_course(self):
        cert = academy.issue_certificate(self.conn, self.uid, 'foundations', 0.92)
        got = academy.verify_certificate(self.conn, cert['code'])
        self.assertIsNotNone(got)
        self.assertEqual(got['course'], self.course['title'])
        self.assertEqual(got['score'], 92)

    def test_verification_rejects_bad_codes_without_touching_the_database(self):
        for bad in (None, '', 'zzzz', "' OR 1=1 --", 'NOT-HEX', '12 34'):
            self.assertIsNone(academy.verify_certificate(self.conn, bad))

    def test_verification_of_an_unknown_but_well_formed_code_is_none(self):
        self.assertIsNone(academy.verify_certificate(self.conn, 'deadbeefdeadbeef00'))

class StatedCounts(unittest.TestCase):
    """The number of courses the site claims must be the number that exist.

    The Academy page, its three meta tags and the for-labs page all said
    "Three courses" while five shipped. The tool registry has had a guard
    against exactly this since the nav advertised a different number of tools
    than it offered; the Academy had none, because when the copy was written
    the count happened to be right.
    """

    WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six',
             7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}

    def test_no_page_states_the_wrong_course_count(self):
        actual = len(academy.load_all())
        correct = self.WORDS.get(actual, str(actual))
        wrong = {w for n, w in self.WORDS.items() if n != actual}

        pattern = re.compile(r'\b(%s)\s+(?:full\s+)?courses\b'
                             % '|'.join(sorted(wrong)), re.I)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        targets = (glob.glob(os.path.join(root, 'frontend', '*.html'))
                   + glob.glob(os.path.join(root, 'config', '*.py')))
        for path in targets:
            with open(path, encoding='utf-8') as fh:
                for lineno, line in enumerate(fh, 1):
                    found = pattern.search(line)
                    self.assertIsNone(
                        found,
                        '%s:%d says "%s courses" but %d ship, so the correct '
                        'word is "%s"'
                        % (os.path.basename(path), lineno,
                           found.group(1) if found else '', actual, correct))


class PracticalItemsCheckTheRun(unittest.TestCase):
    """A practical item is answered by running the tool, not by typing a number.

    The brief asks for exactly this: "The grader accepts a tolerance band and
    checks the user's actual run in the results library." Without the second
    half, the one part of the Academy designed to land a student inside the
    product is answered by reading the number off a classmate.
    """

    Q = {'kind': 'practical', 'q': 'Dock it and report the RMSD.',
         'answer': 1.0, 'tolerance': 1.0, 'unit': 'A', 'tool': 'docking',
         'why': 'Benzamidine in trypsin redocks well.'}

    def setUp(self):
        self.conn = db.connect()
        self.uid = self.conn.insert(
            'INSERT INTO users (username, password_hash) VALUES (?, ?)',
            ('practical-%d' % id(self), 'x'))
        self.conn.commit()

    def tearDown(self):
        self.conn.execute('DELETE FROM usage_events WHERE user_id = ?', (self.uid,))
        self.conn.execute('DELETE FROM items WHERE user_id = ?', (self.uid,))
        self.conn.execute('DELETE FROM users WHERE id = ?', (self.uid,))
        self.conn.commit()
        self.conn.close()

    def _grade(self, given):
        return academy.grade({'questions': [dict(self.Q)]}, {'0': given},
                             conn=self.conn, user_id=self.uid)['results'][0]

    def _meter(self, tool, resource):
        self.conn.execute(
            'INSERT INTO usage_events (user_id, ident, resource, tool, units) '
            'VALUES (?, ?, ?, ?, ?)',
            (self.uid, 'u:%d' % self.uid, resource, tool, 1))
        self.conn.commit()

    def test_the_right_number_without_a_run_does_not_pass(self):
        r = self._grade('1.2')
        self.assertFalse(r['correct'])
        self.assertIs(r['ran_the_tool'], False)
        self.assertIn('no record of you running', r['why'])

    def test_the_right_number_with_a_run_passes(self):
        self._meter('dock', 'docking_jobs')
        r = self._grade('1.2')
        self.assertTrue(r['correct'])
        self.assertIs(r['ran_the_tool'], True)

    def test_a_run_does_not_excuse_a_wrong_number(self):
        self._meter('dock', 'docking_jobs')
        self.assertFalse(self._grade('9.9')['correct'])

    def test_the_tool_name_need_not_match_exactly(self):
        """A question says "docking"; the meter writes "dock"."""
        self._meter('/dock', 'docking_jobs')
        self.assertIs(academy.has_run(self.conn, self.uid, 'docking'), True)

    def test_another_tool_does_not_count(self):
        self._meter('admet', 'prediction_tools')
        self.assertIs(academy.has_run(self.conn, self.uid, 'docking'), False)
        self.assertIs(academy.has_run(self.conn, self.uid, 'admet'), True)

    def test_a_saved_artifact_counts_as_a_run(self):
        self.conn.execute(
            'INSERT INTO items (user_id, kind, name, data, bytes) '
            'VALUES (?, ?, ?, ?, ?)', (self.uid, 'docking', 'run', '{}', 5))
        self.conn.commit()
        self.assertIs(academy.has_run(self.conn, self.uid, 'docking'), True)

    def test_an_old_run_does_not_count(self):
        self.conn.execute(
            'INSERT INTO items (user_id, kind, name, data, bytes, created_at) '
            "VALUES (?, ?, ?, ?, ?, datetime('now', '-400 days'))",
            (self.uid, 'docking', 'ancient', '{}', 5))
        self.conn.commit()
        self.assertIs(academy.has_run(self.conn, self.uid, 'docking'), False)

    def test_an_unanswerable_check_does_not_block(self):
        """None, never False: nobody is failed over a database hiccough."""
        self.assertIsNone(academy.has_run(None, self.uid, 'docking'))
        self.assertIsNone(academy.has_run(self.conn, None, 'docking'))
        self.assertIsNone(academy.has_run(self.conn, self.uid, None))
        r = academy.grade({'questions': [dict(self.Q)]}, {'0': '1.2'})
        self.assertTrue(r['results'][0]['correct'],
                        'grading without a database must still work')

    def test_a_signed_out_visitor_is_not_blocked(self):
        """The first unit of every course is open and must stay answerable."""
        r = academy.grade({'questions': [dict(self.Q)]}, {'0': '1.2'},
                          conn=self.conn, user_id=None)
        self.assertTrue(r['results'][0]['correct'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
