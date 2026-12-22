"""Phase 9: content parsing, grading, progress and certificates.

The content tests run against the real course files, so a typo in a lesson
fails the suite rather than reaching a student.
"""
import os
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

    def test_three_courses_ship(self):
        slugs = sorted(c['slug'] for c in self.courses)
        self.assertEqual(slugs, ['admet', 'docking', 'foundations'])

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


if __name__ == '__main__':
    unittest.main(verbosity=2)
