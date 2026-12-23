"""Phase 9: SmileBERTa Academy.

Courses live on disk under content/academy/, not in the database, so they are
version controlled and reviewable in a pull request. A loader reads them into
the database on start.

The brief asks for YAML. This uses Markdown with a small key/value front
matter block and questions in a fenced JSON block instead, because PyYAML is
not a declared dependency and the API is already close to its memory ceiling.
JSON is strict, so a malformed question file fails loudly at load rather than
silently dropping a question.

File format, one per unit:

    ---
    title: What a drug target is
    summary: Why most drugs work by binding one protein.
    minutes: 8
    tool: docking            (optional, embeds a live tool)
    ---

    Markdown prose.

    ## Check

    ```questions
    [{"q": "...", "options": ["a", "b"], "answer": 0, "why": "..."}]
    ```
"""
import json
from datetime import datetime, timedelta
import os
import re

CONTENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'content', 'academy')

PASS_MARK = 0.8               # 80% to pass a unit test, per the brief
FRONT_RE = re.compile(r'^---\s*\n(.*?)\n---\s*\n', re.S)
QUESTION_BLOCK_RE = re.compile(r'```questions\s*\n(.*?)\n```', re.S)


class ContentError(Exception):
    """A course file is malformed. Loud, not silent."""


def _front_matter(text, path):
    """Parse the leading --- block. Scalars only, which is all a unit needs."""
    m = FRONT_RE.match(text)
    if not m:
        raise ContentError('%s has no front matter block' % path)
    meta = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if ':' not in line:
            raise ContentError('%s: front matter line is not key: value -> %r'
                               % (path, line))
        key, _, value = line.partition(':')
        meta[key.strip()] = value.strip()
    return meta, text[m.end():]


def _questions(body, path):
    """The fenced questions block, validated.

    Every field is checked here rather than at grading time, so a typo in a
    course file is found when the file is loaded, not when a student is
    halfway through a test.
    """
    m = QUESTION_BLOCK_RE.search(body)
    if not m:
        return [], body
    try:
        items = json.loads(m.group(1))
    except ValueError as e:
        raise ContentError('%s: questions block is not valid JSON: %s' % (path, e)) from e
    if not isinstance(items, list):
        raise ContentError('%s: questions must be a list' % path)

    out = []
    for i, q in enumerate(items):
        where = '%s question %d' % (path, i + 1)
        if not isinstance(q, dict):
            raise ContentError('%s is not an object' % where)
        text = (q.get('q') or '').strip()
        if not text:
            raise ContentError('%s has no question text' % where)

        kind = q.get('kind', 'choice')
        if kind == 'practical':
            # A practical item is answered by running the real tool. It has a
            # numeric answer and a tolerance rather than options.
            if 'answer' not in q:
                raise ContentError('%s is practical but has no answer' % where)
            try:
                answer = float(q['answer'])
                tolerance = float(q.get('tolerance', 0.5))
            except (TypeError, ValueError) as e:
                raise ContentError('%s has a non-numeric answer or tolerance' % where) from e
            out.append({'kind': 'practical', 'q': text, 'answer': answer,
                        'tolerance': abs(tolerance), 'unit': q.get('unit', ''),
                        'tool': q.get('tool'), 'why': (q.get('why') or '').strip()})
            continue

        options = q.get('options')
        if not isinstance(options, list) or len(options) < 2:
            raise ContentError('%s needs at least two options' % where)
        try:
            answer = int(q['answer'])
        except (KeyError, TypeError, ValueError) as e:
            raise ContentError('%s has no integer answer index' % where) from e
        if not 0 <= answer < len(options):
            raise ContentError('%s answer index %d is outside its %d options'
                               % (where, answer, len(options)))
        out.append({'kind': 'choice', 'q': text,
                    'options': [str(o) for o in options],
                    'answer': answer, 'why': (q.get('why') or '').strip()})

    return out, body[:m.start()] + body[m.end():]


def parse_unit(path):
    """One unit file into a dict."""
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    meta, body = _front_matter(text, path)
    questions, prose = _questions(body, path)
    if not meta.get('title'):
        raise ContentError('%s has no title' % path)
    slug = os.path.splitext(os.path.basename(path))[0]
    order = 0
    if '-' in slug and slug.split('-')[0].isdigit():
        order = int(slug.split('-')[0])
        slug = slug.split('-', 1)[1]
    return {
        'slug': slug,
        'order': order,
        'title': meta['title'],
        'summary': meta.get('summary', ''),
        'minutes': int(meta.get('minutes') or 8),
        'tool': meta.get('tool') or None,
        'tool_input': meta.get('tool_input') or None,
        'body': prose.strip(),
        'questions': questions,
    }


def parse_course(directory):
    """A course directory into a dict, units in file order."""
    meta_path = os.path.join(directory, 'course.md')
    if not os.path.exists(meta_path):
        raise ContentError('%s has no course.md' % directory)
    with open(meta_path, encoding='utf-8') as fh:
        meta, body = _front_matter(fh.read(), meta_path)
    if not meta.get('title'):
        raise ContentError('%s has no title' % meta_path)

    units = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith('.md') or name == 'course.md':
            continue
        units.append(parse_unit(os.path.join(directory, name)))
    units.sort(key=lambda u: (u['order'], u['slug']))
    if not units:
        raise ContentError('%s has no units' % directory)

    return {
        'slug': os.path.basename(directory.rstrip(os.sep)),
        'title': meta['title'],
        'summary': meta.get('summary', ''),
        'level': meta.get('level', 'Foundation'),
        'intro': body.strip(),
        'units': units,
        'minutes': sum(u['minutes'] for u in units),
        'question_count': sum(len(u['questions']) for u in units),
    }


_cache = {'courses': None}


def load_all(force=False):
    """Every course, parsed once and kept.

    A broken course file raises rather than being skipped: a course that
    silently loses its last unit is worse than one that fails to load.
    """
    if _cache['courses'] is not None and not force:
        return _cache['courses']
    courses = []
    if os.path.isdir(CONTENT_DIR):
        for name in sorted(os.listdir(CONTENT_DIR)):
            path = os.path.join(CONTENT_DIR, name)
            if os.path.isdir(path):
                courses.append(parse_course(path))
    _cache['courses'] = courses
    return courses


def course(slug):
    for c in load_all():
        if c['slug'] == slug:
            return c
    return None


def unit(course_slug, unit_slug):
    c = course(course_slug)
    if not c:
        return None, None
    for u in c['units']:
        if u['slug'] == unit_slug:
            return c, u
    return c, None


def public_course(c, unlocked=True):
    """A course for listing: no question answers, ever."""
    return {
        'slug': c['slug'], 'title': c['title'], 'summary': c['summary'],
        'level': c['level'], 'minutes': c['minutes'],
        'units': len(c['units']), 'questions': c['question_count'],
        'unit_list': [{'slug': u['slug'], 'title': u['title'],
                       'summary': u['summary'], 'minutes': u['minutes'],
                       'questions': len(u['questions']),
                       'tool': u['tool'],
                       # Free accounts get the first unit of every course, so
                       # anyone can start without an account decision.
                       'locked': (not unlocked) and i > 0}
                      for i, u in enumerate(c['units'])],
    }


def public_unit(u):
    """A unit for study: prose and questions without their answers."""
    return {
        'slug': u['slug'], 'title': u['title'], 'summary': u['summary'],
        'minutes': u['minutes'], 'body': u['body'],
        'tool': u['tool'], 'tool_input': u['tool_input'],
        'questions': [{'q': q['q'], 'kind': q['kind'],
                       'options': q.get('options', []),
                       'unit': q.get('unit', ''), 'tool': q.get('tool')}
                      for q in u['questions']],
    }


def _submitted(answers):
    """Normalise a submission into {index: value}.

    The pages send an object keyed by question index, but a list is just as
    natural a thing for a client to send and used to raise AttributeError
    inside the grader, which Flask turned into a 500. Grading is the one place
    that handles untrusted input directly, so an unusable shape becomes an
    empty submission, scored zero, rather than a crash.
    """
    if isinstance(answers, dict):
        return answers
    if isinstance(answers, (list, tuple)):
        return {i: v for i, v in enumerate(answers)}
    return {}


RUN_WINDOW_DAYS = 30


def has_run(conn, user_id, tool, since_days=RUN_WINDOW_DAYS):
    """Did this student actually run that tool recently?

    The brief says a practical item is checked against the student's real run,
    not against a number they typed. Without this, "dock benzamidine into 3PTB
    and report the score" is answered by reading the answer off a classmate,
    and the one part of the Academy designed to land a student inside the
    product lands nobody anywhere.

    Two records are checked and either counts. `usage_events` is written by
    the metering for every metered call and is the harder of the two to
    arrange by accident; `items` is where a saved artifact lands. A run that
    was metered but never saved still counts, because running is what was
    asked for and saving is optional.

    Returns None, never False, when it cannot tell. The caller treats "cannot
    tell" as "do not block": failing a student over a database hiccough is
    worse than letting one through.
    """
    if conn is None or not user_id or not tool:
        return None
    want = str(tool).strip().lower().replace('-', '_')
    if not want:
        return None
    try:
        cutoff = datetime.utcnow() - timedelta(days=since_days)
        # Matched in Python, not with a LIKE, because the two names do not
        # line up in either direction: a question says `tool: "docking"`, the
        # metering writes `tool: "dock"` and `resource: "docking_jobs"`, and
        # `'%docking%'` matches none of them. Either name containing the other
        # is a match, with a floor of four characters so "dock" cannot be
        # satisfied by something unrelated and short.
        rows = conn.all(
            'SELECT DISTINCT tool, resource FROM usage_events '
            'WHERE user_id = ? AND created_at >= ?', (user_id, cutoff))
        for r in rows or ():
            for name in (r.get('tool'), r.get('resource')):
                if not name:
                    continue
                got = str(name).strip().lower().replace('-', '_').lstrip('/')
                if len(got) >= 4 and (got in want or want in got):
                    return True
        row = conn.one(
            'SELECT COUNT(*) AS n FROM items WHERE user_id = ? AND kind = ? '
            'AND created_at >= ?', (user_id, want, cutoff))
        return bool(row and row['n'])
    except Exception:
        return None


def grade(u, answers, conn=None, user_id=None):
    """Grade a submission. The answers never leave the server before this.

    Returns the score, whether it passed, and per-question feedback with the
    explanation, which is the part that actually teaches.

    `conn` and `user_id` are optional so grading stays testable without a
    database. Given them, a practical item also checks that the student really
    ran the tool, which is what makes it practical.
    """
    answers = _submitted(answers)
    results = []
    correct = 0
    for i, q in enumerate(u['questions']):
        given = answers.get(str(i), answers.get(i))
        ok = False
        if q['kind'] == 'practical':
            try:
                in_band = abs(float(given) - q['answer']) <= q['tolerance']
            except (TypeError, ValueError):
                in_band = False
            ran = has_run(conn, user_id, q.get('tool'))
            # `ran is False` is the only blocking case. None means the check
            # could not be made, and nobody is failed for that.
            ok = bool(in_band) and ran is not False
            item = {'index': i, 'correct': ok, 'why': q['why'],
                    'expected': '%s ± %s %s' % (q['answer'], q['tolerance'],
                                                q.get('unit', '')),
                    'ran_the_tool': ran}
            if in_band and ran is False:
                # Flagged so the page does not lead with "Not quite" over a
                # number that was in fact right.
                item['needs_run'] = True
                item['why'] = (
                    'That number is in the right band, but there is no record of '
                    'you running %s in the last %d days. This question is '
                    'answered by running it. Run it and submit again. '
                    % (q.get('tool') or 'the tool', RUN_WINDOW_DAYS)) + q['why']
            results.append(item)
        else:
            try:
                ok = int(given) == q['answer']
            except (TypeError, ValueError):
                ok = False
            results.append({'index': i, 'correct': ok, 'why': q['why'],
                            'answer': q['answer']})
        if ok:
            correct += 1

    total = len(u['questions'])
    score = (correct / total) if total else 0.0
    return {
        'correct': correct, 'total': total,
        'score': round(score, 3), 'percent': round(100 * score),
        'passed': score >= PASS_MARK, 'pass_mark': round(100 * PASS_MARK),
        'results': results,
    }


# ── Progress, attempts and certificates ─────────────────────────────────────
# Content is on disk; only a user's journey through it is in the database.

import secrets                                        # noqa: E402

CERT_BYTES = 9            # 18 hex characters, unguessable by enumeration


def record_attempt(conn, user_id, course_slug, unit_slug, result):
    """Record one attempt, keeping the best score.

    Upsert rather than insert: tests are explicitly retakeable, and a row per
    attempt would make "have they passed this unit" a scan instead of a
    lookup. A later worse attempt never lowers a passed unit back to failed.
    """
    row = conn.one('SELECT id, best_score, completed, attempts FROM academy_progress '
                   'WHERE user_id = ? AND course = ? AND unit = ?',
                   (user_id, course_slug, unit_slug))
    score = float(result['score'])
    if row:
        conn.execute(
            'UPDATE academy_progress SET best_score = ?, completed = ?, '
            'attempts = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
            (max(score, float(row['best_score'])),
             1 if (result['passed'] or row['completed']) else 0,
             int(row['attempts']) + 1, row['id']))
    else:
        conn.execute(
            'INSERT INTO academy_progress (user_id, course, unit, completed, '
            'best_score, attempts) VALUES (?, ?, ?, ?, ?, ?)',
            (user_id, course_slug, unit_slug, 1 if result['passed'] else 0, score, 1))
    conn.commit()


def mark_read(conn, user_id, course_slug, unit_slug):
    """A unit with no questions is complete once it has been read."""
    row = conn.one('SELECT id FROM academy_progress WHERE user_id = ? AND '
                   'course = ? AND unit = ?', (user_id, course_slug, unit_slug))
    if row:
        conn.execute('UPDATE academy_progress SET completed = 1, '
                     'updated_at = CURRENT_TIMESTAMP WHERE id = ?', (row['id'],))
    else:
        conn.execute('INSERT INTO academy_progress (user_id, course, unit, completed) '
                     'VALUES (?, ?, ?, 1)', (user_id, course_slug, unit_slug))
    conn.commit()


def progress(conn, user_id, course_slug=None):
    """Per-unit progress, keyed course -> unit."""
    if course_slug:
        rows = conn.all('SELECT course, unit, completed, best_score, attempts '
                        'FROM academy_progress WHERE user_id = ? AND course = ?',
                        (user_id, course_slug))
    else:
        rows = conn.all('SELECT course, unit, completed, best_score, attempts '
                        'FROM academy_progress WHERE user_id = ?', (user_id,))
    out = {}
    for r in rows:
        out.setdefault(r['course'], {})[r['unit']] = {
            'completed': bool(r['completed']),
            'best_score': round(float(r['best_score']), 3),
            'attempts': int(r['attempts']),
        }
    return out


def course_progress(conn, user_id, c):
    """How far through one course a user is."""
    done = progress(conn, user_id, c['slug']).get(c['slug'], {})
    completed = sum(1 for u in c['units'] if done.get(u['slug'], {}).get('completed'))
    total = len(c['units'])
    next_unit = None
    for u in c['units']:
        if not done.get(u['slug'], {}).get('completed'):
            next_unit = u['slug']
            break
    return {
        'completed': completed, 'total': total,
        'percent': round(100.0 * completed / total) if total else 0,
        'finished': completed == total and total > 0,
        'next': next_unit,
        'units': done,
    }


def issue_certificate(conn, user_id, course_slug, score):
    """Issue a certificate, or return the one already held.

    Re-passing a course does not mint a second certificate: the verification
    URL a person has already shared must keep working and keep meaning the
    same thing.
    """
    row = conn.one('SELECT code, score, issued_at FROM academy_certificates '
                   'WHERE user_id = ? AND course = ?', (user_id, course_slug))
    if row:
        return dict(row)
    code = secrets.token_hex(CERT_BYTES)
    conn.execute('INSERT INTO academy_certificates (user_id, course, code, score) '
                 'VALUES (?, ?, ?, ?)', (user_id, course_slug, code, float(score)))
    conn.commit()
    return {'code': code, 'score': float(score), 'issued_at': None}


def certificates(conn, user_id):
    return conn.all('SELECT course, code, score, issued_at FROM academy_certificates '
                    'WHERE user_id = ? ORDER BY issued_at DESC', (user_id,))


def verify_certificate(conn, code):
    """Public lookup. Returns the holder's name and the course, nothing more."""
    if not code or not all(ch in '0123456789abcdef' for ch in str(code).lower()):
        return None
    row = conn.one(
        'SELECT c.course, c.code, c.score, c.issued_at, u.username '
        'FROM academy_certificates c JOIN users u ON u.id = c.user_id '
        'WHERE c.code = ?', (str(code).lower(),))
    if not row:
        return None
    found = course(row['course'])
    return {
        'code': row['code'],
        'holder': row['username'],
        'course': found['title'] if found else row['course'],
        'course_slug': row['course'],
        'score': round(100 * float(row['score'])),
        'issued_at': row['issued_at'],
        'units': len(found['units']) if found else None,
    }


def mastery_questions(c):
    """The mastery test: every question in the course, in unit order.

    Built from the same files the lessons use, so a question can never drift
    out of step with the unit that taught it.
    """
    items = []
    for u in c['units']:
        for q in u['questions']:
            items.append((u, q))
    return items


def grade_mastery(c, answers, conn=None, user_id=None):
    """Grade the whole-course test.

    The practical items in a mastery test are the ones that most need to be
    real, so the connection is threaded through to grade() the same way.
    """
    pairs = mastery_questions(c)
    pseudo = {'questions': [q for _u, q in pairs]}
    result = grade(pseudo, answers, conn=conn, user_id=user_id)
    for i, (u, _q) in enumerate(pairs):
        if i < len(result['results']):
            result['results'][i]['unit'] = u['title']
    return result


def public_mastery(c):
    """The mastery test for the client, answers stripped."""
    pairs = mastery_questions(c)
    return {
        'course': c['slug'], 'title': c['title'],
        'pass_mark': round(100 * PASS_MARK),
        'questions': [{'q': q['q'], 'kind': q['kind'],
                       'options': q.get('options', []),
                       'unit': u['title'], 'tool': q.get('tool'),
                       'units_label': q.get('unit', '')}
                      for u, q in pairs],
    }
