#!/usr/bin/env python3
"""Report, and optionally fix, the ways an Academy quiz can be passed blind.

Two tells let someone score 80% without reading the unit:

**Position clustering.** With five questions per unit, putting four of the
five correct answers at the same index means "always pick the third option"
passes. The content was shuffled once by hand with a hash seed, which spread
the answers globally but left four units clustered: with five questions a
per-question hash lands them all in the same place often enough to matter.
A global distribution test cannot see this, because the clusters sit at
different indices and cancel out across the whole corpus.

**Length tells.** The correct option is where the explanation wants to go, so
it drifts longer than the distractors. Past about eight characters over the
next longest, it is visible at a glance.

`--fix` repairs the first by swapping the correct option with whichever option
currently sits at the target index, assigning targets round-robin within each
unit. Swapping preserves the option set, keeps the diff to two strings and one
integer per question, and cannot change the chemistry.

Length tells are reported but never auto-fixed: shortening the correct answer
without making it wrong needs a person.

    python3 scripts/balance_quizzes.py            # report
    python3 scripts/balance_quizzes.py --fix      # rebalance positions
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CONTENT = os.path.join(ROOT, 'content', 'academy')
BLOCK = re.compile(r'```questions\n(.*?)\n```', re.S)

# A unit is guessable when this share of its answers sits at one index. The
# Academy's pass mark is 80%, so matching it is the point.
PASS_MARK = 0.8
# Characters by which a correct option may exceed the next longest.
MAX_LENGTH_GAP = 8


def unit_files():
    for course in sorted(os.listdir(CONTENT)):
        cdir = os.path.join(CONTENT, course)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if name.endswith('.md') and name != 'course.md':
                yield course, name, os.path.join(cdir, name)


def read_block(path):
    text = open(path, encoding='utf-8').read()
    match = BLOCK.search(text)
    if not match:
        return text, None, None
    try:
        return text, json.loads(match.group(1)), match
    except ValueError as exc:
        raise SystemExit('%s: question block is not valid JSON: %s' % (path, exc))


def position_report(questions):
    """Which index, if any, would pass this unit on its own."""
    choices = [q for q in questions if q.get('options')]
    if not choices:
        return None
    counts = {}
    for q in choices:
        counts[q['answer']] = counts.get(q['answer'], 0) + 1
    for index, hits in sorted(counts.items()):
        if hits / len(choices) >= PASS_MARK:
            return index, hits, len(choices)
    return None


def length_tells(questions):
    out = []
    for i, q in enumerate(questions):
        options = q.get('options')
        if not options or len(options) < 2:
            continue
        correct = options[q['answer']]
        longest_other = max(len(o) for j, o in enumerate(options)
                            if j != q['answer'])
        gap = len(correct) - longest_other
        if gap >= MAX_LENGTH_GAP:
            out.append((i, gap, q['q'], correct))
    return out


def rebalance(questions):
    """Swap options so correct answers land round-robin across the indices.

    Returns the list of (question_index, old_answer, new_answer, swapped_pair)
    so the caller can rewrite the file with minimal edits.
    """
    changes = []
    target = 0
    for i, q in enumerate(questions):
        options = q.get('options')
        if not options:
            continue
        want = target % len(options)
        target += 1
        have = q['answer']
        if have == want:
            continue
        changes.append((i, have, want, (options[have], options[want])))
        options[have], options[want] = options[want], options[have]
        q['answer'] = want
    return changes


def _quoted(value):
    """A JSON string literal as it appears in these files.

    `ensure_ascii=False` is the whole point. The default escapes non-ASCII, so
    an option reading "Below 90 Å²" is looked for as "Below 90 \\u00c5\\u00b2"
    and is not found. The first version of this used the default: the option
    text was therefore left alone while the answer index was still rewritten,
    which silently moved the correct answer onto a wrong option. It marked
    "Above 140 Å²" as the blood-brain barrier threshold. The guard below is
    what makes that class of mistake impossible rather than merely fixed.
    """
    return json.dumps(value, ensure_ascii=False)


def apply_changes(text, match, changes, questions_before):
    """Rewrite the file text for a set of option swaps.

    The block is edited as text rather than re-serialised so the hand-written
    formatting survives and the diff stays to two strings and one integer per
    question.

    Every edit is then verified by re-parsing the result and checking that the
    text of each correct answer is unchanged. A swap may move an option to a
    different index; it may never change which option is right.
    """
    block = match.group(1)
    # Each question object, in order, so an `answer` is rewritten inside the
    # right one.
    spans = [m.span() for m in re.finditer(r'\{.*?\n  \}', block, re.S)]
    for index, _old, new, (a, b) in sorted(changes, key=lambda c: -c[0]):
        if index >= len(spans):
            raise SystemExit('question %d has no parseable span' % index)
        start, end = spans[index]
        chunk = block[start:end]
        # Swap via a placeholder so the second replacement cannot undo the
        # first, and fail loudly if either string is not found.
        token = '\x00SWAP\x00'
        for needle in (_quoted(a), _quoted(b)):
            if needle not in chunk:
                raise SystemExit(
                    'option %s not found in question %d; refusing to edit, '
                    'because rewriting the answer index without moving the '
                    'option is how a correct answer gets pointed at the wrong '
                    'text' % (needle, index))
        chunk = chunk.replace(_quoted(a), token, 1)
        chunk = chunk.replace(_quoted(b), _quoted(a), 1)
        chunk = chunk.replace(token, _quoted(b), 1)
        chunk, n = re.subn(r'"answer":\s*\d+', '"answer": %d' % new, chunk,
                           count=1)
        if n != 1:
            raise SystemExit('no answer field in question %d' % index)
        block = block[:start] + chunk + block[end:]

    out = text[:match.start(1)] + block + text[match.end(1):]

    # The guarantee: same questions, same correct answer text, different index.
    after_match = BLOCK.search(out)
    after = json.loads(after_match.group(1))
    if len(after) != len(questions_before):
        raise SystemExit('question count changed; refusing to write')
    for before_q, after_q in zip(questions_before, after):
        if before_q.get('q') != after_q.get('q'):
            raise SystemExit('question text changed; refusing to write')
        if not before_q.get('options'):
            continue
        want = before_q['options'][before_q['answer']]
        got = after_q['options'][after_q['answer']]
        if want != got:
            raise SystemExit(
                'the correct answer changed from %r to %r; refusing to write'
                % (want, got))
        if sorted(before_q['options']) != sorted(after_q['options']):
            raise SystemExit('the option set changed; refusing to write')
    return out


def main():
    fix = '--fix' in sys.argv
    clustered, tells, fixed = [], [], 0

    for course, name, path in unit_files():
        text, questions, match = read_block(path)
        if not questions:
            continue
        label = '%s/%s' % (course, name)

        for i, gap, prompt, correct in length_tells(questions):
            tells.append((label, i, gap, prompt, correct))

        report = position_report(questions)
        if report:
            index, hits, total = report
            clustered.append((label, index, hits, total))
            if fix:
                import copy
                before = copy.deepcopy(questions)
                changes = rebalance(questions)
                if changes:
                    open(path, 'w', encoding='utf-8').write(
                        apply_changes(text, match, changes, before))
                    fixed += 1

    print('Units where one option index would pass on its own (%d):'
          % len(clustered))
    for label, index, hits, total in clustered:
        print('  %-44s %d/%d at option %d' % (label, hits, total, index))
    if not clustered:
        print('  none')

    print()
    print('Correct options visibly longer than every distractor (%d):'
          % len(tells))
    for label, i, gap, prompt, correct in tells:
        print('  %-44s q%d  +%d chars' % (label, i, gap))
        print('      %s' % prompt[:72])
        print('      correct: %s' % correct)
    if not tells:
        print('  none')

    if fix:
        print()
        print('Rebalanced %d unit(s). Length tells are never auto-fixed: '
              'shortening the correct answer without making it wrong needs a '
              'person.' % fixed)
    return 1 if (clustered or tells) and not fix else 0


if __name__ == '__main__':
    sys.exit(main())
