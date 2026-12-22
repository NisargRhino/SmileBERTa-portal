#!/usr/bin/env python3
"""Write config/tools.py into the frontend, between generated markers.

The site is static with no build step, so the browser cannot import the Python
registry. This copies it into `frontend/assets/js/core.js` instead, replacing
only the block between the markers, and leaves the rest of the file alone.

    python3 scripts/sync_registry.py           # rewrite if out of date
    python3 scripts/sync_registry.py --check   # exit 1 if out of date

`tests/test_registry.py` runs --check, so an edit to the registry that is never
synced fails the build rather than shipping a stale list to visitors.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import pricing as PRICING
from config import site as S                                     # noqa: E402
from config import tools as T                                    # noqa: E402

CORE = os.path.join(ROOT, 'frontend', 'assets', 'js', 'core.js')
BEGIN = '  /* ── BEGIN GENERATED REGISTRY ───────────────────────────────────────────'
END = '  /* ── END GENERATED REGISTRY ─────────────────────────────────────────────── */'


def js_literal(value, indent):
    """A JSON value, re-indented so the generated block reads like the file."""
    text = json.dumps(value, ensure_ascii=False, indent=2)
    pad = ' ' * indent
    return ('\n' + pad).join(text.splitlines())


def block():
    """The generated section of core.js."""
    T.validate()
    tools = [{
        'id': t['id'],
        'href': t['slug'],
        'icon': t['icon'],
        'title': t['name'],
        'desc': t['short'],
        'long': t['long'],
        'category': t['category'],
        'tags': t['tags'],
        'badge': t['tags'][0],
        'colour': t['badge_colour'],
        'tier': t['tier'],
        'cost': t['cost_class'],
        'agent': t['bert_tool'],
    } for t in T.enabled_tools()]
    learn = [{'href': g['slug'], 'icon': g['icon'], 'title': g['name'], 'desc': g['short']}
             for g in T.LEARN]
    n = T.tool_count()

    lines = [
        BEGIN,
        '     Generated from config/tools.py by scripts/sync_registry.py.',
        '     Do not edit by hand: edit the registry and run the generator.',
        '     tests/test_registry.py fails if this block is out of date. */',
        '  const TOOLS = %s;' % js_literal(tools, 2),
        '  const LEARN = %s;' % js_literal(learn, 2),
        '  // The count, so no headline, nav label or pricing row types it in.',
        '  const TOOL_COUNT = %d;' % n,
        '  const TOOL_COUNT_WORD = %s;' % json.dumps(T.spelled(n)),
        '  const AGENT_SKILLS = %s;' % js_literal(T.agent_skills(), 2),
        '  const TOOL_CATEGORIES = %s;' % js_literal(T.CATEGORIES, 2),
        '  // Accelerator wording, fixed. It names a cohort and a centre; it does',
        '  // not claim investment, funding or endorsement, and must not be reworded.',
        '  const BACKERS = %s;' % js_literal(S.BACKERS, 2),
        '  const BACKERS_LINE = %s;' % json.dumps(S.BACKERS_LINE),
        '  const PROGRAM = %s;' % js_literal(
            {'name': S.PROGRAM_NAME, 'window': S.PROGRAM_WINDOW,
             'demo_day': S.PROGRAM_DEMO_DAY}, 2),
        '  // Plans, baked in so /pricing renders instantly. The API adds only',
        '  // what can be bought; it never supplies a number this does not have.',
        '  const TIERS = %s;' % js_literal(PRICING.TIERS, 2),
        '  const PACKS = %s;' % js_literal(PRICING.OVERAGE_PACKS, 2),
        '  const LINKS = %s;' % js_literal(
            {'github': S.GITHUB_URL, 'huggingface': S.HUGGINGFACE_URL,
             'linkedin': S.LINKEDIN_URL, 'email': S.FOUNDER_EMAIL}, 2),
        END,
    ]
    return '\n'.join(lines)


def current(src):
    m = re.search(re.escape(BEGIN) + r'[\s\S]*?' + re.escape(END), src)
    return m


def main():
    with open(CORE, 'r', encoding='utf-8') as fh:
        src = fh.read()
    new = block()
    m = current(src)
    if not m:
        print('core.js has no generated registry markers; add them first', file=sys.stderr)
        return 2
    if m.group(0) == new:
        print('registry in sync (%d tools)' % T.tool_count())
        return 0
    if '--check' in sys.argv:
        print('registry OUT OF DATE: run python3 scripts/sync_registry.py', file=sys.stderr)
        return 1
    with open(CORE, 'w', encoding='utf-8') as fh:
        fh.write(src[:m.start()] + new + src[m.end():])
    print('registry written to frontend/assets/js/core.js (%d tools)' % T.tool_count())
    return 0


if __name__ == '__main__':
    sys.exit(main())
