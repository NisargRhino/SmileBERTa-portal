#!/usr/bin/env python3
"""Static audit of the frontend: dead controls, bad links, voice violations.

Runs on the Python standard library alone. No Playwright, no venv, no network,
so it works even when the repo's virtualenv is unavailable. What it cannot see
is runtime console errors; those are checked separately against the live site.

    python3 scripts/audit_site.py              # human-readable report
    python3 scripts/audit_site.py --json       # machine-readable
    python3 scripts/audit_site.py --strict     # exit 1 if anything is found

Checks, per page:
  * anchors with no href, href="#", or an href that resolves to nothing
  * buttons carrying an id or data hook that no script ever references
  * images whose src is not a file on disk
  * forms with neither an action nor a submit handler in script
  * references to pages that do not exist

Plus repo-wide voice checks from TEFC_LAUNCH_TASK.md section 1: em dashes and
the banned marketing vocabulary.
"""
import json
import os
import re
import sys
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND = os.path.join(ROOT, 'frontend')
JS_DIR = os.path.join(FRONTEND, 'assets', 'js')

# Words the brief bans outright. Matched case-insensitively on word boundaries.
BANNED_WORDS = [
    'leverage', 'seamless', 'unlock', 'empower', 'revolutionize', 'revolutionise',
    'game-changing', 'cutting-edge', 'robust', 'harness', 'elevate', 'transform',
    'journey', 'landscape', 'delve', 'realm', 'testament', 'tapestry',
]
# "navigate" is banned only in its figurative sense, so it is reported
# separately for a human to judge rather than failed automatically.
SOFT_WORDS = ['navigate']

# Contrast phrasing the brief bans.
CONTRAST_PATTERNS = [
    (r"\bis(?:n't|\s+not)\s+(?:just\s+)?a\b.{0,40}?,\s*it'?s\b", 'isn\'t X, it\'s Y'),
    (r"\bnot\s+\w+(?:\s+\w+){0,3},\s*but\b", 'not X, but Y'),
    (r'\brather than\b', 'rather than'),
    (r'\binstead of\b', 'instead of'),
    (r'\bmore than just\b', 'more than just'),
]


class Scanner(HTMLParser):
    """Collects the elements the audit cares about, with line numbers."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = []
        self.buttons = []
        self.images = []
        self.forms = []
        self.scripts = []
        self._in_script = False
        self._script_start = 0
        self._script_text = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        line = self.getpos()[0]
        if tag == 'a':
            self.anchors.append({'href': a.get('href'), 'line': line, 'attrs': a})
        elif tag == 'button':
            self.buttons.append({'line': line, 'attrs': a})
        elif tag == 'img':
            self.images.append({'src': a.get('src'), 'line': line})
        elif tag == 'form':
            self.forms.append({'action': a.get('action'), 'id': a.get('id'), 'line': line})
        elif tag == 'script':
            if 'src' not in a:
                self._in_script = True
                self._script_start = line
                self._script_text = []

    def handle_endtag(self, tag):
        if tag == 'script' and self._in_script:
            self.scripts.append({'line': self._script_start, 'text': ''.join(self._script_text)})
            self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self._script_text.append(data)


def page_exists(href):
    """Does an internal href resolve to something the static host will serve?

    Render (and serve_frontend.py) serve `/builder` from `builder.html`, so an
    extensionless href is checked against both forms.
    """
    target = href.split('#', 1)[0].split('?', 1)[0]
    if not target:
        return True            # bare fragment, same page
    if target.startswith('/'):
        target = target.lstrip('/')
    if not target:
        return True            # the site root
    direct = os.path.join(FRONTEND, target)
    if os.path.isfile(direct):
        return True
    if os.path.isfile(direct + '.html'):
        return True
    if os.path.isdir(direct) and os.path.isfile(os.path.join(direct, 'index.html')):
        return True
    return False


def js_for_page(name, inline_scripts):
    """Every script that could plausibly bind a handler on this page.

    Scoped to the page's own script plus the always-loaded shared runtime,
    because a handler defined in another page's script does not count.
    """
    text = ''.join(s['text'] for s in inline_scripts)
    for base in ('core.js', 'bert-launcher.js', 'bert-chat.js'):
        p = os.path.join(JS_DIR, base)
        if os.path.isfile(p):
            text += '\n' + read(p)
    stem = os.path.splitext(name)[0]
    # home.js backs index.html; classify.js backs drug_class.html.
    aliases = {'index': 'home', 'drug_class': 'classify'}
    for cand in {stem, aliases.get(stem, stem), stem.replace('-', '_')}:
        p = os.path.join(JS_DIR, cand + '.js')
        if os.path.isfile(p):
            text += '\n' + read(p)
    return text


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        return fh.read()


def hook_referenced(hook, attrs, js):
    """Is a data-* hook reachable from script?

    A handler rarely names the attribute. `data-mode` is read as
    `b.dataset.mode`, and the element is usually found by class or by a
    parent id, so all three spellings count as bound.
    """
    if hook in js:
        return True
    name = hook[5:]                                   # data-mode -> mode
    camel = re.sub(r'-(\w)', lambda m: m.group(1).upper(), name)
    if re.search(r'dataset\.%s\b' % re.escape(camel), js):
        return True
    if re.search(r"dataset\[['\"]%s['\"]\]" % re.escape(camel), js):
        return True
    return False


def audit_page(name):
    """Findings for one HTML page."""
    path = os.path.join(FRONTEND, name)
    src = read(path)
    s = Scanner()
    s.feed(src)
    js = js_for_page(name, s.scripts)
    found = []

    def add(kind, line, detail):
        found.append({'page': name, 'kind': kind, 'line': line, 'detail': detail})

    for a in s.anchors:
        href = a['href']
        if href is None:
            # An anchor with a data hook is wired by script, which is fine.
            if any(k.startswith('data-') for k in a['attrs']):
                continue
            add('anchor-no-href', a['line'], 'anchor with no href')
        elif href.strip() in ('#', ''):
            hooked = any(k.startswith('data-') or k == 'id' for k in a['attrs'])
            if not hooked:
                add('anchor-dead', a['line'], 'href="#" with no handler hook')
        elif not re.match(r'^(https?:|mailto:|tel:|javascript:|data:)', href):
            if not page_exists(href):
                add('anchor-404', a['line'], 'href does not resolve: %s' % href)

    for b in s.buttons:
        bid = b['attrs'].get('id')
        hooks = [k for k in b['attrs'] if k.startswith('data-')]
        cls = b['attrs'].get('class', '')
        if b['attrs'].get('type') == 'submit':
            continue
        if bid:
            # A script must mention the id somewhere to be able to bind it.
            if bid not in js:
                add('button-unbound', b['line'], 'button #%s referenced by no script' % bid)
        elif hooks:
            if not any(hook_referenced(hk, b['attrs'], js) for hk in hooks):
                add('button-unbound', b['line'],
                    'button with %s referenced by no script' % ', '.join(hooks))
        elif not cls and 'onclick' not in b['attrs']:
            add('button-unbound', b['line'], 'button with no id, hook or handler')

    for im in s.images:
        src_attr = im['src']
        if not src_attr:
            add('img-no-src', im['line'], 'image with no src')
        elif not re.match(r'^(https?:|data:)', src_attr):
            if not os.path.isfile(os.path.join(FRONTEND, src_attr.lstrip('/'))):
                add('img-404', im['line'], 'image file missing: %s' % src_attr)

    for f in s.forms:
        if f['action']:
            continue
        hook = f['id']
        if hook and hook in js:
            continue
        if 'addEventListener(\'submit\'' in js or 'onsubmit' in js:
            continue
        add('form-no-handler', f['line'], 'form with no action and no submit handler')

    return found


# Attributes whose value a person actually reads.
PROSE_ATTRS = {'title', 'placeholder', 'alt', 'aria-label', 'value', 'label'}


class ProseScanner(HTMLParser):
    """Text a visitor reads: text nodes plus human-facing attribute values.

    CSS and SVG are skipped entirely. `transform` is both a banned marketing
    word and the most common CSS property on the site, so scanning raw lines
    produces almost nothing but false positives.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.chunks = []          # (line, text)
        self._skip = 0
        self._svg = 0

    def handle_starttag(self, tag, attrs):
        line = self.getpos()[0]
        if tag in ('style', 'script'):
            self._skip += 1
            return
        if tag == 'svg':
            self._svg += 1
        if self._svg:
            return
        a = dict(attrs)
        if tag == 'meta' and a.get('name') in ('description', 'og:description'):
            self.chunks.append((line, a.get('content') or ''))
        if tag == 'meta' and a.get('property', '').startswith('og:'):
            self.chunks.append((line, a.get('content') or ''))
        for k, v in a.items():
            if k in PROSE_ATTRS and v and not v.startswith('http'):
                self.chunks.append((line, v))

    def handle_endtag(self, tag):
        if tag in ('style', 'script') and self._skip:
            self._skip -= 1
        if tag == 'svg' and self._svg:
            self._svg -= 1

    def handle_data(self, data):
        if self._skip or self._svg:
            return
        if data.strip():
            self.chunks.append((self.getpos()[0], data))


# JS string literals, which is where every UI string in this codebase lives.
JS_STRING = re.compile(r"""(?P<q>['"`])(?P<body>(?:\\.|(?!(?P=q))[\s\S])*)(?P=q)""")
# A literal that is plainly CSS or a selector, not prose.
CSS_LIKE = re.compile(r'(?:^|[;{])\s*[a-z-]+\s*:\s*\S|^[.#][\w-]+$|^[\w-]+:\s*[\w.%()-]+;?$')


def prose_chunks(path):
    """(line, text) pairs of reader-facing text in one file."""
    src = read(path)
    if path.endswith('.html'):
        s = ProseScanner()
        s.feed(src)
        chunks = list(s.chunks)
        # Inline scripts carry UI strings too, so scan their literals.
        for m in re.finditer(r'<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>', src, re.I):
            base = src[:m.start()].count('\n') + 1
            chunks.extend(js_prose(m.group(1), base))
        return chunks
    return js_prose(src, 1)


# Strings handed to a DOM lookup are identifiers, never prose.
DOM_ARG = re.compile(
    r"""(?:getElementById|querySelectorAll|querySelector|closest|matches|getAttribute
        |setAttribute|classList\.\w+|\$\$?|addEventListener|removeEventListener
        |createElement|getElementsByClassName|getElementsByTagName)
        \(\s*(['"`])([\s\S]*?)\1""",
    re.X)


def dom_identifiers(src):
    return {m.group(2) for m in DOM_ARG.finditer(src)}


def js_prose(src, base_line):
    out = []
    ids = dom_identifiers(src)
    for m in JS_STRING.finditer(src):
        body = m.group('body')
        if not body.strip() or CSS_LIKE.search(body.strip()):
            continue
        if body in ids:
            continue
        # Strip embedded markup so CSS inside a template literal is ignored.
        text = re.sub(r'<style[\s\S]*?</style>', ' ', body, flags=re.I)
        text = re.sub(r'style="[^"]*"', ' ', text)
        text = re.sub(r'<[^>]+>', ' ', text)
        if not text.strip():
            continue
        out.append((base_line + src[:m.start()].count('\n'), text))
    return out


def voice_findings(paths):
    """Em dashes, banned words and contrast phrasing in reader-facing text."""
    out = []
    for path in paths:
        rel = os.path.relpath(path, ROOT)
        for line, text in prose_chunks(path):
            flat = ' '.join(text.split())
            if not flat:
                continue
            if '—' in flat:
                out.append({'file': rel, 'line': line, 'kind': 'em-dash',
                            'detail': flat[:120]})
            low = flat.lower()
            for w in BANNED_WORDS:
                if re.search(r'\b%s\b' % re.escape(w), low):
                    out.append({'file': rel, 'line': line, 'kind': 'banned-word',
                                'detail': '%s: %s' % (w, flat[:100])})
            for w in SOFT_WORDS:
                if re.search(r'\b%s\b' % re.escape(w), low):
                    out.append({'file': rel, 'line': line, 'kind': 'review-word',
                                'detail': '%s: %s' % (w, flat[:100])})
            for pat, label in CONTRAST_PATTERNS:
                if re.search(pat, flat, re.I):
                    out.append({'file': rel, 'line': line, 'kind': 'contrast-phrase',
                                'detail': '%s: %s' % (label, flat[:100])})
    return out


def text_files():
    """Templates and scripts the voice rules apply to."""
    paths = []
    for base in sorted(os.listdir(FRONTEND)):
        if base.endswith('.html'):
            paths.append(os.path.join(FRONTEND, base))
    if os.path.isdir(JS_DIR):
        for base in sorted(os.listdir(JS_DIR)):
            if base.endswith('.js'):
                paths.append(os.path.join(JS_DIR, base))
    return paths


def main():
    as_json = '--json' in sys.argv
    strict = '--strict' in sys.argv
    pages = sorted(b for b in os.listdir(FRONTEND) if b.endswith('.html'))

    controls = []
    for p in pages:
        controls.extend(audit_page(p))
    voice = voice_findings(text_files())

    if as_json:
        print(json.dumps({'controls': controls, 'voice': voice}, indent=2))
    else:
        print('Pages scanned: %d' % len(pages))
        print('\n=== Dead controls and broken links (%d) ===' % len(controls))
        by_page = {}
        for c in controls:
            by_page.setdefault(c['page'], []).append(c)
        for page in sorted(by_page):
            print('\n%s' % page)
            for c in sorted(by_page[page], key=lambda x: x['line']):
                print('  L%-5d %-18s %s' % (c['line'], c['kind'], c['detail']))
        if not controls:
            print('  none')

        print('\n=== Voice violations (%d) ===' % len(voice))
        counts = {}
        for v in voice:
            counts[v['kind']] = counts.get(v['kind'], 0) + 1
        for k in sorted(counts):
            print('  %-18s %d' % (k, counts[k]))
        for v in voice:
            print('  %s:%d  %-16s %s' % (v['file'], v['line'], v['kind'], v['detail']))

    hard = [v for v in voice if v['kind'] != 'review-word']
    if strict and (controls or hard):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
