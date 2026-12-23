#!/usr/bin/env python3
"""Cross-check the frontend's API calls against the routes the backend defines.

Catches the class of bug that has bitten this project repeatedly: a page calls
a route that does not exist, or sends a field name the handler never reads, and
nothing fails loudly. The page just shows an error and every route looks green.

Standard library only, so it runs without the virtualenv.

    python3 scripts/audit_api.py
    python3 scripts/audit_api.py --json
    python3 scripts/audit_api.py --strict     # exit 1 on any mismatch
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_DIR = os.path.join(ROOT, 'frontend', 'assets', 'js')
APP = os.path.join(ROOT, 'app.py')


def read(p):
    with open(p, 'r', encoding='utf-8', errors='replace') as fh:
        return fh.read()


def backend_routes():
    """{path: {'methods': [...], 'keys': {...}, 'func': name, 'line': n}}"""
    src = read(APP)
    lines = src.splitlines()
    routes = {}
    pat = re.compile(r"@app\.route\(\s*'([^']+)'(?:\s*,\s*methods=\[([^\]]*)\])?")
    marks = []
    for i, line in enumerate(lines):
        m = pat.search(line)
        if m:
            methods = re.findall(r"'(\w+)'", m.group(2) or "'GET'")
            marks.append((i, m.group(1), methods or ['GET']))
    for n, (i, path, methods) in enumerate(marks):
        end = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        block = '\n'.join(lines[i:end])
        fn = re.search(r'\ndef (\w+)\(', block)
        # Field names the handler reads out of the JSON body.
        keys = set(re.findall(r"(?:data|payload|j|body\(\))\.get\(\s*'([^']+)'", block))
        keys |= set(re.findall(r"body\(\)\[\s*'([^']+)'\s*\]", block))
        # The same path is often registered more than once, one decorator per
        # method (/items is a GET and a POST). Merge them, or the second
        # registration hides the first and every call to it looks wrong.
        if path in routes:
            routes[path]['methods'] = sorted(set(routes[path]['methods']) | set(methods))
            routes[path]['keys'] |= keys
            routes[path]['func'] += ', ' + (fn.group(1) if fn else '?')
        else:
            routes[path] = {'methods': list(methods), 'keys': keys,
                            'func': fn.group(1) if fn else '?', 'line': i + 1}
    return routes


def frontend_calls():
    """Every SB.api call site, with the body keys it sends."""
    calls = []
    for base in sorted(os.listdir(JS_DIR)):
        if not base.endswith('.js'):
            continue
        src = read(os.path.join(JS_DIR, base))
        for m in re.finditer(r"\bapi\(\s*('([^']*)'|`([^`]*)`)", src):
            path = m.group(2) if m.group(2) is not None else m.group(3)
            line = src[:m.start()].count('\n') + 1
            # Grab the call's arguments so the body keys can be read out.
            tail = src[m.end():m.end() + 900]
            depth, cut = 1, len(tail)
            for j, ch in enumerate(tail):
                if ch in '([{':
                    depth += 1
                elif ch in ')]}':
                    depth -= 1
                    if depth == 0:
                        cut = j
                        break
            args = tail[:cut]
            # `{ body, timeout }` is ES6 shorthand for `{ body: body }`, so a
            # bare `body` property means a POST just as much as `body:` does.
            has_body = bool(re.search(r'\bbody\s*[:,}]', args))
            method = 'POST' if has_body else 'GET'
            mm = re.search(r"method\s*:\s*'(\w+)'", args)
            if mm:
                method = mm.group(1)
            body_m = re.search(r'body\s*:\s*\{', args)
            # Body built elsewhere: the keys cannot be read from the call site.
            opaque = has_body and not body_m
            keys = set()
            if body_m:
                seg = args[body_m.end():]
                d, stop = 1, len(seg)
                for j, ch in enumerate(seg):
                    if ch == '{':
                        d += 1
                    elif ch == '}':
                        d -= 1
                        if d == 0:
                            stop = j
                            break
                inner = seg[:stop]
                # Top-level keys only; nested object literals are skipped.
                lvl = 0
                for km in re.finditer(r'([{}\[\]]|(\w+)\s*:)', inner):
                    tok = km.group(1)
                    if tok in '{[':
                        lvl += 1
                    elif tok in '}]':
                        lvl -= 1
                    elif lvl == 0 and km.group(2):
                        keys.add(km.group(2))
                keys |= set(re.findall(r'\.\.\.(\w+)', inner))
            calls.append({'file': base, 'line': line, 'path': path,
                          'method': method, 'keys': keys,
                          'spread': opaque or bool(re.search(r'\.\.\.', args))})
    calls.extend(_toolpage_calls())
    return calls


def _toolpage_calls():
    """Endpoints reached through the shared tool-page runtime.

    `assets/js/toolkit.js` posts to `spec.endpoint`, so the literal path sits
    in an `endpoint: '/x'` property rather than inside an `api('/x')` call.
    Without this, thirteen genuinely wired tools report as routes that no page
    calls, which is the opposite of what this audit is for: a standing list of
    false positives stops being read, and then a real one hides in it.

    The body keys cannot be recovered from the call site -- the runtime builds
    the body from the field ids, or from the page's own `payload()` -- so these
    are marked `spread`, the same treatment as any other call whose body is
    assembled elsewhere.
    """
    out = []
    for base in sorted(os.listdir(JS_DIR)):
        if not base.endswith('.js'):
            continue
        src = read(os.path.join(JS_DIR, base))
        for m in re.finditer(r"\bendpoint\s*:\s*'([^']+)'", src):
            out.append({'file': base,
                        'line': src[:m.start()].count('\n') + 1,
                        'path': m.group(1), 'method': 'POST',
                        'keys': set(), 'spread': True})
    return out


def normalise(path):
    """Turn a JS-built path into the Flask rule it should match.

    A literal ending in a slash is a prefix that gets an id concatenated onto
    it, as in api('/items/' + id), so it stands for a one-segment parameter.
    """
    p = path.split('?', 1)[0]
    p = re.sub(r'\$\{[^}]*\}', '<var>', p)
    if p.endswith('/') and p != '/':
        p += '<var>'
    return p.rstrip('/') or '/'


def match_route(path, routes):
    want = normalise(path)
    for rule in routes:
        canon = re.sub(r'<[^>]+>', '<var>', rule).rstrip('/') or '/'
        if canon == want:
            return rule
    # A concatenated id, e.g. api('/items/' + id)
    if want.endswith('/<var>'):
        return None
    for rule in routes:
        canon = re.sub(r'<[^>]+>', '<var>', rule).rstrip('/') or '/'
        if canon == want + '/<var>':
            return rule
    return None


def main():
    routes = backend_routes()
    calls = frontend_calls()
    problems = []

    for c in calls:
        rule = match_route(c['path'], routes)
        if rule is None:
            problems.append({'kind': 'no-such-route', 'file': c['file'], 'line': c['line'],
                             'detail': "frontend calls %s; no Flask route matches" % c['path']})
            continue
        r = routes[rule]
        if c['method'] not in r['methods'] and not (
                c['method'] == 'GET' and 'GET' in r['methods']):
            problems.append({'kind': 'method-mismatch', 'file': c['file'], 'line': c['line'],
                             'detail': '%s called with %s; route allows %s'
                                       % (rule, c['method'], ','.join(r['methods']))})
        if c['keys'] and r['keys'] and not c['spread']:
            unknown = sorted(c['keys'] - r['keys'])
            if unknown:
                problems.append({'kind': 'unread-field', 'file': c['file'], 'line': c['line'],
                                 'detail': '%s sends %s; handler reads only %s'
                                           % (rule, ', '.join(unknown),
                                              ', '.join(sorted(r['keys'])) or '(nothing)')})

    called = {match_route(c['path'], routes) for c in calls}
    # Routes reached by something other than SB.api, or by an external client.
    EXEMPT = {'/', '/health', '/<path:_routes>', '/register', '/login', '/logout',
              '/bert/chat', '/admin/feedback', '/drug_classes', '/admet/references',
              '/hf/models', '/dock/validate/<job_id>', '/dock/<job_id>',
              '/items/<int:item_id>', '/admin/users/<int:user_id>'}
    unused = sorted(p for p in routes if p not in called and p not in EXEMPT)

    if '--json' in sys.argv:
        print(json.dumps({'problems': problems, 'unused_routes': unused,
                          'route_count': len(routes), 'call_count': len(calls)}, indent=2))
    else:
        print('Backend routes: %d    Frontend api() calls: %d' % (len(routes), len(calls)))
        print('\n=== Mismatches (%d) ===' % len(problems))
        for p in problems:
            print('  %-16s %s:%d  %s' % (p['kind'], p['file'], p['line'], p['detail']))
        if not problems:
            print('  none')
        print('\n=== Routes no page calls (%d) ===' % len(unused))
        for u in unused:
            print('  %-34s %s  (app.py:%d)' % (u, routes[u]['func'], routes[u]['line']))

    if '--strict' in sys.argv and problems:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
