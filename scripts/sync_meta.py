#!/usr/bin/env python3
"""Write each page's title, description, canonical and social tags.

Before this, no page carried an Open Graph tag, so a link to the site pasted
into Slack or LinkedIn previewed as a bare URL, and seven pages had no meta
description at all. Twenty-four templates is too many to keep consistent by
hand, so the block is generated from config/site.py.

Only the region between the markers is touched. Everything else in the head,
including each page's own stylesheet and scripts, is left exactly as it was.

    python3 scripts/sync_meta.py            # write
    python3 scripts/sync_meta.py --check    # exit 1 if any page is out of date

Also writes frontend/sitemap.xml and frontend/robots.txt.
"""
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import site as S
from config import tools as TOOLS                                       # noqa: E402

FRONTEND = os.path.join(ROOT, 'frontend')
BEGIN = '  <!-- BEGIN GENERATED META (scripts/sync_meta.py; edit config/site.py) -->'
END = '  <!-- END GENERATED META -->'


def esc(s):
    return html.escape(s, quote=True)


def meta_block(slug, meta):
    """The head section for one page."""
    url = S.canonical(slug)
    title = meta['title']
    desc = meta['description']
    lines = [
        BEGIN,
        '  <title>%s</title>' % esc(title),
        '  <meta name="description" content="%s">' % esc(desc),
        '  <link rel="canonical" href="%s">' % esc(url),
    ]
    if meta['noindex']:
        lines.append('  <meta name="robots" content="noindex, nofollow">')
    lines += [
        '  <meta property="og:type" content="website">',
        '  <meta property="og:site_name" content="%s">' % esc(S.SITE_NAME),
        '  <meta property="og:title" content="%s">' % esc(title),
        '  <meta property="og:description" content="%s">' % esc(desc),
        '  <meta property="og:url" content="%s">' % esc(url),
        '  <meta property="og:image" content="%s/%s">' % (S.SITE_URL, S.OG_IMAGE),
        '  <meta property="og:image:width" content="1200">',
        '  <meta property="og:image:height" content="630">',
        '  <meta property="og:image:alt" content="%s">' % esc(S.SITE_NAME),
        '  <meta name="twitter:card" content="%s">' % esc(S.TWITTER_CARD),
        '  <meta name="twitter:title" content="%s">' % esc(title),
        '  <meta name="twitter:description" content="%s">' % esc(desc),
        '  <meta name="twitter:image" content="%s/%s">' % (S.SITE_URL, S.OG_IMAGE),
    ]
    ld = structured_data(slug, meta, url, title, desc)
    if ld:
        lines.append('  <script type="application/ld+json">%s</script>'
                     % json.dumps(ld, separators=(',', ':')))
    lines.append(END)
    return '\n'.join(lines)


def structured_data(slug, meta, url, title, desc):
    """JSON-LD for the pages where a search engine can use it.

    Only three shapes, each one describing something that is actually true:
    the site itself, a tool that really runs in a browser, and a course that
    really exists. Marking up a page as something it is not is the fastest
    way to lose the markup altogether.
    """
    if meta['noindex']:
        return None

    if slug == 'index':
        return {
            '@context': 'https://schema.org',
            '@type': 'WebSite',
            'name': S.SITE_NAME,
            'url': S.SITE_URL,
            'description': desc,
            'publisher': {'@type': 'Organization', 'name': S.SITE_NAME,
                          'url': S.SITE_URL,
                          'logo': '%s/%s' % (S.SITE_URL, S.OG_IMAGE)},
        }

    tool = next((t for t in TOOLS.enabled_tools() if t['slug'] == slug), None)
    if tool:
        return {
            '@context': 'https://schema.org',
            '@type': 'SoftwareApplication',
            'name': tool['name'],
            'url': url,
            'description': tool['short'],
            'applicationCategory': 'ScienceApplication',
            'operatingSystem': 'Any, runs in a web browser',
            'isAccessibleForFree': tool.get('tier', 'free') == 'free',
            'offers': {'@type': 'Offer', 'price': '0', 'priceCurrency': 'USD'},
            'publisher': {'@type': 'Organization', 'name': S.SITE_NAME, 'url': S.SITE_URL},
        }

    if slug == 'academy':
        courses = []
        try:
            import academy as A
            courses = A.load_all()
        except Exception:
            courses = []
        if courses:
            return {
                '@context': 'https://schema.org',
                '@type': 'ItemList',
                'name': 'SmileBERTa Academy courses',
                'url': url,
                'itemListElement': [
                    {'@type': 'ListItem', 'position': i + 1,
                     'item': {'@type': 'Course', 'name': c['title'],
                              'description': c['summary'], 'url': url,
                              'provider': {'@type': 'Organization',
                                           'name': S.SITE_NAME, 'url': S.SITE_URL}}}
                    for i, c in enumerate(courses)],
            }
    return None


# The tags this block owns. Any pre-existing copy elsewhere in the head is
# removed, so a page cannot end up declaring two titles or two descriptions.
OWNED = re.compile(
    r'^[ \t]*(?:<title>[\s\S]*?</title>'
    r'|<meta\s+name="description"[^>]*>'
    r'|<meta\s+name="robots"[^>]*>'
    r'|<link\s+rel="canonical"[^>]*>'
    r'|<meta\s+property="og:[^"]*"[^>]*>'
    r'|<meta\s+name="twitter:[^"]*"[^>]*>'
    r'|<script\s+type="application/ld\+json">[\s\S]*?</script>)[ \t]*\r?\n',
    re.M)


def apply_to(path, block):
    with open(path, encoding='utf-8') as fh:
        src = fh.read()

    existing = re.search(re.escape(BEGIN) + r'[\s\S]*?' + re.escape(END) + r'\r?\n?', src)
    if existing:
        src = src[:existing.start()] + src[existing.end():]
    src = OWNED.sub('', src)

    # Sit directly after the viewport meta, which every page has.
    anchor = re.search(r'^[ \t]*<meta\s+name="viewport"[^>]*>[ \t]*\r?\n', src, re.M)
    if not anchor:
        raise SystemExit('%s has no viewport meta to anchor to' % path)
    out = src[:anchor.end()] + block + '\n' + src[anchor.end():]
    return out


def sitemap():
    urls = []
    for slug in S.indexable_slugs():
        urls.append('  <url><loc>%s</loc></url>' % esc(S.canonical(slug)))
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + '\n'.join(urls) + '\n</urlset>\n')


def robots():
    return ('User-agent: *\n'
            'Allow: /\n'
            'Disallow: /admin\n'
            '\n'
            'Sitemap: %s/sitemap.xml\n' % S.SITE_URL)


def main():
    check = '--check' in sys.argv
    metas = S.page_meta()
    stale = []

    for slug, meta in sorted(metas.items()):
        path = os.path.join(FRONTEND, slug + '.html')
        if not os.path.isfile(path):
            raise SystemExit('config/site.py describes %s, which has no page' % slug)
        with open(path, encoding='utf-8') as fh:
            before = fh.read()
        after = apply_to(path, meta_block(slug, meta))
        if before == after:
            continue
        stale.append(slug + '.html')
        if not check:
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(after)

    for name, text in (('sitemap.xml', sitemap()), ('robots.txt', robots())):
        path = os.path.join(FRONTEND, name)
        old = open(path, encoding='utf-8').read() if os.path.isfile(path) else None
        if old != text:
            stale.append(name)
            if not check:
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write(text)

    # Every page must be described, or it silently keeps whatever it had.
    pages = {b[:-5] for b in os.listdir(FRONTEND) if b.endswith('.html')}
    missing = sorted(pages - set(metas))
    if missing:
        raise SystemExit('no entry in config/site.py for: %s' % ', '.join(missing))

    if check:
        if stale:
            print('metadata OUT OF DATE for: %s\nrun python3 scripts/sync_meta.py'
                  % ', '.join(stale), file=sys.stderr)
            return 1
        print('metadata in sync (%d pages)' % len(metas))
        return 0
    print('metadata written for %d pages%s' % (len(metas),
          ('; updated ' + ', '.join(stale)) if stale else '; nothing changed'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
