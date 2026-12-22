#!/usr/bin/env python3
"""The tool registry and the copy of it that ships to the browser.

Standard library only, and no network, so this runs anywhere.

    python3 tests/test_registry.py
"""
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import tools as T                                     # noqa: E402

CORE = os.path.join(ROOT, 'frontend', 'assets', 'js', 'core.js')
FRONTEND = os.path.join(ROOT, 'frontend')


def core_src():
    with open(CORE, encoding='utf-8') as fh:
        return fh.read()


class RegistryInvariants(unittest.TestCase):
    def test_validates(self):
        self.assertTrue(T.validate())

    def test_ids_and_slugs_unique(self):
        ids = [t['id'] for t in T.TOOLS]
        slugs = [t['slug'] for t in T.TOOLS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(slugs), len(set(slugs)))

    def test_every_slug_has_a_page(self):
        """A registry entry that routes nowhere is a dead nav link."""
        for t in T.enabled_tools():
            page = os.path.join(FRONTEND, t['slug'] + '.html')
            self.assertTrue(os.path.isfile(page),
                            '%s points at %s, which does not exist' % (t['id'], page))

    def test_every_learn_slug_has_a_page(self):
        for g in T.LEARN:
            page = os.path.join(FRONTEND, g['slug'] + '.html')
            self.assertTrue(os.path.isfile(page), '%s has no page' % g['slug'])

    def test_icons_exist_in_core(self):
        """An unknown icon key renders an empty SVG, silently."""
        src = core_src()
        block = src[:src.index('function icon(')]
        for t in T.TOOLS + T.LEARN:
            self.assertRegex(block, r"\b%s:\s*'" % re.escape(t['icon']),
                             '%s uses icon %r, which core.js does not define'
                             % (t.get('id', t['slug']), t['icon']))

    def test_agent_tools_exist_in_bert(self):
        """The registry must not claim Bert can drive a tool he has no handler for."""
        with open(os.path.join(ROOT, 'bert.py'), encoding='utf-8') as fh:
            bert = fh.read()
        declared = set(re.findall(r"'name':\s*'(\w+)'", bert))
        for name in T.agent_tool_names():
            self.assertIn(name, declared,
                          '%s is not a tool bert.py declares' % name)

    def test_spelled_numbers(self):
        self.assertEqual(T.spelled(9), 'nine')
        self.assertEqual(T.spelled(18), 'eighteen')
        self.assertEqual(T.spelled(21), '21')


class GeneratedBlockInSync(unittest.TestCase):
    def test_generator_is_a_noop(self):
        """Editing the registry without running the generator must fail here."""
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'sync_registry.py'),
                            '--check'], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0,
                         'frontend registry is stale. Run:\n'
                         '  python3 scripts/sync_registry.py\n' + r.stdout + r.stderr)

    def test_count_matches(self):
        m = re.search(r'const TOOL_COUNT = (\d+);', core_src())
        self.assertIsNotNone(m, 'TOOL_COUNT is not in core.js')
        self.assertEqual(int(m.group(1)), T.tool_count())

    def test_count_word_matches(self):
        m = re.search(r'const TOOL_COUNT_WORD = "([a-z0-9]+)";', core_src())
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), T.spelled(T.tool_count()))

    def test_exported_to_pages(self):
        """The generated names are useless if core.js does not expose them."""
        src = core_src()
        export = src[src.index('API, DOCK_API, api, auth, store'):]
        export = export[:export.index('};')]
        for name in ('TOOLS', 'LEARN', 'TOOL_COUNT', 'TOOL_COUNT_WORD',
                     'AGENT_SKILLS', 'TOOL_CATEGORIES'):
            self.assertIn(name, export, '%s is not exported on window.SB' % name)


class NoHardcodedCounts(unittest.TestCase):
    """Phase 1.3: no template or script may type the tool count in."""

    # QED combines eight properties, which is chemistry, not a tool count.
    ALLOWED = {('frontend/learn-classification.html', 'eight')}

    def test_no_spelled_tool_count(self):
        bad = []
        pattern = re.compile(r'\b(eight|nine|ten|eleven|twelve)\s+tools?\b', re.I)
        for sub, exts in (('frontend', ('.html',)),
                          ('frontend/assets/js', ('.js',))):
            d = os.path.join(ROOT, sub)
            for base in sorted(os.listdir(d)):
                if not base.endswith(exts):
                    continue
                path = os.path.join(d, base)
                rel = os.path.relpath(path, ROOT)
                with open(path, encoding='utf-8', errors='replace') as fh:
                    for i, line in enumerate(fh, 1):
                        m = pattern.search(line)
                        if m and (rel, m.group(1).lower()) not in self.ALLOWED:
                            bad.append('%s:%d  %s' % (rel, i, line.strip()[:90]))
        self.assertEqual(bad, [], 'hardcoded tool count:\n' + '\n'.join(bad))


class PageMetadata(unittest.TestCase):
    """Phase 1.5: every route carries a title, description and social tags."""

    def setUp(self):
        from config import site as S
        self.S = S
        self.metas = S.page_meta()

    def test_every_page_is_described(self):
        pages = {b[:-5] for b in os.listdir(FRONTEND) if b.endswith('.html')}
        self.assertEqual(sorted(pages - set(self.metas)), [],
                         'pages with no entry in config/site.py')

    def test_descriptions_are_a_usable_length(self):
        for slug, m in self.metas.items():
            if m['noindex']:
                continue
            n = len(m['description'])
            self.assertLessEqual(n, self.S.MAX_DESCRIPTION,
                                 '%s description is %d chars' % (slug, n))
            self.assertGreaterEqual(n, 50, '%s description is only %d chars' % (slug, n))

    def test_no_em_dash_in_titles_or_descriptions(self):
        for slug, m in self.metas.items():
            self.assertNotIn('—', m['title'], '%s title has an em dash' % slug)
            self.assertNotIn('—', m['description'],
                             '%s description has an em dash' % slug)

    def test_pages_carry_the_generated_block(self):
        for slug in self.metas:
            with open(os.path.join(FRONTEND, slug + '.html'), encoding='utf-8') as fh:
                src = fh.read()
            self.assertEqual(src.count('<title>'), 1, '%s has %d titles'
                             % (slug, src.count('<title>')))
            for needle in ('og:title', 'og:image', 'twitter:card', 'rel="canonical"'):
                self.assertIn(needle, src, '%s is missing %s' % (slug, needle))

    def test_meta_is_in_sync(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'sync_meta.py'),
                            '--check'], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_og_image_exists_and_is_right_size(self):
        path = os.path.join(FRONTEND, self.S.OG_IMAGE)
        self.assertTrue(os.path.isfile(path), 'og image missing: %s' % path)
        with open(path, 'rb') as fh:
            head = fh.read(24)
        self.assertEqual(head[:8], b'\x89PNG\r\n\x1a\n', 'og image is not a PNG')
        width = int.from_bytes(head[16:20], 'big')
        height = int.from_bytes(head[20:24], 'big')
        self.assertEqual((width, height), (1200, 630))

    def test_sitemap_and_robots(self):
        sm = open(os.path.join(FRONTEND, 'sitemap.xml'), encoding='utf-8').read()
        for slug in self.S.indexable_slugs():
            self.assertIn(self.S.canonical(slug), sm, '%s is not in the sitemap' % slug)
        for slug, m in self.metas.items():
            if m['noindex']:
                self.assertNotIn(self.S.canonical(slug) + '<', sm,
                                 '%s is noindex but listed in the sitemap' % slug)
        robots = open(os.path.join(FRONTEND, 'robots.txt'), encoding='utf-8').read()
        self.assertIn('Sitemap: ' + self.S.SITE_URL + '/sitemap.xml', robots)


if __name__ == '__main__':
    unittest.main(verbosity=2)
