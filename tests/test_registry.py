#!/usr/bin/env python3
"""The tool registry and the copy of it that ships to the browser.

Standard library only, and no network, so this runs anywhere.

    python3 tests/test_registry.py
"""
import json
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


class VoiceRules(unittest.TestCase):
    """Phase 1.4: the writing rules from TEFC_LAUNCH_TASK.md, enforced.

    `navigate` is reported by the auditor but not failed here: builder.js uses
    it for the tool that rotates the 3D view, which is the literal sense the
    brief allows.
    """

    def test_no_voice_violations(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'audit_site.py'),
                            '--strict'], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-4000:])

    def test_no_dead_controls(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'audit_site.py'),
                            '--json'], capture_output=True, text=True, cwd=ROOT)
        data = json.loads(r.stdout)
        self.assertEqual(data['controls'], [])

    def test_em_dash_only_survives_where_it_is_not_prose(self):
        """The bond-order glyph and the no-value placeholder must stay en dashes."""
        studio = open(os.path.join(FRONTEND, 'assets', 'js', 'studio.js'),
                      encoding='utf-8').read()
        self.assertIn('\u2013=\u2261', studio,
                      'the single/double/triple bond glyph set was altered')



class AboutAndBackers(unittest.TestCase):
    """Phase 2: the About page, the backers strip and the press kit."""

    def setUp(self):
        from config import site as S
        self.S = S

    def test_pages_exist(self):
        for page in ('about.html', 'about-press.html'):
            self.assertTrue(os.path.isfile(os.path.join(FRONTEND, page)), page)

    def test_backers_wording_is_exact(self):
        """The brief fixes this sentence. It must not drift into a funding claim."""
        self.assertEqual(
            self.S.BACKERS_LINE,
            'Backed by Techstars Emory Founder Catalyst and the '
            'Emory Hatchery Center for Innovation.')
        for word in ('invest', 'funded', 'funding', 'endorse', 'sponsor'):
            self.assertNotIn(word, self.S.BACKERS_LINE.lower(),
                             'the backers line must not claim %s' % word)

    def test_no_third_party_logo_files(self):
        """Text pills only: no Techstars or Emory image may be committed."""
        for root, _dirs, files in os.walk(os.path.join(FRONTEND, 'assets', 'img')):
            for f in files:
                low = f.lower()
                self.assertNotIn('techstars', low, 'third-party logo committed: %s' % f)
                self.assertNotIn('emory', low, 'third-party logo committed: %s' % f)

    def test_backers_rendered_from_the_registry(self):
        """The strip is generated, so its wording cannot be retyped in a page.

        about-press.html is exempt from the name check and only from that: a
        press kit exists to be copied verbatim, so its bio and its "what not
        to say" disclaimer have to name the programme in plain text. It is
        still forbidden, like every page, from restating the backers line
        itself, which must come from config/site.py.
        """
        core = core_src()
        self.assertIn('const BACKERS_LINE =', core)
        self.assertIn('function backersStrip(', core)
        for page in ('about.html', 'index.html'):
            src = open(os.path.join(FRONTEND, page), encoding='utf-8').read()
            self.assertNotIn('Techstars', src,
                             '%s hardcodes the backer name; render it instead' % page)
        for page in sorted(f for f in os.listdir(FRONTEND) if f.endswith('.html')):
            src = open(os.path.join(FRONTEND, page), encoding='utf-8').read()
            self.assertNotIn(self.S.BACKERS_LINE, src,
                             '%s restates the backers line; render it instead' % page)

    def test_press_kit_does_not_overclaim(self):
        """The one page that names the programme must still disclaim it."""
        src = open(os.path.join(FRONTEND, 'about-press.html'), encoding='utf-8').read()
        self.assertIn('not funded or endorsed', src)
        for claim in ('investor in', 'invested in', 'backed financially'):
            self.assertNotIn(claim, src.lower())

    def test_headshot_variants(self):
        img = os.path.join(FRONTEND, 'assets', 'img')
        for name in ('headshot.webp', 'headshot.jpg', 'headshot-full.png'):
            path = os.path.join(img, name)
            self.assertTrue(os.path.isfile(path), 'missing %s' % name)
        # The page offers WebP first, so it must actually be smaller.
        self.assertLess(os.path.getsize(os.path.join(img, 'headshot.webp')),
                        os.path.getsize(os.path.join(img, 'headshot.jpg')))

    def test_headshot_is_lazy_with_a_fallback(self):
        src = open(os.path.join(FRONTEND, 'about.html'), encoding='utf-8').read()
        self.assertIn('type="image/webp"', src)
        self.assertIn('loading="lazy"', src)
        self.assertIn('headshot.jpg', src)

    def test_about_is_linked_from_nav_and_footer(self):
        core = core_src()
        self.assertIn('href="about"', core)
        self.assertNotIn('href="./#about"', core,
                         'the About link still points at a homepage anchor')

    def test_linkedin_is_omitted_until_set(self):
        """A guessed profile URL is worse than no link."""
        if self.S.LINKEDIN_URL is None:
            js = open(os.path.join(FRONTEND, 'assets', 'js', 'about.js'),
                      encoding='utf-8').read()
            self.assertIn('if (LINKS.linkedin)', js)


class Migrations(unittest.TestCase):
    """Phase 2 adds a table, so the schema change ships as a migration."""

    def test_migration_files_are_numbered_and_unique(self):
        import db
        names = sorted(f for f in os.listdir(db.MIGRATIONS_DIR) if f.endswith('.sql'))
        self.assertTrue(names, 'no migrations found')
        prefixes = [n.split('_', 1)[0] for n in names]
        self.assertEqual(len(prefixes), len(set(prefixes)), 'duplicate migration number')
        for pre in prefixes:
            self.assertTrue(pre.isdigit(), 'migration %s is not numbered' % pre)

    def test_migration_applies_to_a_fresh_database(self):
        import importlib
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            # Isolated file: without this the test writes into the developer's
            # own smileberta.db, which is how four test rows once ended up in it.
            os.environ['SB_SQLITE_PATH'] = os.path.join(d, 'migr.db')
            os.environ.pop('DATABASE_URL', None)
            import db
            importlib.reload(db)
            db.init_db()
            with db.connect() as conn:
                applied = {r['name'] for r in conn.all('SELECT name FROM schema_migrations')}
                self.assertIn('0001_lab_inquiries.sql', applied)
                conn.execute('INSERT INTO lab_inquiries (name, email) VALUES (?, ?)',
                             ('A Person', 'a@example.edu'))
                conn.commit()
                row = conn.one('SELECT name, handled FROM lab_inquiries')
                self.assertEqual(row['name'], 'A Person')
                self.assertEqual(row['handled'], 0)
                # Applying twice must be a no-op, not an error.
                self.assertEqual(db.pending_migrations(applied), [])
            os.environ.pop('SB_SQLITE_PATH', None)
            importlib.reload(db)



if __name__ == '__main__':
    unittest.main(verbosity=2)
