"""Does the frontend reference things that actually exist?

This exists because of a bug nothing else could see. `core.js` rendered the
Academy entry in the nav with `icon('star')`, but no `star` key was ever
defined in the icon path table. `icon()` ends in

    ${P[name] || ''}

so a missing key produces a well-formed but empty `<svg>`: no error, no blank
in the console, just the one menu item in the whole site with a gap where
every sibling had a glyph. It shipped that way for as long as the entry
existed.

The same silent-empty failure is possible for any icon the tool registry
names, because `config/tools.py` carries an `icon` field as a free string and
nothing checked it against the table the frontend actually draws from.

Both are checked here by parsing `core.js` rather than by running it, so the
test needs no browser and no build step, which matches how this frontend is
built.
"""

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CORE_JS = os.path.join(ROOT, 'frontend', 'assets', 'js', 'core.js')


def _icon_table():
    """The keys defined in core.js's `const P = { ... }` path table."""
    src = open(CORE_JS, encoding='utf-8').read()
    start = src.index('const P = {')
    # The table ends at the first line that closes it at the original indent.
    end = src.index('\n  };', start)
    body = src[start:end]
    return set(re.findall(r'^\s{4}([A-Za-z0-9_]+):\s', body, re.M))


def _icon_call_sites():
    """Every literal `icon('name')` in core.js, with its line number."""
    out = []
    with open(CORE_JS, encoding='utf-8') as fh:
        for lineno, line in enumerate(fh, 1):
            for name in re.findall(r"\bicon\('([A-Za-z0-9_]+)'\)", line):
                out.append((name, lineno))
    return out


class Icons(unittest.TestCase):
    def setUp(self):
        self.defined = _icon_table()

    def test_the_table_parsed_at_all(self):
        """A guard on this test, not on the code.

        If the shape of core.js changes so that the table no longer parses,
        every other assertion here would pass vacuously against an empty set.
        """
        self.assertGreater(len(self.defined), 20,
                           'parsed only %d icon keys, so the parser is wrong '
                           'and the rest of this file proves nothing'
                           % len(self.defined))
        for expected in ('search', 'cap', 'star'):
            self.assertIn(expected, self.defined)

    def test_every_icon_call_site_resolves(self):
        """The regression itself: `icon('star')` with no `star` key."""
        for name, lineno in _icon_call_sites():
            self.assertIn(
                name, self.defined,
                "core.js:%d calls icon('%s'), but no such key exists in the "
                "path table, so it renders an empty <svg> and the control "
                "appears with no glyph at all" % (lineno, name))

    def test_every_registry_icon_resolves(self):
        """A tool whose icon key is a typo draws nothing in the nav or grid."""
        from config.tools import TOOLS
        for tool in TOOLS:
            if not tool.get('enabled', True):
                continue
            self.assertIn(
                tool['icon'], self.defined,
                "tool %r declares icon %r, which core.js does not define, so "
                "its nav row and homepage card would both render an empty "
                "icon box" % (tool['id'], tool['icon']))

    def test_every_learn_page_icon_resolves(self):
        from config.tools import LEARN
        self.assertTrue(LEARN, 'no learn entries to check')
        for page in LEARN:
            key = page.get('icon')
            if key:
                self.assertIn(key, self.defined,
                              'learn entry %r declares icon %r, which core.js '
                              'does not define, so its menu row would render '
                              'an empty icon box' % (page.get('slug'), key))


class ToolMenu(unittest.TestCase):
    """The Tools menu has to stay reachable as the registry grows."""

    def setUp(self):
        self.src = open(CORE_JS, encoding='utf-8').read()

    def test_the_menu_scrolls(self):
        """Without a height cap the list runs off the bottom of the screen.

        This is what made the last tools in the menu unreachable: the menu grew
        with the registry and simply extended past the viewport.
        """
        css = open(os.path.join(ROOT, 'frontend', 'assets', 'css', 'styles.css'),
                   encoding='utf-8').read()
        self.assertIn('.nav-menu-tools', css,
                      'the Tools menu has no height cap, so it will overflow '
                      'the viewport again as tools are added')
        self.assertIn('.menu-scroll', css)
        self.assertRegex(css, r'\.menu-scroll\s*\{[^}]*overflow-y:\s*auto')

    def test_the_menu_has_a_filter(self):
        self.assertIn('data-tool-filter', self.src)
        self.assertIn('data-tool-list', self.src)
        self.assertIn('function wireToolFilter', self.src)

    def test_the_filter_is_actually_wired(self):
        """Defining the function is not the same as calling it."""
        self.assertIn('wireToolFilter();', self.src,
                      'wireToolFilter is defined but never called, so the '
                      'search box would render and do nothing')


class NavReachability(unittest.TestCase):
    """Every built surface must be reachable from the shared chrome.

    `metrics.html` shipped with the Phase 10 dashboard behind it and no link
    anywhere on the site: the page existed, the API worked, and there was no
    way to get to either without typing the URL. "Built" and "reachable" are
    different claims and only the second one is worth anything to a visitor.
    """

    def setUp(self):
        self.src = open(CORE_JS, encoding='utf-8').read()

    def test_key_pages_are_linked_from_the_chrome(self):
        for href in ('academy', 'library', 'workspace', 'tools', 'pricing',
                     'metrics', 'bert'):
            self.assertIn('href="%s"' % href, self.src,
                          '%s is not linked from the nav or footer, so it is '
                          'unreachable without typing the URL' % href)

    def test_academy_is_the_lead_item_of_its_menu(self):
        """The Academy used to be the last row of the Learn dropdown."""
        self.assertIn('mi-lead', self.src)
        lead = self.src.index('mi-lead')
        window = self.src[lead:lead + 400]
        self.assertIn('academy', window,
                      'the lead menu item is no longer the Academy')


if __name__ == '__main__':
    unittest.main(verbosity=2)
