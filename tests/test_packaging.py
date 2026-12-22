"""Does the deployed image actually contain the files the code opens?

This exists because of a bug that every other test was blind to.
`.dockerignore` excluded `drug_classification_data_df.csv`, the reference set
behind /search/similar, /search/substructure and /matched-pairs. The
Dockerfile's `COPY . .` honoured the exclusion, so all three tools failed in
production with

    No such file or directory: '/app/drug_classification_data_df.csv'

while passing locally, because locally the file is sitting right there. No
amount of unit testing on a developer machine can see this: the only
difference is which files got copied into a container.

The check is deliberately crude. It reads every data filename that appears as
a literal in the Python sources, works out which ones exist in the repository,
and asserts that none of them is excluded from the image. A new tool that
reads a new CSV is covered automatically.
"""

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Extensions worth checking. Code and templates are copied wholesale; these are
# the data files someone might reasonably have excluded to keep an image small.
DATA_SUFFIXES = ('.csv', '.smi', '.json', '.pkl', '.tsv', '.txt')

# Filenames that appear as literals but are written, not read: generated inside
# a notebook the user downloads, or uploaded by the user at runtime.
NOT_SHIPPED = {
    'your_data.csv',            # the user's own upload, named in a notebook
    'descriptors_out.csv',      # written by the generated notebook
    'predictions.csv',          # written by the generated notebook
    'requirements.txt',         # deliberately absent, see CLAUDE.md
    'requirements-local.txt',   # ditto
}


def _python_sources():
    for name in sorted(os.listdir(ROOT)):
        if name.endswith('.py'):
            yield os.path.join(ROOT, name)


def _literal_filenames():
    """Data filenames that appear as string literals in the Python sources."""
    pattern = re.compile(r'[\'"]([A-Za-z0-9_.\-/]+(?:%s))[\'"]'
                         % '|'.join(re.escape(s) for s in DATA_SUFFIXES))
    found = {}
    for path in _python_sources():
        with open(path, encoding='utf-8', errors='replace') as fh:
            for lineno, line in enumerate(fh, 1):
                if line.lstrip().startswith('#'):
                    continue
                for match in pattern.findall(line):
                    base = os.path.basename(match)
                    if base in NOT_SHIPPED:
                        continue
                    found.setdefault(base, (os.path.basename(path), lineno))
    return found


def _dockerignore_lines():
    path = os.path.join(ROOT, '.dockerignore')
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#'):
                out.append(line)
    return out


class ImageContents(unittest.TestCase):
    def setUp(self):
        self.literals = _literal_filenames()
        self.ignored = _dockerignore_lines()

    def test_a_data_file_the_code_reads_is_never_excluded(self):
        """The regression itself."""
        for name, (source, lineno) in sorted(self.literals.items()):
            if not os.path.exists(os.path.join(ROOT, name)):
                continue        # not a repository file; fetched or generated
            self.assertNotIn(
                name, self.ignored,
                '%s:%d opens %s, but .dockerignore excludes it, so the '
                'deployed image will not have it and the route will fail with '
                'a file-not-found that no local test can reproduce'
                % (source, lineno, name))

    def test_the_search_library_ships(self):
        """Named explicitly, because three tools depend on this one file."""
        name = 'drug_classification_data_df.csv'
        self.assertTrue(os.path.exists(os.path.join(ROOT, name)),
                        '%s is missing from the repository' % name)
        self.assertNotIn(name, self.ignored,
                         '%s is the reference set behind /search/similar, '
                         '/search/substructure and /matched-pairs' % name)

    def test_the_fragment_vocabulary_ships(self):
        name = 'unique_smile5.csv'
        if not os.path.exists(os.path.join(ROOT, name)):
            self.skipTest('%s is not in this checkout' % name)
        self.assertNotIn(name, self.ignored)

    def test_the_corpus_bulk_stays_out(self):
        """The exclusions that are deliberate must not be undone by accident.

        The corpus is 524 MB of build artefacts and only one file in it is read
        at runtime, so these subdirectories are excluded on purpose.
        """
        for wanted in ('corpus/v1/geometry', 'corpus/v1/records'):
            self.assertIn(wanted, self.ignored,
                          '%s is 100s of MB the API never reads' % wanted)

    def test_the_frontend_stays_out_of_the_api_image(self):
        """The static site is a separate Render service."""
        self.assertIn('frontend', self.ignored)

    def test_secrets_and_local_state_stay_out(self):
        for wanted in ('.git', '.venv', 'smileberta.db'):
            self.assertIn(wanted, self.ignored, '%s must not be in the image' % wanted)

    def test_dockerfile_copies_the_tree(self):
        """If COPY ever becomes selective, this file's reasoning changes."""
        with open(os.path.join(ROOT, 'Dockerfile'), encoding='utf-8') as fh:
            body = fh.read()
        self.assertIn('COPY . .', body,
                      'the Dockerfile no longer copies the whole tree, so '
                      '.dockerignore is no longer what decides what ships')


if __name__ == '__main__':
    unittest.main(verbosity=2)
