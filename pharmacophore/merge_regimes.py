"""Merge the separately-run geometric regimes into one results file.

The regimes are run in two batches so the one the question depends on
(`unseen_protein`) finishes first and the checkpoint can be trained from it
without waiting for the two that exist only for the paper's table. That leaves
two files, and every downstream reader expects one.

Merging is a plain key union with two rules. A regime present in both files
takes the newer one, because the only way that happens is a re-run. And the
`_incomplete` marker is recomputed from what the merged file actually contains,
never copied: a merge of two partial files must not inherit a completeness
claim from either.
"""
import argparse
import json
import os

from pharmacophore.splits import REGIMES

MAIN = 'model_geometric.json'
REST = 'model_geometric_rest.json'


def merge(release, main=MAIN, rest=REST, expected=REGIMES, log=print):
    directory = os.path.join(release, 'results')
    merged, failures = {}, {}
    for name in (main, rest):
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            log('%s absent, skipping' % name)
            continue
        with open(path) as handle:
            loaded = json.load(handle) or {}
        for key, value in loaded.items():
            if key.startswith('_'):
                continue
            if key in merged:
                log('%s appears twice; taking the copy from %s' % (key, name))
            merged[key] = value
        for key, reason in (loaded.get('_failures') or {}).items():
            failures[key] = reason
        log('%s contributed %d regimes' % (name, len([k for k in loaded
                                                     if not k.startswith('_')])))

    # Recomputed, not inherited: a regime that is now present is no longer
    # missing, whichever file once said it was.
    missing = [r for r in expected if r not in merged]
    for key in list(failures):
        if key in merged:
            failures.pop(key)

    # Absent rather than null when there is nothing to report. A `null` value
    # still has to be skipped by every reader that walks the file's keys, and
    # one of them did not -- figures.py called .get() on it and crashed. An
    # omitted key is the same information with no trap in it.
    out = dict(merged)
    if missing:
        out['_incomplete'] = missing
    if failures:
        out['_failures'] = failures
    path = os.path.join(directory, main)
    with open(path, 'w') as handle:
        json.dump(out, handle, indent=2)
    log('wrote %s with %d of %d regimes%s'
        % (path, len(merged), len(expected),
           '' if not missing else ' (missing %s)' % ', '.join(missing)))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    args = ap.parse_args()
    merge(args.release)
