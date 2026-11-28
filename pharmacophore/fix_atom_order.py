"""Recover the atom-order mapping the corpus needs to align features with labels.

The corpus indexes `per_atom` labels and `ligand_xyz` against the ligand
molecule as parsed from the structure, whose atom order comes from the PDB
chemical component. `dataset.record_to_example` instead builds the molecule
with `Chem.MolFromSmiles(record['smiles'])`, which uses canonical SMILES order.
For benzamidine those are

    structure order:  C C C C C C C N N
    canonical order:  N C N C C C C C C

so every atom descriptor was paired with another atom's label. Labels and
geometry were consistent with each other, which is why the rule baseline and
the geometric model worked at all, but the ligand-only arms were handicapped
and the measured pocket contribution is correspondingly inflated.

The mapping lives only in the parsed molecule, which the corpus does not store,
so it has to be re-derived from the structures. `MolToSmiles` records it as
`_smilesAtomOutputOrder`: entry *i* is the index, in structure order, of the
atom that appears *i*-th in the canonical SMILES. Writing that down lets
`dataset` permute labels and geometry into SMILES order at load time without
rebuilding the corpus.

Written to its own sidecar for the same reason as the geometry backfill: the
record shards must not be rewritten by a second process.
"""
import argparse
import json
import os
import time
from collections import defaultdict

from rdkit import Chem

from pharmacophore import complexes as C

SIDECAR_DIR = 'atom_order'


def key_of(record):
    return '%s|%s|%s|%s' % (record.get('pdb_id'), record.get('comp_id'),
                            record.get('chain'), record.get('resi'))


def canonical_order(ligand_mol):
    """Index, in structure order, of each atom of the canonical SMILES."""
    smiles = Chem.MolToSmiles(ligand_mol)
    # RDKit writes this as "[0,1,2,]" — a trailing comma, so not valid JSON.
    raw = ligand_mol.GetProp('_smilesAtomOutputOrder')
    order = [int(x) for x in raw.strip().strip('[]').split(',') if x.strip()]
    return smiles, order


def iter_records(release):
    records_dir = os.path.join(release, 'records')
    if not os.path.isdir(records_dir):
        return
    for name in sorted(os.listdir(records_dir)):
        if not name.endswith('.jsonl'):
            continue
        with open(os.path.join(records_dir, name)) as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def already_done(release):
    done = set()
    directory = os.path.join(release, SIDECAR_DIR)
    if not os.path.isdir(directory):
        return done
    for name in sorted(os.listdir(directory)):
        if name.endswith('.jsonl'):
            with open(os.path.join(directory, name)) as handle:
                for line in handle:
                    try:
                        done.add(json.loads(line)['key'])
                    except (json.JSONDecodeError, KeyError):
                        continue
    return done


def needed(release):
    done = already_done(release)
    wanted = defaultdict(list)
    for record in iter_records(release):
        if record.get('rejected'):
            continue
        key = key_of(record)
        if key not in done:
            wanted[record['pdb_id']].append(key)
    return wanted, len(done)


def load_sidecar(release):
    out = {}
    directory = os.path.join(release, SIDECAR_DIR)
    if not os.path.isdir(directory):
        return out
    for name in sorted(os.listdir(directory)):
        if not name.endswith('.jsonl'):
            continue
        with open(os.path.join(directory, name)) as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get('key'):
                    out[entry['key']] = entry
    return out


def run(release, limit=None, shard=0, of=1, log=print):
    wanted, done_count = needed(release)
    ids = sorted(wanted)
    if of > 1:
        ids = ids[shard::of]
    if limit:
        ids = ids[:limit]
    log('%d entries to re-derive, %d complexes already mapped'
        % (len(ids), done_count))
    if not ids:
        return 0

    directory = os.path.join(release, SIDECAR_DIR)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, '%04d.jsonl' % shard)

    written = failed = mismatched = 0
    started = time.time()
    with open(path, 'a') as handle:
        for index, pdb_id in enumerate(ids, 1):
            try:
                found = C.select(pdb_id)
            except Exception:
                failed += 1
                continue
            for rec in found:
                if rec.get('rejected'):
                    continue
                key = key_of(rec)
                if key not in wanted[pdb_id]:
                    continue
                try:
                    smiles, order = canonical_order(rec['ligand_mol'])
                except Exception:
                    failed += 1
                    continue
                # The SMILES must match the one already in the corpus, or the
                # mapping belongs to a different molecule and applying it would
                # silently scramble a second time.
                if smiles != rec['smiles'] or len(order) != rec['heavy_atoms']:
                    mismatched += 1
                    continue
                handle.write(json.dumps({'key': key, 'atom_order': order,
                                         'smiles': smiles}) + '\n')
                written += 1
            handle.flush()
            if index % 200 == 0:
                rate = index / max(time.time() - started, 1) * 60
                left = (len(ids) - index) / max(rate, 1e-6)
                log('  %d/%d entries  %.0f/min  %d written  %d failed  '
                    '%d mismatched  ~%.0f min left'
                    % (index, len(ids), rate, written, failed, mismatched, left))
    log('done: %d mapped, %d failed, %d mismatched' % (written, failed, mismatched))
    return written


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--of', type=int, default=1)
    args = ap.parse_args()
    run(args.release, args.limit, args.shard, args.of)
