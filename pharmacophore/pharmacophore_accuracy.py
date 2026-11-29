"""Per-molecule accuracy: given this ligand, were the right atoms identified?

Every other metric in this project pools atoms from all test molecules into one
array and scores that. It is the standard thing to do and it is also not the
question a user asks. Pooling lets a model look good by getting the easy atoms
of easy molecules right, and a molecule with forty atoms counts twenty times as
much as one with two. Nobody submits forty atoms and asks for an average.

So this scores one molecule at a time and reports the distribution.

Three numbers, because no single one is honest on its own:

**Exact set match.** The predicted interacting-atom set equals the true one,
atom for atom. This is the strictest reading of "got the right pharmacophore"
and it will be low -- one atom wrong on a thirty-atom ligand fails it.

**Jaccard overlap.** Intersection over union of the two atom sets. Partial
credit, which is what a medicinal chemist actually gets from a highlight: four
of five right is useful even though it is not exact.

**Top-k hit rate.** Where k is the molecule's own true count, take the k
highest-scoring atoms and ask how many are right. This removes the threshold
from the question entirely, which matters because the thresholded F1 of these
models is far worse than their ranking -- they order atoms better than they
decide about them. It is also exactly what the UI does: highlight the top
atoms, do not promise a binary call.

Top-k does not floor at zero. A model with no signal at all ranks atoms
arbitrarily and still hits roughly the base rate, about 0.3 here, so a top-k
rate near 0.3 means nothing was learned -- it is the chance level, not a third
of the way to working. A model whose scores are all identical scores the base
rate exactly, by tie-breaking alone.

The "predict nothing" column is printed next to all of them deliberately.
Roughly 30% of ligand atoms interact, so a model that outputs zero everywhere
scores about 70% per-atom accuracy and finds nothing at all. Anyone reading an
accuracy figure for this task needs that number beside it or the figure means
nothing.
"""
import argparse
import json
import os

import numpy as np


def _sets(truth, scores, threshold):
    """True and predicted interacting-atom sets for one molecule."""
    true_any = truth.max(axis=1) > 0
    pred_any = scores.max(axis=1) >= threshold
    return set(np.flatnonzero(true_any).tolist()), set(np.flatnonzero(pred_any).tolist())


def score_molecule(truth, scores, threshold=0.5):
    """Per-molecule scores. `truth` and `scores` are (atoms, types) arrays."""
    true_set, pred_set = _sets(truth, scores, threshold)
    n_atoms = int(truth.shape[0])
    k = len(true_set)

    union = true_set | pred_set
    jaccard = len(true_set & pred_set) / len(union) if union else 1.0

    # Top-k by the atom's strongest interaction score. Ties broken by index,
    # which is arbitrary but not favourable -- it does not peek at the labels.
    strength = scores.max(axis=1)
    ranked = np.argsort(-strength, kind='stable')[:k]
    hits = len(true_set & set(int(i) for i in ranked))

    # Per-atom accuracy, and what predicting nothing would have scored on this
    # same molecule. The pair is the point; the first alone is not informative.
    true_any = truth.max(axis=1) > 0
    pred_any = strength >= threshold
    accuracy = float((true_any == pred_any).mean())
    nothing = float((~true_any).mean())

    return {
        'atoms': n_atoms,
        'true_interacting': k,
        'predicted_interacting': len(pred_set),
        'exact_match': true_set == pred_set,
        'jaccard': jaccard,
        'topk_hits': hits,
        'topk_rate': hits / k if k else None,
        'accuracy': accuracy,
        'predict_nothing_accuracy': nothing,
    }


def summarise(per_molecule):
    """Aggregate over molecules, each molecule weighted once."""
    if not per_molecule:
        return {}
    rows = per_molecule
    # Molecules with no interacting atoms at all cannot be scored by top-k and
    # make exact-match trivially winnable by silence, so they are counted and
    # reported but excluded from those two.
    scorable = [r for r in rows if r['true_interacting'] > 0]
    topk = [r['topk_rate'] for r in scorable if r['topk_rate'] is not None]

    def mean(values):
        return round(float(np.mean(values)), 4) if len(values) else None

    jac = [r['jaccard'] for r in scorable]
    return {
        'molecules': len(rows),
        'molecules_with_interactions': len(scorable),
        'exact_match_rate': mean([1.0 if r['exact_match'] else 0.0 for r in scorable]),
        'mean_jaccard': mean(jac),
        'median_jaccard': round(float(np.median(jac)), 4) if jac else None,
        'mean_topk_rate': mean(topk),
        'at_least_half_right': mean([1.0 if (r['topk_rate'] or 0) >= 0.5 else 0.0
                                     for r in scorable]),
        'mean_per_atom_accuracy': mean([r['accuracy'] for r in rows]),
        'predict_nothing_accuracy': mean([r['predict_nothing_accuracy'] for r in rows]),
    }


def evaluate(release, checkpoint=None, regime='unseen_protein', threshold=0.5,
             limit=None, log=print):
    """Score the production checkpoint molecule by molecule on a held-out split."""
    import torch
    from pharmacophore import dataset as D
    from pharmacophore import model as Model
    from pharmacophore import splits as S

    checkpoint = checkpoint or os.path.join(release, 'models', 'geometric.pt')
    if not os.path.exists(checkpoint):
        log('no checkpoint at %s' % checkpoint)
        return None
    net, blob = Model.load_checkpoint(checkpoint)
    net.eval()

    split_map = S.load_split(release, regime)
    examples = D.load_examples(release, split_map, 'test')
    if limit:
        examples = examples[:limit]
    log('%d test molecules in %s' % (len(examples), regime))

    # Taken from the checkpoint rather than from the dataset constants, so a
    # mismatch raises here instead of silently scoring a padded tensor.
    atom_dim, neighbour_dim = blob['atom_dim'], blob['neighbour_dim']
    k_neighbours = D.N_NEIGHBOURS

    rows = []
    with torch.no_grad():
        for example in examples:
            atoms, neighbours, nmask, mask, labels = Model.collate_geometric(
                [example], atom_dim, neighbour_dim, k_neighbours)
            logits = net(atoms, neighbours, nmask, mask)
            scores = torch.sigmoid(logits)[0].numpy()
            truth = labels[0].numpy()
            keep = mask[0].numpy().astype(bool)
            rows.append(score_molecule(truth[keep], scores[keep], threshold))

    out = summarise(rows)
    out['regime'] = regime
    out['threshold'] = threshold
    for key, value in out.items():
        log('  %-28s %s' % (key, value))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=None)
    # One regime at a time, because unseen_protein is the only one that answers
    # "is this accurate for a drug I type in against a protein it has not seen"
    # and it should not wait behind the two that exist for the paper's table.
    ap.add_argument('--regime', action='append', dest='regimes', default=None,
                    choices=['unseen_ligand', 'unseen_protein', 'both_unseen'])
    args = ap.parse_args()
    results = {}
    existing = os.path.join(args.release, 'results', 'pharmacophore_accuracy.json')
    if args.regimes and os.path.exists(existing):
        # Keep regimes measured earlier instead of overwriting the file with a
        # single-regime result.
        with open(existing) as handle:
            results = json.load(handle) or {}
    for regime in (args.regimes or
                   ['unseen_ligand', 'unseen_protein', 'both_unseen']):
        print('===', regime)
        got = evaluate(args.release, args.checkpoint, regime,
                       args.threshold, args.limit)
        if got:
            results[regime] = got
    if results:
        path = os.path.join(args.release, 'results', 'pharmacophore_accuracy.json')
        with open(path, 'w') as handle:
            json.dump(results, handle, indent=2)
        print('wrote', path)
