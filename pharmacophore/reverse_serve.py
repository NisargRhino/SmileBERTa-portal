"""Serve the reverse direction: a protein pocket in, ranked fragments out.

The forward model answers "which atoms of this drug bind". This answers the
question a medicinal chemist asks before there is a drug: given this site, what
chemistry tends to be found in it. Both come from the same corpus of measured
crystal contacts.

What this is, precisely, because the gap between this and "it designs a drug"
is where the overclaiming would happen:

- The input is a **pose-free pocket descriptor** -- residue composition and
  size. No ligand, no pose, so it works on an apo structure, which the forward
  model cannot do.
- The output ranks a fixed **BRICS fragment vocabulary** built from the
  training ligands. It retrieves from ~410 known fragments. It does not
  generate, and a fragment absent from the vocabulary can never be returned.
- The honest baseline is the **frequency prior**: rank fragments by how often
  they occur anywhere. Benzene is in a lot of pockets. On unseen proteins the
  learned model beats that prior by about 0.04 recall@10, and on pockets whose
  protein *and* chemistry are both new it does not beat it at all. Those
  numbers travel with the model and the page states them.

Trends are reported as a sensitivity, not as a mechanism: each fragment's score
is recomputed with one residue type's abundance raised, and the change is the
reported trend. That is a statement about the model's response, which is what
we can actually measure -- not a claim about physical causation.
"""
import argparse
import json
import os

import numpy as np

CHECKPOINT = os.environ.get(
    'SB_REVERSE_MODEL', os.path.join('corpus', 'v1', 'models', 'reverse.pt'))
HF_REPO = os.environ.get('SB_REVERSE_HF', '')
HF_FILE = os.environ.get('SB_REVERSE_HF_FILE', 'reverse.pt')

_cache = {}


def _resolve(path=None):
    if path:
        return path
    if os.path.exists(CHECKPOINT):
        return CHECKPOINT
    if HF_REPO:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_REPO, HF_FILE)
    return CHECKPOINT


def available(path=None):
    try:
        return os.path.exists(_resolve(path))
    except Exception:
        return False


def train_and_save(release, regime='unseen_protein', out=None, epochs=60,
                   log=print):
    """Fit on train+validation of one regime and persist with its own metrics.

    Test is left untouched: the recall figures stored alongside come from the
    evaluation run in `reverse.py`, measured on data this model never saw.
    """
    import torch
    from pharmacophore import reverse as R
    from pharmacophore import build
    from pharmacophore.splits import load_split

    split_map = load_split(release, regime)
    train_records = []
    for record in build.iter_records(release):
        if record.get('rejected'):
            continue
        where = split_map.get((record['pdb_id'], record['comp_id']))
        # train + validation: model selection already happened during
        # evaluation, so the extra 10% is free.
        if where in ('train', 'validation'):
            train_records.append(record)
    log('%d training complexes for %s' % (len(train_records), regime))
    if not train_records:
        log('no training data')
        return None

    # Both helpers return more than one value, and _matrix already builds the
    # feature matrix from pocket_profile itself -- computing x separately here
    # was redundant as well as wrong. Using the evaluation module's own helpers
    # unchanged is the point: the served model must be fitted on exactly the
    # features that were measured.
    vocabulary, per_record, _counts = R.build_vocabulary(train_records, log=log)
    x, y = R._matrix(train_records, per_record, vocabulary)
    log('%d pocket features, %d fragments in vocabulary'
        % (x.shape[1], len(vocabulary)))

    torch.manual_seed(R.SEED)
    net = R.build_net(x.shape[1], len(vocabulary))
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(xt.shape[0])
        total = 0.0
        for start in range(0, xt.shape[0], 256):
            idx = order[start:start + 256]
            loss = loss_fn(net(xt[idx]), yt[idx])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
        if (epoch + 1) % 20 == 0:
            log('  epoch %2d  loss %.4f' % (epoch + 1, total / max(1, xt.shape[0] // 256)))
    net.eval()

    # The measured recalls, carried with the weights so the page cannot quote a
    # figure this model does not support.
    metrics = {}
    results_path = os.path.join(release, 'results', 'reverse.json')
    if os.path.exists(results_path):
        with open(results_path) as handle:
            block = (json.load(handle) or {}).get(regime) or {}
        metrics = {
            'recall_at_10': (block.get('learned') or {}).get('recall@10'),
            'recall_at_50': (block.get('learned') or {}).get('recall@50'),
            'prior_recall_at_10': (block.get('frequency_prior') or {}).get('recall@10'),
            'beats_prior_by': (block.get('_verdict') or {}).get('delta'),
            'uses_the_pocket': (block.get('_verdict') or {}).get('uses_the_pocket'),
        }

    out = out or os.path.join(release, 'models', 'reverse.pt')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({'kind': 'reverse_brics',
                'state_dict': net.state_dict(),
                'vocabulary': list(vocabulary),
                'n_features': int(x.shape[1]),
                'residues': list(R.AMINO_ACIDS),
                'regime': regime,
                'train_complexes': len(train_records),
                'metrics': metrics}, out)
    log('wrote %s' % out)
    return out


def _model(path=None):
    import torch
    from pharmacophore import reverse as R
    resolved = _resolve(path)
    if resolved not in _cache:
        blob = torch.load(resolved, map_location='cpu', weights_only=False)
        if list(blob.get('residues') or []) != list(R.AMINO_ACIDS):
            raise ValueError('checkpoint was built on a different residue '
                             'vocabulary than this code defines; its pocket '
                             'features would be mislabelled')
        net = R.build_net(blob['n_features'], len(blob['vocabulary']))
        net.load_state_dict(blob['state_dict'])
        net.eval()
        _cache[resolved] = (net, blob)
    return _cache[resolved]


def _scores(net, profile):
    import torch
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(profile).unsqueeze(0)))[0].numpy()


def trends(net, blob, profile, top_fragments, step=0.05, limit=4):
    """Which residue types this model leans on, per returned fragment.

    A sensitivity, not a mechanism: the abundance of one residue type is raised
    by `step` and the fragment's score recomputed. A positive number means the
    model scores that fragment higher in sites richer in that residue. It does
    not mean the residue causes the contact.
    """
    residues = blob['residues']
    base = _scores(net, profile)
    deltas = np.zeros((len(residues), len(base)), dtype=np.float32)
    for i in range(len(residues)):
        bumped = profile.copy()
        bumped[i] = min(1.0, bumped[i] + step)
        deltas[i] = _scores(net, bumped) - base
    out = {}
    for index in top_fragments:
        order = np.argsort(-np.abs(deltas[:, index]))[:limit]
        out[int(index)] = [
            {'residue': residues[int(i)],
             'effect': round(float(deltas[int(i), index]), 5)}
            for i in order if abs(float(deltas[int(i), index])) > 1e-6]
    return out


def predict(pocket_residues, path=None, top=15, with_trends=True):
    """Rank the fragment vocabulary for one pocket.

    `pocket_residues` is a list like ["ASP 189 A", "SER 190 A", ...] -- the
    same shape the corpus stores, and obtainable from any structure without a
    bound ligand.
    """
    from pharmacophore import reverse as R

    net, blob = _model(path)
    profile = R.pocket_profile({'pocket_residues': list(pocket_residues)})
    if profile.shape[0] != blob['n_features']:
        raise ValueError('pocket descriptor has %d features, the model expects '
                         '%d' % (profile.shape[0], blob['n_features']))
    scores = _scores(net, profile)
    order = np.argsort(-scores)[:top]
    vocabulary = blob['vocabulary']

    trend_map = trends(net, blob, profile, order) if with_trends else {}
    return {
        'n_pocket_residues': len(pocket_residues),
        'fragments': [
            {'rank': rank + 1,
             'smiles': vocabulary[int(i)],
             'score': round(float(scores[int(i)]), 4),
             'driven_by': trend_map.get(int(i), [])}
            for rank, i in enumerate(order)],
        'vocabulary_size': len(vocabulary),
        # Stated in the payload so a caller cannot present retrieval as design.
        'interpretation': ('fragments retrieved from a fixed BRICS vocabulary '
                           'built from training ligands; this ranks known '
                           'chemistry for this site, it does not generate new '
                           'molecules'),
        'model': {
            'trained_on_complexes': blob.get('train_complexes'),
            'regime': blob.get('regime'),
            **(blob.get('metrics') or {}),
        },
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--regime', default='unseen_protein')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    train_and_save(args.release, args.regime, args.out, args.epochs)
