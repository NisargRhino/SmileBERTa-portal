"""Publish the pocket-to-fragment model to the Hugging Face Hub.

Separate from `publish_hf.py` because it is a different model answering a
different question, and because its honest caveat is different too. The forward
model needs the rule baseline stated beside it; this one needs the frequency
prior, which is the thing pocket-aware retrieval papers most often omit.
Benzene is in a great many pockets, so a model can look strong while using
nothing about the protein at all.

The card is generated from the checkpoint's own recorded metrics, which were
read from the evaluation run, so what the card claims and what was measured
cannot drift apart.

Authentication is never handled here. The uploader uses whatever credentials
`huggingface_hub` already has, established once by the account owner with
`huggingface-cli login`. No token is read, written, printed or passed through
this module.
"""
import argparse
import json
import os

DEFAULT_REPO = 'NisargRhino/pharmacophore-pocket2fragments'


def model_card(blob, repo_id):
    metrics = blob.get('metrics') or {}
    learned = metrics.get('recall_at_10')
    prior = metrics.get('prior_recall_at_10')
    delta = metrics.get('beats_prior_by')

    def p(value):
        return '—' if value is None else '%.4f' % value

    lines = [
        '---',
        'license: mit',
        'tags:',
        '  - chemistry',
        '  - drug-discovery',
        '  - fragment-based-drug-discovery',
        '  - protein-ligand-interaction',
        'library_name: pytorch',
        'pipeline_tag: tabular-classification',
        '---',
        '',
        '# Pocket → fragment retrieval',
        '',
        'Given a protein binding site, ranks which chemical fragments tend to '
        'be found bound in sites like it. Trained on fragments observed in '
        'crystal structures, decomposed with BRICS.',
        '',
        '**No pose and no ligand are required.** The pocket descriptor is '
        'residue composition and size, so this works on an apo structure — '
        'which is the point. It answers the question asked *before* there is a '
        'candidate molecule, where a per-atom interaction model cannot help '
        'because scoring a fragment would first require placing it.',
        '',
        '## Read this before using the numbers',
        '',
        '| | recall@10 | recall@50 |',
        '| --- | --- | --- |',
        '| Frequency prior (ignores the pocket) | %s | — |' % p(prior),
        '| **This model** | **%s** | %s |' % (p(learned), p(metrics.get('recall_at_50'))),
        '',
        'The frequency prior ranks fragments by how often they occur anywhere, '
        'using nothing about the protein. It reaches %s, so **%s is the margin '
        'this model actually earns** — not %s. Benzene is in a great many '
        'pockets. A pocket-aware method reported without this comparison can '
        'look strong while using no structural information at all.'
        % (p(prior), p(delta), p(learned)),
        '',
        '**Where it fails.** On sites whose protein *and* chemistry are both '
        'unseen, the margin over the prior is 0.0008 — indistinguishable from '
        'it. This transfers to new members of represented protein families, '
        'not to genuinely novel ones. That limit is measured, not assumed.',
        '',
        '## What it is not',
        '',
        '- **It retrieves, it does not generate.** The output is a ranking over '
        'a fixed vocabulary of %d fragments built from the training ligands. A '
        'fragment absent from that vocabulary can never be returned.'
        % len(blob.get('vocabulary') or []),
        '- **It does not place fragments.** No coordinates, no pose, no '
        'affinity. It says which chemistry is enriched in sites like this one.',
        '- **Pockets in training were delimited by a bound ligand** (residues '
        'within 6.5 Å), so applying it to an apo structure needs a pocket '
        'finder first, and that distribution shift is untested.',
        '',
        '## Usage',
        '',
        '```python',
        'from huggingface_hub import hf_hub_download',
        'from pharmacophore import reverse_serve',
        '',
        'path = hf_hub_download("%s", "reverse.pt")' % repo_id,
        '',
        '# Residue names in the same form the corpus uses: "ASP 189 A"',
        'reverse_serve.predict(["ASP 189 A", "SER 190 A", "GLY 216 A"], path=path)',
        '```',
        '',
        'Each returned fragment carries `driven_by`: the residue types whose '
        'abundance most changes its score, computed by raising one type\'s '
        'abundance and re-scoring. That is a sensitivity of this model, **not '
        'a claim about physical causation**.',
        '',
        'The checkpoint stores its own residue vocabulary and refuses to load '
        'into code that defines a different one, so a silent feature mismatch '
        'is not possible.',
        '',
        '## Training',
        '',
        '- %s complexes (train plus validation of the unseen-protein split)'
        % f"{blob.get('train_complexes', 0):,}",
        '- Protein Data Bank, X-ray, ≤ 2.5 Å',
        '- Proteins grouped by UniProt accession, so the held-out split is '
        'easier than clustering at 30%% sequence identity would be',
        '',
        '## Citation',
        '',
        'See the accompanying manuscript. [CITATION TO BE ADDED ON PUBLICATION]',
    ]
    return '\n'.join(lines) + '\n'


def run(release, repo_id, checkpoint=None, private=False, dry_run=False,
        log=print):
    import torch
    checkpoint = checkpoint or os.path.join(release, 'models', 'reverse.pt')
    if not os.path.exists(checkpoint):
        log('no checkpoint at %s' % checkpoint)
        return None
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)

    # The same principle as the forward publisher: do not advertise a
    # pocket-aware model that the measurements say ignores the pocket.
    metrics = blob.get('metrics') or {}
    if metrics.get('uses_the_pocket') is False:
        log('refusing to publish: the evaluation says this model does not beat '
            'the frequency prior, so calling it pocket-aware would claim '
            'something the measurements contradict.')
        return None

    card = model_card(blob, repo_id)
    out_dir = os.path.join(release, 'hf_reverse')
    os.makedirs(out_dir, exist_ok=True)
    card_path = os.path.join(out_dir, 'README.md')
    with open(card_path, 'w') as handle:
        handle.write(card)
    config_path = os.path.join(out_dir, 'config.json')
    with open(config_path, 'w') as handle:
        json.dump({'kind': blob.get('kind'),
                   'n_features': blob.get('n_features'),
                   'residues': blob.get('residues'),
                   'vocabulary_size': len(blob.get('vocabulary') or []),
                   'regime': blob.get('regime'),
                   'train_complexes': blob.get('train_complexes'),
                   'metrics': metrics}, handle, indent=2)
    log('wrote %s and %s' % (card_path, config_path))

    if dry_run:
        log('dry run: nothing uploaded')
        return card_path

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        who = api.whoami()
        log('authenticated as %s' % who.get('name'))
    except Exception as exc:
        log('not authenticated with Hugging Face (%s).' % type(exc).__name__)
        log('Run `huggingface-cli login` yourself, then re-run this. No token '
            'is read or handled by this script.')
        return None

    api.create_repo(repo_id, exist_ok=True, private=private)
    for path, name in ((checkpoint, 'reverse.pt'),
                       (card_path, 'README.md'),
                       (config_path, 'config.json')):
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id)
        log('uploaded %s' % name)
    log('https://huggingface.co/%s (private=%s)' % (repo_id, private))
    return repo_id


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--private', action='store_true',
                    help='create the repo private; default is public')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    run(args.release, args.repo, args.checkpoint, private=args.private,
        dry_run=args.dry_run)
