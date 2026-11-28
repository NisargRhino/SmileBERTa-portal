"""Publish the pharmacophore model to the Hugging Face Hub.

The model card is generated from the committed results files, so what the card
claims and what the evaluation measured cannot drift apart. That matters more
than usual here: a card is the only thing most people read before using a
model, and this one has caveats that a reader needs — the labels are
geometrically defined, so a zero-parameter rule baseline already reaches most
of the headline score, and the pocket is defined by a bound ligand, so apo
structures are out of scope.

Authentication is never handled here. The uploader uses whatever credentials
`huggingface_hub` already has, which the account owner establishes once with
`huggingface-cli login`. No token is read, written, printed or passed through
this module.

Refuses to upload a checkpoint whose recorded ablation verdict is not
`uses_the_pocket`, for the same reason `train_production` refuses to write one:
publishing a pocket-conditioned model that does not use the pocket would
advertise something the measurements contradict.
"""
import argparse
import json
import os

from pharmacophore import figures as F
from pharmacophore import paper as P

DEFAULT_REPO = 'NisargRhino/pharmacophore-geometric'


def model_card(release, repo_id, metadata):
    stats = F.corpus_statistics(release)
    geometric = P._load(release, 'model_geometric.json')
    rules = P._load(release, 'rule_baseline.json')
    baselines = P._load(release, 'baselines.json')
    descriptor = P._load(release, 'model.json')

    def row(regime):
        return (P.REGIME_NAMES[regime],
                P._p(P._auc(geometric, regime)),
                P._n(P._delta(baselines, regime)),
                P._n(P._delta(descriptor, regime)),
                P._n(P._delta(geometric, regime)),
                P._p((((rules or {}).get(regime) or {}).get('test') or {}).get('macro_auc')))

    lines = [
        '---',
        'license: [CHOOSE AN OSI-APPROVED LICENCE]',
        'tags:',
        '  - chemistry',
        '  - drug-discovery',
        '  - protein-ligand-interaction',
        '  - pharmacophore',
        'library_name: pytorch',
        'pipeline_tag: graph-ml',
        '---',
        '',
        '# Pharmacophore predictor (geometric pocket conditioning)',
        '',
        'Predicts, for every heavy atom of a ligand, which protein '
        'interactions that atom makes: hydrogen bonds, salt bridges, '
        'π-stacking, hydrophobic contact and others. Trained on interactions '
        'measured in crystal structures rather than on docking scores.',
        '',
        'Because the task is to label the atoms of the molecule you supply, a '
        'predicted pharmacophore is a substructure of your input by '
        'construction — the model cannot invent atoms that are not there.',
        '',
        '## What it was trained on',
        '',
        '| | |',
        '| --- | --- |',
        '| Complexes | %s |' % f"{stats['complexes']:,}",
        '| Unique proteins | %s |' % f"{len(stats['proteins']):,}",
        '| Unique ligands | %s |' % f"{len(stats['ligands']):,}",
        '| Labelled heavy atoms | %s |' % f"{stats['heavy_atoms']:,}",
        '| Source | Protein Data Bank, X-ray, ≤ 2.5 Å |',
        '',
        'The production checkpoint was fitted on %s complexes (train plus '
        'validation of the unseen-protein split). The metrics below come from '
        'the evaluation run, on a test set this checkpoint never saw.'
        % f"{metadata.get('complexes', 0):,}",
        '',
        '## Results',
        '',
        '| Regime | Macro AUC | Pocket gain: forest | descriptor net | '
        'geometric net | Rule baseline |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for regime in P.REGIMES:
        lines.append('| %s | %s | %s | %s | %s | %s |' % row(regime))
    lines += [
        '',
        '"Pocket gain" is the macro AUC lost when the pocket is removed, each '
        'model measured against its own control. For the networks the control '
        'is the same architecture with the pocket masked — identical '
        'parameter count, depth and schedule — so the difference is the '
        'conditioning rather than capacity.',
        '',
        '## Read the rule baseline before trusting the headline',
        '',
        'Interactions are **defined** geometrically: a salt bridge is a '
        'charged ligand atom within 5.0 Å of an oppositely charged protein '
        'atom. This model is given per-atom distances to nearby protein '
        'atoms, so it has much of what that definition consumes. Hand-coded '
        'rules reproducing the definitions, **with no parameters fitted**, '
        'already reach the "Rule baseline" column above.',
        '',
        'So the model should be judged on how far it improves on that column, '
        'not on how far it is above chance. Given a pose, this task is '
        'largely determined by geometry.',
        '',
        '## Limitations',
        '',
        '- **A pose is required for site-specific answers.** The model scores '
        'atoms from their distances to pocket atoms. Without a bound '
        'conformation it falls back to a ligand-only answer: which atoms of '
        'this molecule tend to interact, not which atoms bind your protein.',
        '- **Pockets are defined by a bound ligand.** Residues are selected '
        'within 6.5 Å of the ligand, so apo structures need a pocket finder '
        'first, and that distribution shift is untested here.',
        '- **Proteins are grouped by UniProt accession, not sequence '
        'identity**, so the unseen-protein split is easier than clustering at '
        '30% identity would be.',
        '- **No prospective validation.** All numbers are retrospective on '
        'held-out structures.',
        '- Acyclic ligands and cofactors are excluded from training.',
        '',
        '## Usage',
        '',
        '```python',
        'from huggingface_hub import hf_hub_download',
        'from pharmacophore import model as Model, serve',
        '',
        'path = hf_hub_download("%s", "geometric.pt")' % repo_id,
        '',
        '# Ligand-only: which atoms of this molecule tend to interact',
        'serve.predict("CC(=O)Oc1ccccc1C(=O)O", path=path)',
        '',
        '# Site-specific: needs the bound pose',
        '# pocket = serve.pocket_from_pdb(pdb_text, ligand_mol)',
        '# serve.predict(smiles, pocket_record=pocket, path=path)',
        '```',
        '',
        'The checkpoint stores its own feature dimensions and interaction '
        'vocabulary, and refuses to load into code that defines them '
        'differently, so a silent mismatch is not possible.',
        '',
        '## Citation',
        '',
        'See the accompanying manuscript. [CITATION TO BE ADDED ON '
        'PUBLICATION]',
    ]
    return '\n'.join(lines) + '\n'


def run(release, repo_id, checkpoint=None, private=True, dry_run=False,
        log=print):
    checkpoint = checkpoint or os.path.join(release, 'models', 'geometric.pt')
    if not os.path.exists(checkpoint):
        log('no checkpoint at %s' % checkpoint)
        return None

    import torch
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
    metadata = blob.get('metadata') or {}
    verdict = metadata.get('ablation_verdict')
    if verdict != 'uses_the_pocket':
        log('refusing to publish: the recorded ablation verdict is %r. '
            'Publishing a pocket-conditioned model that does not use the '
            'pocket would advertise something the measurements contradict.'
            % verdict)
        return None

    card = model_card(release, repo_id, metadata)
    out_dir = os.path.join(release, 'hf')
    os.makedirs(out_dir, exist_ok=True)
    card_path = os.path.join(out_dir, 'README.md')
    with open(card_path, 'w') as handle:
        handle.write(card)
    config_path = os.path.join(out_dir, 'config.json')
    with open(config_path, 'w') as handle:
        json.dump({'kind': blob.get('kind'),
                   'atom_dim': blob.get('atom_dim'),
                   'neighbour_dim': blob.get('neighbour_dim'),
                   'interactions': blob.get('interactions'),
                   'metadata': metadata}, handle, indent=2)
    log('wrote %s and %s' % (card_path, config_path))

    if dry_run:
        log('dry run: nothing uploaded')
        return card_path

    from huggingface_hub import HfApi
    api = HfApi()
    # Whoami first: a clear "you are not logged in" beats a failed upload
    # halfway through, and this module never touches the token itself.
    try:
        who = api.whoami()
        log('authenticated as %s' % who.get('name'))
    except Exception as exc:
        log('not authenticated with Hugging Face (%s).' % type(exc).__name__)
        log('Run `huggingface-cli login` yourself, then re-run this. No token '
            'is read or handled by this script.')
        return None

    api.create_repo(repo_id, exist_ok=True, private=private)
    for path, name in ((checkpoint, 'geometric.pt'),
                       (card_path, 'README.md'),
                       (config_path, 'config.json')):
        api.upload_file(path_or_fileobj=path, path_in_repo=name,
                        repo_id=repo_id)
        log('uploaded %s' % name)
    log('https://huggingface.co/%s (private=%s)' % (repo_id, private))
    return repo_id


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--public', action='store_true',
                    help='create the repo public; default is private')
    ap.add_argument('--dry-run', action='store_true',
                    help='write the card and config but upload nothing')
    args = ap.parse_args()
    run(args.release, args.repo, args.checkpoint, private=not args.public,
        dry_run=args.dry_run)
