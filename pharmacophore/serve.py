"""Serve the pharmacophore model: a molecule in, its binding atoms out.

Separate from `train.py` on purpose. The evaluation runs hold a test set back
and must never see it; this loads a checkpoint and answers questions. Keeping
them apart is what stops a convenience import from quietly giving an evaluation
access to weights trained on its own test split.

Two modes, and the difference matters to anyone reading the output:

**With a pocket.** Requires a pose — the model scores each atom from its
distances to nearby protein atoms — so this needs a complex, not just a SMILES
string and a protein name. Given one, the prediction is specific to that site.

**Without a pocket.** Falls back to the ligand-only arm, which answers "which
atoms of this molecule tend to make interactions" rather than "which atoms bind
*this* protein". That is a weaker and different claim, and the response says so
rather than letting a caller assume otherwise.
"""
import os

import numpy as np

CHECKPOINT = os.environ.get('SB_PHARMACOPHORE_MODEL',
                            os.path.join('corpus', 'v1', 'models', 'geometric.pt'))

# Set to a Hub repo id to fetch the checkpoint instead of reading it from disk.
# The deployed API does not carry the corpus, so this is how it gets a model
# without the 8 MB file being baked into the image.
HF_REPO = os.environ.get('SB_PHARMACOPHORE_HF', '')
HF_FILE = os.environ.get('SB_PHARMACOPHORE_HF_FILE', 'geometric.pt')

_cache = {}


def _resolve(path=None):
    """Where the checkpoint is, downloading from the Hub if that is configured.

    A local path always wins, so a developer with a freshly trained model does
    not silently get served the published one instead.
    """
    if path:
        return path
    if os.path.exists(CHECKPOINT):
        return CHECKPOINT
    if HF_REPO:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_REPO, HF_FILE)
    return CHECKPOINT


# Why the last availability check failed, for the status endpoint to report.
# A swallowed download error used to surface as "no trained checkpoint on this
# host", which is what a host with no Hub configured looks like -- so a network
# or permissions failure was indistinguishable from an unconfigured deployment,
# and sent debugging in the wrong direction.
last_error = None


def available(path=None):
    global last_error
    last_error = None
    if path:
        return os.path.exists(path)
    if os.path.exists(CHECKPOINT):
        return True
    if not HF_REPO:
        return False
    try:
        # Resolving downloads on first call and is cached afterwards; doing it
        # here means the status endpoint reports honestly rather than claiming
        # availability that the first real request would disprove.
        return os.path.exists(_resolve())
    except Exception as exc:
        last_error = 'could not fetch %s from %s: %s: %s' % (
            HF_FILE, HF_REPO, type(exc).__name__, str(exc)[:160])
        return False


def _model(path=None):
    """Load once per process. The model is ~8 MB, the API is memory-bound."""
    resolved = _resolve(path)
    if resolved not in _cache:
        from pharmacophore import model as Model
        _cache[resolved] = Model.load_checkpoint(resolved)
    return _cache[resolved]


def predict(smiles, pocket_record=None, path=None, threshold=0.5):
    """Per-atom interaction probabilities for one molecule.

    `pocket_record` is a corpus-shaped dict carrying `ligand_xyz` and
    `pocket_atoms`; without it the pocket is masked and the answer is
    ligand-only.
    """
    import torch
    from rdkit import Chem
    from pharmacophore import dataset as D
    from pharmacophore import model as Model
    from pharmacophore.interactions import INTERACTIONS

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('could not parse SMILES')
    mol = Chem.RemoveHs(mol)
    n_heavy = mol.GetNumAtoms()
    if n_heavy == 0:
        raise ValueError('molecule has no heavy atoms')

    # Validated before the checkpoint is loaded: this is an argument error, and
    # it should not cost an 8 MB model load to report one.
    canonical = Chem.MolToSmiles(mol)
    if pocket_record:
        # Matching atom *counts* is not enough to know the pose belongs to this
        # molecule -- two different ligands with nine heavy atoms each pass that
        # test, and so does the right ligand in the wrong atom order. Comparing
        # canonical SMILES checks identity and ordering in one step, since the
        # pocket record carries the SMILES its coordinates were aligned to.
        pose_smiles = pocket_record.get('smiles')
        if pose_smiles and pose_smiles != canonical:
            raise ValueError('the pose is for %s, not %s; a site-specific '
                             'prediction would describe the wrong atoms'
                             % (pose_smiles, canonical))

    net, blob = _model(path)
    atoms = np.array([D.atom_features(mol, i) for i in range(n_heavy)],
                     dtype=np.float32)

    neighbours = np.zeros((n_heavy, D.N_NEIGHBOURS, D.NEIGHBOUR_DIM), dtype=np.float32)
    nmask = np.zeros((n_heavy, D.N_NEIGHBOURS), dtype=bool)
    used_pocket = False
    if pocket_record:
        features, mask = D.neighbour_features(pocket_record)
        if features is not None and features.shape[0] == n_heavy:
            neighbours, nmask = features, mask
            used_pocket = True

    with torch.no_grad():
        logits = net(torch.from_numpy(atoms).unsqueeze(0),
                     torch.from_numpy(neighbours).unsqueeze(0),
                     torch.from_numpy(nmask).unsqueeze(0),
                     torch.ones(1, n_heavy, dtype=torch.bool))
        probabilities = torch.sigmoid(logits)[0].numpy()

    per_atom = []
    for i in range(n_heavy):
        types = {name: round(float(probabilities[i][j]), 4)
                 for j, name in enumerate(INTERACTIONS)
                 if probabilities[i][j] >= threshold}
        per_atom.append({
            'atom': i,
            'element': mol.GetAtomWithIdx(i).GetSymbol(),
            'score': round(float(probabilities[i].max()), 4),
            'interactions': types,
        })

    order = np.argsort(-probabilities.max(axis=1))
    return {
        'smiles': canonical,
        'n_heavy_atoms': n_heavy,
        'used_pocket': used_pocket,
        # Stated in the payload, not just the docs: a caller that forgets to
        # send a pocket should not be able to present the answer as
        # protein-specific.
        'interpretation': ('per-atom interactions predicted for this pocket'
                           if used_pocket else
                           'ligand-only: which atoms of this molecule tend to '
                           'interact, not which bind a particular protein'),
        'per_atom': per_atom,
        'pharmacophore_atoms': [int(i) for i in order
                                if probabilities[i].max() >= threshold],
        'model': {
            'kind': blob.get('kind'),
            'trained_on': (blob.get('metadata') or {}).get('complexes'),
            'test_macro_auc': (blob.get('metadata') or {}).get('test_macro_auc'),
            'ablation_delta': (blob.get('metadata') or {}).get('ablation_delta'),
            # The bar this model has to clear, carried with it so the page
            # cannot quote a figure the checkpoint does not support.
            'rule_baseline_macro_auc': (
                blob.get('metadata') or {}).get('rule_baseline_macro_auc'),
            'ligand_only_macro_auc': (
                blob.get('metadata') or {}).get('ligand_only_macro_auc'),
        },
    }


def pocket_from_pdb(pdb_text, ligand_mol):
    """Build the pocket record the model needs from a structure and a bound pose.

    The coordinates are returned in **canonical SMILES order**, not the order
    the structure lists its atoms in, because `predict` builds its atom
    descriptors with `Chem.MolFromSmiles` and that uses canonical order. The two
    disagree for almost every ligand -- benzamidine is `C C C C C C C N N` in
    3PTB and `N C N C C C C C C` canonically -- and the arrays are the same
    length either way, so a mismatch does not raise. It just pairs every atom's
    descriptor with another atom's neighbourhood.

    This is the same defect that made every pocket gain in the first evaluation
    run too large. Fixing it there and not here would have put a model trained
    on aligned features behind an API that scrambles them.
    """
    from rdkit import Chem
    from pharmacophore import complexes as C

    pocket = C.pocket_residues(pdb_text, [
        {'xyz': tuple(ligand_mol.GetConformer().GetAtomPosition(i))}
        for i in range(ligand_mol.GetNumAtoms())])
    ligand_xyz, pocket_atoms = C.pocket_geometry(pocket, ligand_mol)

    smiles = Chem.MolToSmiles(ligand_mol)
    # RDKit writes this as "[0,1,2,]" -- a trailing comma, so not valid JSON.
    raw = ligand_mol.GetProp('_smilesAtomOutputOrder')
    order = [int(x) for x in raw.strip().strip('[]').split(',') if x.strip()]
    if ligand_xyz and len(order) == len(ligand_xyz):
        ligand_xyz = [ligand_xyz[i] for i in order]
    elif ligand_xyz:
        # Refuse rather than serve a silently mispaired pose: a site-specific
        # answer built on the wrong atoms is worse than no pose at all.
        raise ValueError('atom-order mapping has %d entries for %d ligand '
                         'atoms; cannot align the pose'
                         % (len(order), len(ligand_xyz)))
    return {'ligand_xyz': ligand_xyz, 'pocket_atoms': pocket_atoms,
            'smiles': smiles}
