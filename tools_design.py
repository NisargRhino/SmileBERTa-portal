"""Design-side tools: tautomers, reactions, synthesisability and 3D overlay.

All native RDKit. No new dependency, no network, and nothing resident: every
function parses what it is given, answers, and drops it. That matters because
`smileberta-api` runs against a 512 MB tier and already idles near 404 MB.

Two of these read tables that ship inside RDKit's own `Contrib` tree
(`SA_Score/sascorer.py` and `NP_Score/npscorer.py`). They are part of the
installed package, so they travel with `requirements-render.txt` and need no
extra file in the image. `npscorer.readNPModel()` reads a ~2 MB gzip and
prints to stdout while doing it, so it is loaded once, lazily, with stdout
captured -- see `_np_model`.

What is deliberately NOT here
-----------------------------
**pKa prediction.** Asked for repeatedly and genuinely useful, but every
usable method is a trained model and RDKit has none. An invented pKa is worse
than no pKa, because a medicinal chemist will act on it. `admet.py` already
takes this line for CYP, hERG, Ames and LD50 and this module follows it.

**Retrosynthesis.** Same reason. A route that looks plausible and is not is an
expensive thing to hand someone.
"""

import io
import os
import sys
import contextlib

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')


class ToolError(Exception):
    """A problem the caller can fix, reported as 400 rather than 500."""


# How many tautomers to return. The enumerator is exhaustive and a molecule
# with several amide and enol centres can run to thousands, which is neither
# useful to read nor cheap to serialise.
MAX_TAUTOMERS = 24

# Cap on reaction products, for the same reason: a two-component enumeration
# over a permissive SMARTS is unbounded.
MAX_PRODUCTS = 50


def _mol(smiles, what='molecule'):
    if not smiles or not str(smiles).strip():
        raise ToolError('Give me a %s as SMILES.' % what)
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ToolError('That %s is not valid SMILES: %r' % (what, smiles[:120]))
    return mol


# ── Tautomers ─────────────────────────────────────────────────────────────

def tautomers(smiles):
    """Every tautomer RDKit can reach, and which one it considers canonical.

    Tautomers matter because they are the same compound on paper and different
    molecules to a docking program: a 2-hydroxypyridine and its 2-pyridone
    form present different hydrogen-bond donors to the same pocket. A docking
    result is only as good as the tautomer that was handed to it, and the one
    a chemist draws is frequently not the one that predominates.

    The canonical form is RDKit's scoring heuristic, not a measurement: it
    favours aromatic rings and carbonyls by a fixed rule set. It is a sensible
    default for preparing a ligand, and it is not evidence about which form
    actually predominates in water, which depends on pH and solvent.
    """
    mol = _mol(smiles)
    enumerator = rdMolStandardize.TautomerEnumerator()
    try:
        enumerated = list(enumerator.Enumerate(mol))
        canonical = enumerator.Canonicalize(mol)
    except Exception as exc:
        raise ToolError('Tautomer enumeration failed: %s' % exc) from exc

    canon_smiles = Chem.MolToSmiles(canonical)
    seen, out = set(), []
    for taut in enumerated:
        smi = Chem.MolToSmiles(taut)
        if smi in seen:
            continue
        seen.add(smi)
        out.append({
            'smiles': smi,
            'canonical': smi == canon_smiles,
            'formula': rdMolDescriptors.CalcMolFormula(taut),
            'hbd': rdMolDescriptors.CalcNumHBD(taut),
            'hba': rdMolDescriptors.CalcNumHBA(taut),
            'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(taut),
        })
    # Canonical first, then by donor count: the donors are what change the
    # docking answer, so they are what the reader is comparing.
    out.sort(key=lambda t: (not t['canonical'], t['hbd']))
    truncated = len(out) > MAX_TAUTOMERS
    return {
        'input': Chem.MolToSmiles(mol),
        'canonical': canon_smiles,
        'count': len(out),
        'returned': min(len(out), MAX_TAUTOMERS),
        'truncated': truncated,
        'tautomers': out[:MAX_TAUTOMERS],
        'method': 'RDKit MolStandardize TautomerEnumerator',
        'basis': ('The canonical form is RDKit\'s scoring heuristic, which favours '
                  'aromatic and carbonyl forms by a fixed rule set. It is a default '
                  'for ligand preparation, not a measurement of which tautomer '
                  'predominates in water -- that depends on pH and solvent and is '
                  'not computed here.'),
    }


# ── Reaction enumeration ──────────────────────────────────────────────────

# A few reactions worth having to hand, as SMARTS. Each is a transformation a
# medicinal chemist actually runs, not a textbook curiosity, and each is
# written to be narrow enough that it does not fire on unintended atoms.
NAMED_REACTIONS = {
    'amide_coupling': {
        'smarts': '[C:1](=[O:2])[OH].[N;!$(N=*);!$(N-[!#6;!#1]):3]>>[C:1](=[O:2])[N:3]',
        'name': 'Amide coupling',
        'about': 'Carboxylic acid plus amine. The single most used bond-forming '
                 'step in medicinal chemistry.',
        'inputs': 2,
    },
    'suzuki': {
        'smarts': '[c:1][Br,I].[c:2][B]([OH])[OH]>>[c:1][c:2]',
        'name': 'Suzuki coupling',
        'about': 'Aryl halide plus boronic acid, forming a biaryl bond.',
        'inputs': 2,
    },
    'reductive_amination': {
        'smarts': '[C:1]=[O:2].[N;!$(N=*);!$(N-[!#6;!#1]):3]>>[C:1][N:3]',
        'name': 'Reductive amination',
        'about': 'Aldehyde or ketone plus amine, giving the saturated amine.',
        'inputs': 2,
    },
    'sulfonamide': {
        'smarts': '[S:1](=[O:2])(=[O:3])[Cl].[N;!$(N=*):4]>>[S:1](=[O:2])(=[O:3])[N:4]',
        'name': 'Sulfonamide formation',
        'about': 'Sulfonyl chloride plus amine.',
        'inputs': 2,
    },
    'ester_hydrolysis': {
        'smarts': '[C:1](=[O:2])[O][C;!$(C=O)]>>[C:1](=[O:2])[OH]',
        'name': 'Ester hydrolysis',
        'about': 'Ester to the free acid. Often the last step to the active form.',
        'inputs': 1,
    },
    'nitro_reduction': {
        'smarts': '[c:1][N+](=O)[O-]>>[c:1][NH2]',
        'name': 'Nitro reduction',
        'about': 'Aromatic nitro to the aniline, a very common two-step entry '
                 'to an amide.',
        'inputs': 1,
    },
}


def named_reactions():
    """The reaction list, for a UI that has to offer a choice."""
    return [{'id': k, 'name': v['name'], 'about': v['about'], 'inputs': v['inputs'],
             'smarts': v['smarts']} for k, v in sorted(NAMED_REACTIONS.items())]


def run_reaction(reaction, reactants, smarts=None):
    """Apply a reaction to one or two reactants and return the products.

    This is enumeration, not synthesis planning. It answers "what would this
    bond-forming step give me from these starting materials", which is the
    question behind building a small analogue series by hand. It does not say
    the reaction will work, what the yield would be, or whether the product is
    stable -- none of which follows from a SMARTS pattern.

    A custom `smarts` is accepted because the named list cannot cover a real
    project, but it is run through the same product cap: a permissive pattern
    against a polyfunctional substrate is unbounded.
    """
    if smarts:
        pattern = str(smarts).strip()
        label = 'custom SMARTS'
        about = None
    else:
        entry = NAMED_REACTIONS.get(str(reaction or '').strip())
        if not entry:
            raise ToolError('Unknown reaction %r. Known: %s'
                            % (reaction, ', '.join(sorted(NAMED_REACTIONS))))
        pattern = entry['smarts']
        label = entry['name']
        about = entry['about']

    try:
        rxn = AllChem.ReactionFromSmarts(pattern)
    except Exception as exc:
        raise ToolError('That reaction SMARTS could not be parsed: %s' % exc) from exc
    if rxn is None:
        raise ToolError('That reaction SMARTS could not be parsed.')
    rxn.Initialize()
    wanted = rxn.GetNumReactantTemplates()

    if isinstance(reactants, str):
        reactants = [reactants]
    reactants = [r for r in (reactants or []) if str(r).strip()]
    if len(reactants) != wanted:
        raise ToolError('%s needs %d reactant%s, got %d.'
                        % (label, wanted, '' if wanted == 1 else 's', len(reactants)))
    mols = [_mol(r, 'reactant') for r in reactants]

    try:
        raw = rxn.RunReactants(tuple(mols))
    except Exception as exc:
        raise ToolError('The reaction could not be run: %s' % exc) from exc

    seen, products = set(), []
    for group in raw:
        for prod in group:
            try:
                Chem.SanitizeMol(prod)
            except Exception:
                # A template can produce a valence-impossible product; that is
                # a fact about the pattern, not an error worth failing on.
                continue
            smi = Chem.MolToSmiles(prod)
            if smi in seen:
                continue
            seen.add(smi)
            products.append({
                'smiles': smi,
                'formula': rdMolDescriptors.CalcMolFormula(prod),
                'mw': round(Descriptors.MolWt(prod), 2),
                'logp': round(Descriptors.MolLogP(prod), 2),
                'tpsa': round(rdMolDescriptors.CalcTPSA(prod), 1),
            })
            if len(products) >= MAX_PRODUCTS:
                break
        if len(products) >= MAX_PRODUCTS:
            break

    return {
        'reaction': label,
        'about': about,
        'smarts': pattern,
        'reactants': [Chem.MolToSmiles(m) for m in mols],
        'products': products,
        'count': len(products),
        'truncated': len(products) >= MAX_PRODUCTS,
        'basis': ('Enumeration of what this transformation would give from these '
                  'starting materials. It does not predict whether the reaction '
                  'works, its yield, or the stability of the product.'),
    }


# ── Synthesisability ──────────────────────────────────────────────────────

_np_model = {'fs': None, 'tried': False}


def _np_scorer():
    """RDKit's natural-product-likeness model, loaded once and lazily.

    `readNPModel()` reads a gzipped table and prints progress to stdout, which
    would land in the middle of a JSON response under gunicorn, so stdout is
    captured for the duration.
    """
    if _np_model['tried']:
        return _np_model['fs']
    _np_model['tried'] = True
    try:
        import rdkit
        contrib = os.path.join(os.path.dirname(rdkit.__file__), 'Contrib')
        path = os.path.join(contrib, 'NP_Score')
        if path not in sys.path:
            sys.path.append(path)
        import npscorer                       # noqa: PLC0415 -- contrib, lazy
        with contextlib.redirect_stdout(io.StringIO()):
            _np_model['fs'] = npscorer.readNPModel()
    except Exception:
        _np_model['fs'] = None
    return _np_model['fs']


def _sa_scorer():
    try:
        import rdkit
        path = os.path.join(os.path.dirname(rdkit.__file__), 'Contrib', 'SA_Score')
        if path not in sys.path:
            sys.path.append(path)
        import sascorer                       # noqa: PLC0415 -- contrib, lazy
        return sascorer
    except Exception:
        return None


def synthesis_score(smiles):
    """How hard this is likely to be to make, and how natural-product-like.

    Two published scores, both fragment-based and both cheap:

    - **Synthetic accessibility (SA)**, 1 to 10, low is easier. Ertl and
      Schuffenhauer 2009 (J Cheminform 1:8). It counts how often a molecule's
      fragments appear in PubChem and penalises ring complexity, stereocentres
      and macrocycles. A score near 1 is something like aspirin; above about 6
      is a molecule a chemist will push back on.

    - **Natural-product likeness (NP)**, about -5 to +5, high is more
      natural-product-like. Ertl, Roggo and Schuffenhauer 2008
      (J Chem Inf Model 48:68). Useful context, not a quality judgement.

    Both are statements about *fragment frequency in a reference set*, not
    about any particular route. A low SA score does not mean a route exists,
    and a high one does not mean the molecule is unmakeable -- it means it
    does not look like the things that have been made before.
    """
    mol = _mol(smiles)
    out = {
        'smiles': Chem.MolToSmiles(mol),
        'formula': rdMolDescriptors.CalcMolFormula(mol),
        'heavy_atoms': mol.GetNumHeavyAtoms(),
        'rings': rdMolDescriptors.CalcNumRings(mol),
        'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol),
        'stereocentres': len(Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False)),
        'spiro_atoms': rdMolDescriptors.CalcNumSpiroAtoms(mol),
        'bridgehead_atoms': rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        'fraction_sp3': round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
    }

    sa = _sa_scorer()
    if sa is None:
        out['sa_score'] = None
        out['sa_note'] = 'RDKit\'s SA_Score contrib module is not importable here.'
    else:
        value = round(sa.calculateScore(mol), 2)
        out['sa_score'] = value
        out['sa_scale'] = '1 (easy) to 10 (hard)'
        out['sa_reading'] = (
            'straightforward' if value < 3.5 else
            'moderate' if value < 6 else
            'a chemist will push back on this')
        out['sa_citation'] = ('Ertl & Schuffenhauer, Journal of Cheminformatics '
                              '2009, 1:8')

    fs = _np_scorer()
    if fs is None:
        out['np_score'] = None
        out['np_note'] = 'RDKit\'s NP_Score contrib model is not importable here.'
    else:
        try:
            import npscorer                   # noqa: PLC0415
            out['np_score'] = round(npscorer.scoreMol(mol, fs), 2)
            out['np_scale'] = '-5 (synthetic-like) to +5 (natural-product-like)'
            out['np_citation'] = ('Ertl, Roggo & Schuffenhauer, J. Chem. Inf. '
                                  'Model. 2008, 48, 68')
        except Exception:
            out['np_score'] = None

    out['basis'] = (
        'Both scores are fragment-frequency statistics against a reference set. '
        'They say how usual a molecule looks, not whether a route to it exists. '
        'No route is proposed and no yield is predicted.')
    return out


# ── 3D overlay ────────────────────────────────────────────────────────────

def align_molecules(reference, probe, seed=0xf00d):
    """Overlay one molecule on another in 3D and score how well they match.

    This is the question behind scaffold hopping: two molecules with no shared
    substructure can still present the same shape and the same chemistry to a
    pocket. A fingerprint comparison says they are unrelated; an overlay says
    whether they could bind the same way.

    Uses RDKit's Open3DAlign (Tosco, Balle & Shiri 2011), which aligns on
    MMFF94 atom types rather than on a substructure match, so it works on
    molecules with nothing in common. Conformers are generated with ETKDG from
    a fixed seed so the same pair gives the same number twice.

    The honest limits, which matter here more than most:

    - One conformer each. A flexible molecule has many, and the best overlay
      of two *particular* conformers is a lower bound on the best overlay of
      the two molecules.
    - The score is unitless. It rises with molecular size, so it compares
      candidates against *the same reference*, and comparing scores across
      different references means nothing.
    - It is a shape-and-type match. It is not a binding prediction.
    """
    ref = _mol(reference, 'reference molecule')
    prb = _mol(probe, 'probe molecule')

    prepared = []
    for mol, label in ((ref, 'reference'), (prb, 'probe')):
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ToolError('No 3D conformer could be generated for the %s. '
                            'That usually means an impossible valence or a '
                            'very strained ring.' % label)
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
        except Exception:
            pass                      # an unoptimised conformer still aligns
        prepared.append(mol)
    ref3d, prb3d = prepared

    ref_props = AllChem.MMFFGetMoleculeProperties(ref3d)
    prb_props = AllChem.MMFFGetMoleculeProperties(prb3d)
    if ref_props is None or prb_props is None:
        raise ToolError('MMFF94 could not type one of these molecules, so '
                        'Open3DAlign cannot run on this pair.')
    try:
        o3a = AllChem.GetO3A(prb3d, ref3d, prb_props, ref_props)
        rmsd = o3a.Align()
        score = o3a.Score()
    except Exception as exc:
        raise ToolError('The overlay failed: %s' % exc) from exc

    # Shared-substructure context, so the reader can tell a genuine scaffold
    # hop from two molecules that were obviously similar to begin with.
    # Whether the MCS was *measured* has to be tracked separately from its
    # size. A failed or timed-out search also leaves the count at zero, and
    # zero shared atoms is the strongest possible scaffold-hop signal, so
    # conflating the two reports a spectacular hop every time the search
    # breaks. When it cannot be measured the verdict is withheld, not guessed.
    mcs_atoms, mcs_measured = 0, False
    try:
        from rdkit.Chem import rdFMCS          # noqa: PLC0415
        res = rdFMCS.FindMCS([ref, prb], timeout=5,
                             ringMatchesRingOnly=True, completeRingsOnly=True)
        if not res.canceled:
            mcs_atoms = res.numAtoms or 0
            mcs_measured = True
    except Exception:
        pass

    return {
        'reference': Chem.MolToSmiles(ref),
        'probe': Chem.MolToSmiles(prb),
        'score': round(float(score), 2),
        'rmsd': round(float(rmsd), 3),
        'aligned_pose_sdf': Chem.MolToMolBlock(prb3d),
        'shared_mcs_atoms': mcs_atoms if mcs_measured else None,
        'reference_heavy_atoms': ref.GetNumHeavyAtoms(),
        'probe_heavy_atoms': prb.GetNumHeavyAtoms(),
        # True when the two share less than half the smaller molecule: the
        # overlay is then saying something a fingerprint cannot. None when the
        # MCS search did not complete, because the answer is unknown, not no.
        'scaffold_hop': (None if not mcs_measured else
                         mcs_atoms < 0.5 * min(ref.GetNumHeavyAtoms(),
                                               prb.GetNumHeavyAtoms())),
        'method': 'RDKit Open3DAlign (MMFF94 atom types), ETKDGv3 conformer, '
                  'fixed seed',
        'citation': 'Tosco, Balle & Shiri, J. Comput. Aided Mol. Des. 2011, 25, 777',
        'basis': ('One ETKDG conformer of each molecule, so this is a lower bound '
                  'on the best achievable overlay. The score is unitless and rises '
                  'with molecular size, so it ranks candidates against one shared '
                  'reference and cannot be compared across references. It measures '
                  'shape and atom-type agreement, not binding.'),
    }


# ── Bioisosteric replacement ──────────────────────────────────────────────

# Replacements drawn from the medicinal-chemistry literature. Each entry says
# what is being swapped, what for, and the reason a chemist reaches for it.
#
# This is a curated table, not a model and not a database query. It is
# deliberately short and deliberately cited: a long auto-generated list of
# "isosteres" with no reasoning attached is how a design tool starts producing
# confident nonsense. `tools_chem.matched_pairs` is the data-driven companion
# to this -- it finds the swaps that were actually made in a reference set.
ISOSTERES = [
    {'from': 'C(=O)O', 'from_name': 'carboxylic acid',
     'to': ['c1nnn[nH]1', 'C(=O)NS(=O)(=O)C', 'C(=O)NO', 'OC(=O)C(F)(F)F'],
     'to_names': ['tetrazole', 'acylsulfonamide', 'hydroxamic acid',
                  'trifluoromethyl ester'],
     'why': 'Keeps an acidic proton and the negative charge at physiological pH '
            'while removing the carboxylate itself, which is often what drives '
            'rapid glucuronidation and poor membrane permeability. Tetrazole is '
            'the classic swap: similar pKa, considerably more lipophilic.',
     'cite': 'Meanwell, J. Med. Chem. 2011, 54, 2529'},
    {'from': 'c1ccccc1', 'from_name': 'benzene ring',
     'to': ['c1ccncc1', 'c1cc[nH]c1', 'C1CC1', 'C12CC3CC(CC(C3)C1)C2'],
     'to_names': ['pyridine', 'pyrrole', 'cyclopropane', 'adamantane'],
     'why': 'A pyridine nitrogen lowers logP and adds a hydrogen-bond acceptor '
            'without changing the shape much. Saturated replacements trade flat '
            'aromatic surface for three-dimensionality, which usually improves '
            'solubility.',
     'cite': 'Lovering, Bikker & Humblet, J. Med. Chem. 2009, 52, 6752'},
    {'from': '[NH]C(=O)', 'from_name': 'amide',
     'to': ['c1ccon1', 'c1cn[nH]c1', 'C(=O)N(C)', 'S(=O)(=O)N'],
     'to_names': ['isoxazole', 'pyrazole', 'N-methyl amide', 'sulfonamide'],
     'why': 'Amides are the most common bond in the field and also the most '
            'common site of protease cleavage. A five-membered heteroaromatic '
            'holds a similar donor-acceptor geometry and is not a substrate.',
     'cite': 'Meanwell, J. Med. Chem. 2011, 54, 2529'},
    # A bare `O` was wrong here: as SMARTS it matches any oxygen at all, so
    # ibuprofen -- which has no ether -- was told to consider replacing its
    # "ether oxygen", matching the carboxylate oxygens instead. This requires
    # a two-coordinate oxygen between two carbons, and excludes the ester
    # case, where the oxygen belongs to the acid group and not to an ether.
    {'from': '[OD2;!$(O[CX3]=[OX1])]([#6])[#6]', 'from_name': 'ether oxygen',
     'to': ['S', 'C', '[NH]', 'C(F)(F)'],
     'to_names': ['thioether', 'methylene', 'secondary amine',
                  'difluoromethylene'],
     'why': 'The classical isostere series. Difluoromethylene is the useful '
            'modern one: close to an ether in size and polarity, and inert to '
            'the oxidative metabolism that cleaves the ether.',
     'cite': 'Meanwell, J. Med. Chem. 2018, 61, 5822'},
    {'from': 'C(F)(F)F', 'from_name': 'trifluoromethyl',
     'to': ['C#N', 'Cl', 'S(=O)(=O)C', 'C(F)(F)'],
     'to_names': ['nitrile', 'chlorine', 'methylsulfone', 'difluoromethyl'],
     'why': 'Often used to block a metabolically soft methyl. When CF3 costs '
            'too much lipophilicity, a nitrile keeps the electron withdrawal '
            'at far lower logP.',
     'cite': 'Meanwell, J. Med. Chem. 2018, 61, 5822'},
    {'from': '[N+](=O)[O-]', 'from_name': 'nitro group',
     'to': ['C#N', 'S(=O)(=O)C', 'C(F)(F)F', 'Cl'],
     'to_names': ['nitrile', 'methylsulfone', 'trifluoromethyl', 'chlorine'],
     'why': 'Aromatic nitro groups are a structural alert: they are reduced to '
            'reactive nitroso and hydroxylamine species and are a recurring '
            'source of mutagenicity. Replacing one is usually not optional.',
     'cite': 'Brenk et al., ChemMedChem 2008, 3, 435'},
]


def bioisosteres(smiles):
    """Which curated replacements apply to this molecule, and why.

    Matching is by SMARTS against the actual structure, so a suggestion only
    appears when the group is genuinely present. Nothing here is a prediction:
    it is a table of swaps that are well attested in the literature, with the
    reasoning and the citation attached, filtered to the ones relevant to what
    you drew.

    Each replacement changes the molecule. Whether it keeps the activity is an
    experiment, and `matched-pairs` is the tool for seeing what one actually
    did to properties in a real reference set.
    """
    mol = _mol(smiles)
    hits = []
    for entry in ISOSTERES:
        patt = Chem.MolFromSmarts(entry['from'])
        if patt is None:
            continue
        matches = mol.GetSubstructMatches(patt)
        if not matches:
            continue
        hits.append({
            'group': entry['from_name'],
            'smarts': entry['from'],
            'occurrences': len(matches),
            'atom_indices': [list(m) for m in matches[:8]],
            'replacements': [
                {'smiles': smi, 'name': name}
                for smi, name in zip(entry['to'], entry['to_names'])
            ],
            'why': entry['why'],
            'citation': entry['cite'],
        })
    return {
        'smiles': Chem.MolToSmiles(mol),
        'groups_found': len(hits),
        'suggestions': hits,
        'method': 'SMARTS match against a curated table of literature '
                  'bioisosteres',
        'basis': ('A citation-backed table, not a model: a replacement appears '
                  'only when its group is present in the structure you gave. '
                  'Whether a swap preserves activity is an experiment. For what '
                  'a single change did to properties in a real set, use '
                  'matched-pairs.'),
        'no_hits_note': (None if hits else
                         'None of the curated groups appear in this molecule. '
                         'The table covers carboxylic acids, amides, ethers, '
                         'benzene rings, trifluoromethyl and nitro groups.'),
    }
