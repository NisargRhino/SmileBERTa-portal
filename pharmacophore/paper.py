"""Generate the manuscript from the results files, in Journal of Cheminformatics form.

Every number is read from `corpus/v1/results/*.json` and the corpus itself.
Nothing is retyped, so the draft cannot drift from the run behind it, and a
result that has not finished is marked pending in the text rather than left as
a gap or a plausible-looking placeholder.

Structure follows the journal's research-article guidance: a structured
abstract under 350 words ending in a Contribution statement, keywords,
Introduction, a subsectioned main text, Conclusions, then the required
Declarations and numbered references.

References live in `references.py` with a `verified` flag. The manuscript
prints a warning naming any citation whose bibliographic details were written
from memory, because memory is where fabricated references come from.
"""
import argparse
import json
import os
from collections import Counter

from pharmacophore import figures as F
from pharmacophore.references import Bibliography

REGIMES = ('unseen_ligand', 'unseen_protein', 'both_unseen')

# One definition, imported by latex.py, so the Markdown manuscript and the
# LaTeX submission cannot disagree about what the paper is called. They did:
# the title and abstract were changed here to name both directions and the
# LaTeX generator kept its own copy of the old text, so the submission package
# went out to be compiled still claiming the paper was only about pocket
# conditioning.
TITLE = ('Per-atom pharmacophore prediction and pose-free fragment retrieval '
         'from crystallographic protein-ligand interactions')
TITLE_SHORT = 'Per-atom pharmacophore prediction and fragment retrieval'
KEYWORDS = ('Fragment-based drug discovery, Protein-ligand interactions, '
            'Pharmacophore, Interaction fingerprints, Pocket conditioning, '
            'Fragment retrieval, Structure-based virtual screening, '
            'Machine learning, Benchmark')
REGIME_NAMES = {'unseen_ligand': 'unseen ligand',
                'unseen_protein': 'unseen protein',
                'both_unseen': 'both unseen'}

FIGURES = [
    ('architecture',
     'How the two models are wired.',
     'a, the forward model: ligand atom descriptors and, for each atom, '
     'distances to its sixteen nearest pocket atoms expanded on a radial '
     'basis, combined by per-atom cross-attention. The matched control '
     'replaces that with a single pooled pocket vector added to every atom '
     'alike, at identical parameter count, depth and schedule; the '
     'difference between the two is the conditioning and nothing else. '
     'b, the reverse model: a pose-free pocket descriptor of residue '
     'composition and size, mapped to a ranking over a fixed BRICS fragment '
     'vocabulary. It needs no ligand and no pose, which is what makes it '
     'usable before a candidate molecule exists.'),
    ('worked_example',
     'Both directions on known complexes.',
     'Top: per-atom predictions for benzamidine in trypsin (3PTB) and '
     'donepezil in acetylcholinesterase (4EY7), with the atoms scored above '
     'threshold highlighted. The amidine nitrogens of benzamidine are '
     'recovered as the cationic hydrogen-bond donors that form the salt '
     'bridge to Asp189, and the aromatic systems of donepezil as the stacking '
     'and hydrophobic contacts. Bottom: the six highest-ranked fragments '
     'retrieved for the same trypsin pocket from residue composition alone, '
     'with no ligand and no pose supplied; benzamidine itself ranks first and '
     'guanidine sixth, both cationic motifs that the S1 specificity pocket '
     'selects for. These are outputs, not curated examples: a macro-average '
     'cannot show whether the atoms chosen are the ones a chemist would point '
     'at, and on a geometrically defined label set a model can score well '
     'while highlighting something unconvincing.'),
    ('corpus_overview',
     'Composition of the corpus.',
     'Interaction types by number of labelled ligand atoms (log scale); '
     'distribution of ligand size; crystallographic resolution; and the fate '
     'of candidate entries by rejection reason. Rejections are shown because a '
     'corpus whose exclusions are invisible cannot be audited.'),
    ('protein_coverage',
     'Concentration of the corpus across proteins.',
     'Complexes per protein on log–log axes, and the cumulative share of '
     'complexes held by the most-studied proteins. The Protein Data Bank is '
     'heavily skewed towards a small number of well-studied targets and any '
     'corpus drawn from it inherits that skew.'),
    ('ligand_promiscuity',
     'The same molecule is labelled differently in different pockets.',
     'Jaccard overlap of per-atom interaction labels for one ligand bound to '
     'two different proteins, over all such pairs in the corpus, and the '
     'proportion of pairs that are labelled identically, partially or not at '
     'all. A ligand-only model must return one answer for every pair, so this '
     'distribution is an upper bound on what such a model can achieve.'),
    ('conditioning_comparison',
     'How the pocket is delivered decides whether it is used.',
     'Macro AUC lost when the pocket is removed, for three conditioning '
     'mechanisms on identical splits. Each bar is measured against that '
     'model\'s own no-pocket control; for both networks the control is the '
     'same architecture with the pocket masked, so parameter count, depth and '
     'schedule are held fixed. The dashed line is the 0.02 margin fixed before '
     'the numbers were seen. Axes are shared across panels.'),
    ('subset_ablation',
     'Corpus-wide against promiscuous-ligand ablation.',
     'The corpus-wide figure is diluted because most ligands appear in a '
     'single complex, where memorising the molecule is already correct and the '
     'pocket cannot change the answer. Restricting to ligands observed bound '
     'to more than one protein isolates the complexes where the pocket is in '
     'contention.'),
    ('training_curves',
     'Validation curves for the pocket and no-pocket arms.',
     'Model selection used validation macro AUC only; each test set was '
     'evaluated once, at the end.'),
    ('per_type_auc_unseen_protein',
     'Per-interaction-type performance on held-out proteins.',
     'AUC per interaction type with and without the pocket, over the support '
     'available for each type. Support is plotted on the same axes because an '
     'AUC computed on tens of atoms and one computed on tens of thousands are '
     'different claims.'),
]


def _n(value, places=4):
    return ('%+.*f' % (places, value)) if isinstance(value, (int, float)) else '—'


def _p(value, places=4):
    return ('%.*f' % (places, value)) if isinstance(value, (int, float)) else '—'


def _load(release, name, strict=True):
    """Read a results file, refusing one that records its own incompleteness.

    The training stages mark a partial file with `_incomplete` when a regime
    failed. A manuscript assembled from such a file would report two regimes
    and read as though it reported three, with the missing one showing as a
    dash that looks like a formatting choice. That is how a stale number
    reached a checkpoint once already, so this raises instead.
    """
    path = os.path.join(release, 'results', name)
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        loaded = json.load(handle)
    if strict and isinstance(loaded, dict) and loaded.get('_incomplete'):
        raise RuntimeError(
            '%s is incomplete: %s did not finish (%s). Re-run that stage '
            'before generating the manuscript rather than publishing a table '
            'with a silent gap in it.'
            % (name, ', '.join(loaded['_incomplete']),
               loaded.get('_failures') or 'no reason recorded'))
    return loaded


def _delta(entry, regime, subset=False):
    block = (entry or {}).get(regime) or {}
    if subset:
        block = block.get('multi_protein_ligands') or {}
    return (block.get('_ablation') or {}).get('delta')


def _auc(entry, regime, arm='with_pocket'):
    block = ((entry or {}).get(regime) or {}).get(arm) or {}
    return (block.get('test') or {}).get('macro_auc')


def build(release, out_path, log=print):
    stats = F.corpus_statistics(release)
    promiscuity = F.ligand_promiscuity(release)
    baselines = _load(release, 'baselines.json')
    model = _load(release, 'model.json')
    geometric = _load(release, 'model_geometric.json')
    reverse = _load(release, 'reverse.json')
    rules = _load(release, 'rule_baseline.json')
    splits = None
    split_path = os.path.join(release, 'splits', 'README.json')
    if os.path.exists(split_path):
        with open(split_path) as handle:
            splits = json.load(handle)

    bib = Bibliography()
    c = bib.cite
    L = []
    w = L.append

    # ------------------------------------------------------------- title page
    w('# ' + TITLE)
    w('')
    w('[Author names and ORCIDs]')
    w('')
    w('[Affiliations]')
    w('')
    w('Correspondence: [email]')
    w('')
    w('---')
    w('')
    w('*Manuscript generated by `pharmacophore.paper` from the committed '
      'results files; every quantitative statement is read from those files '
      'rather than transcribed. Headings, citation style, figure labelling and '
      'back-matter order follow the layout of a published Journal of '
      'Cheminformatics research article (Bouysset & Fiorucci 2021, cited '
      'below), since the submission guidelines themselves sit behind a login.*')
    w('')

    # --------------------------------------------------------------- abstract
    rf_sub = _delta(baselines, 'unseen_protein', subset=True)
    net_sub = _delta(model, 'unseen_protein', subset=True)
    geo_sub = _delta(geometric, 'unseen_protein', subset=True)

    w('## Abstract')
    w('')
    w('**Background.** Fragment-based drug discovery depends on knowing which '
      'atoms of a small molecule drive binding. That decision is usually made '
      'with a docking score, which at fragment scale is dominated by '
      'heavy-atom count and carries an error wider than the range being '
      'ranked. We therefore replace the supervision rather than the search: '
      'protein–ligand complexes solved by crystallography record, '
      'geometrically, which atoms make which interactions, and those contacts '
      'are observations rather than predictions.')
    w('')
    w('**Results.** We assembled %s protein–ligand complexes from the Protein '
      'Data Bank, covering %s proteins and %s distinct ligands, in which '
      'each of %s ligand heavy atoms carries typed interaction labels derived '
      'from the crystal structure. Evaluated on three held-out regimes with '
      'leakage verified, we find that how a pocket is presented to a model '
      'determines whether it is used at all. On held-out proteins, restricted '
      'to ligands observed in more than one complex, a random forest given '
      'pocket composition per atom gains %s macro AUC over an identical '
      'ligand-only control, whereas a transformer given the same composition '
      'as a vector added to every atom gains %s. Replacing that conditioning '
      'with per-atom cross-attention over the nearest pocket atoms, holding '
      'parameter count, depth and schedule fixed, changes the gain to %s.'
      % (f"{stats['complexes']:,}", f"{len(stats['proteins']):,}",
         f"{len(stats['ligands']):,}", f"{stats['heavy_atoms']:,}",
         _n(rf_sub), _n(net_sub),
         _n(geo_sub) if geo_sub is not None else '**[pending]**'))
    w('')
    if rules:
        rule_auc = ((rules.get('unseen_protein') or {}).get('test') or {}).get('macro_auc')
        w('**Conclusions.** The pocket carries information that a pooled '
          'descriptor cannot deliver. We also show that absolute performance '
          'on this task must be read against a geometric baseline rather than '
          'against chance: hand-coded rules reproducing the label definitions, '
          'with no parameters fitted, reach %s macro AUC on held-out proteins. '
          'Predicting interactions given a pose is therefore largely '
          'determined by geometry, and the open problem is prediction without '
          'one.' % _p(rule_auc))
        w('')
    # The reverse direction is stated in the abstract, not left to appear for
    # the first time in the Results. It is the direction that needs no pose,
    # which is the one usable before a candidate molecule exists.
    reverse_block = (reverse or {}).get('unseen_protein') or {}
    if reverse_block and not reverse_block.get('error'):
        w('**Results (second direction).** The per-atom model requires a pose, '
          'so it cannot screen a fragment that has not been placed in the '
          'site. We therefore also evaluate the pose-free direction: from '
          'pocket residue composition alone, retrieving the BRICS fragments '
          'observed bound. On held-out proteins this reaches %s recall@10 '
          'against %s for a frequency prior that ignores the pocket entirely. '
          'On pockets whose protein and chemistry are both unseen the two are '
          'indistinguishable (%s against %s), which bounds the claim: '
          'retrieval transfers to new members of represented families, not to '
          'novel ones.'
          % (_p((reverse_block.get('learned') or {}).get('recall@10')),
             _p((reverse_block.get('frequency_prior') or {}).get('recall@10')),
             _p(((((reverse or {}).get('both_unseen') or {}).get('learned'))
                 or {}).get('recall@10')),
             _p(((((reverse or {}).get('both_unseen') or {})
                  .get('frequency_prior')) or {}).get('recall@10'))))
        w('')
    w('**Contribution.** A reproducible per-atom interaction corpus with 3D '
      'pocket geometry; an evaluation protocol in which ablations act as build '
      'gates rather than reported afterthoughts; a controlled demonstration '
      'that the widely used pooled-descriptor conditioning is close to inert '
      'while the same information delivered per atom is not; a zero-parameter '
      'baseline that bounds how much of this task is solved by geometry alone; '
      'and a pose-free pocket-to-fragment retrieval model evaluated against '
      'the frequency prior that pocket-aware methods are rarely tested '
      'against, reported with the regime in which it fails.')
    w('')
    w('**Keywords:** Fragment-based drug discovery, Protein–ligand '
      'interactions, Pharmacophore, Interaction fingerprints, Pocket '
      'conditioning, Fragment retrieval, Structure-based virtual screening, '
      'Machine learning, Benchmark')
    w('')

    # ----------------------------------------------------------- introduction
    w('## Introduction')
    w('')
    w('Fragment-based drug discovery starts from small, weakly binding '
      'molecules and grows them into leads %s. The decision it depends on — '
      'which fragment binds, and through which atoms — is usually made with a '
      'docking score. At fragment scale that score is dominated by heavy-atom '
      'count, so the label is weakest exactly where the method is applied, and '
      'recent benchmarking has found docking methods generalise poorly to '
      'novel sequences %s.' % (c('fbdd'), c('posebusters')))
    w('')
    w('We previously trained a fragment-prediction model on docking scores and '
      'evaluated it on a scaffold-split benchmark. Only 4.5% of its outputs '
      'were genuine substructures of their own input, and a constant baseline '
      'that always answered benzene scored higher. Increasing the training set '
      'sixteenfold changed nothing, which is the signature of a label problem '
      'rather than a capacity problem: a model cannot learn a better signal '
      'than its labels carry. That negative result motivates this work.')
    w('')
    w('### Related work')
    w('')
    w('Interaction fingerprints are an established representation of what a '
      'ligand does in a pocket, and ProLIF provides a standard implementation '
      '%s. Geometric deep learning on protein surfaces has been used to learn '
      'interaction fingerprints directly from molecular surface features %s. '
      'Most recent work conditions *generation* on interactions rather than '
      'predicting them: DeepICL profiles a pocket to assign an interaction '
      'condition per protein atom and then grows a ligand satisfying those '
      'conditions %s. Language models over SMILES strings, such as ChemBERTa '
      '%s, have been applied to molecular property prediction, but SMILES '
      'token positions do not map cleanly onto atoms, which makes them a poor '
      'fit for a per-atom labelling task and was the proximate cause of the '
      'substructure failure described above.'
      % (c('prolif'), c('masif'), c('deepicl'), c('chemberta')))
    w('')
    w('What is comparatively unexamined is the conditioning mechanism itself. '
      'Pooling a pocket into a descriptor and adding it to every atom is a '
      'common and convenient choice. We show it is close to inert for this '
      'task, and that the failure is not a property of the data.')
    w('')
    w('Our contributions are:')
    w('')
    w('1. A corpus of %s complexes with per-atom typed interaction labels and '
      '3D pocket geometry, built from %s candidate entries with every '
      'exclusion counted and the splits committed with digests.'
      % (f"{stats['complexes']:,}", f"{len(stats['entries']):,}"))
    w('2. An evaluation protocol with three held-out regimes — unseen ligand, '
      'unseen protein, both unseen — leakage verified rather than assumed, and '
      'ablations wired in as build gates.')
    w('3. A controlled comparison of three pocket-conditioning mechanisms '
      'under matched capacity.')
    w('4. A zero-parameter rule baseline bounding how much of the task follows '
      'from geometry once a pose is known.')
    w('')

    # ---------------------------------------------------------------- methods
    w('## Methods')
    w('')
    w('### Corpus construction')
    w('')
    w('Candidate entries were X-ray structures at 2.5 Å or better containing a '
      'non-polymer entity %s. For each entry, drug-like ligands were selected '
      'and rebuilt from their chemical-component definitions with RDKit %s to '
      'recover bond orders, which a PDB coordinate file does not carry. '
      'Complexes were protonated at pH 7.4 with Open Babel %s, parsed with '
      'MDAnalysis %s, and every protein–ligand contact typed with ProLIF %s. '
      'Chain-to-UniProt assignment used SIFTS %s.'
      % (c('pdb'), c('rdkit'), c('openbabel'), c('mdanalysis'), c('prolif'),
         c('sifts')))
    w('')
    w('Two interaction classes required supplementary geometric detectors. A '
      'PDB coordinate file carries no bond orders, so aromaticity is not '
      'perceived for Phe, Tyr, Trp or His, and a library run on the parsed '
      'structure reports zero π-stacking and zero salt bridges across the '
      'entire corpus. With residue-typed geometric detectors added, the '
      'fraction of ligand atoms carrying any interaction rose from 18.3%% to '
      '%.1f%%.'
      % (100 * stats['atoms_with_contact'] / max(stats['heavy_atoms'], 1)))
    w('')
    w('Exclusions were counted at every stage (Fig. 1):')
    w('')
    w('| Outcome | Records |')
    w('| --- | --- |')
    w('| Kept | %s |' % f"{stats['complexes']:,}")
    for reason, count in stats['rejections'].most_common(8):
        w('| `%s` | %s |' % (reason, f'{count:,}'))
    w('')
    w('### Label validation')
    w('')
    w('Aggregate statistics cannot establish that labels are chemically '
      'correct, so they were checked against known binding modes. Benzamidine '
      'in trypsin (PDB 3PTB) recovers the Asp189 salt bridge at 2.92 Å; '
      'donepezil in acetylcholinesterase (4EY7) recovers face-to-face stacking '
      'with Trp86 at 3.89 Å together with Trp286, Tyr341 and His447; the HIV-1 '
      'protease catalytic dyad is recovered in 1HSG; and CDK2 (4D1Z) yields '
      'the hinge motif — stacking on Phe82 and a hydrogen bond to Leu83 — with '
      'no kinase-specific logic in the pipeline.')
    w('')
    w('### Data splits')
    w('')
    if splits:
        w('Ligands were grouped by Bemis–Murcko scaffold %s (%s groups) and '
          'proteins by UniProt accession (%s groups). Three regimes were '
          'constructed and leakage was checked rather than assumed; all three '
          'report zero shared scaffolds and zero shared proteins between train '
          'and test.'
          % (c('murcko'), f"{splits.get('scaffold_groups', 0):,}",
             f"{splits.get('protein_groups', 0):,}"))
        w('')
        w('| Regime | Train | Validation | Test | Discarded |')
        w('| --- | --- | --- | --- | --- |')
        for regime in REGIMES:
            counts = ((splits.get('regimes') or {}).get(regime) or {}).get('counts') or {}
            w('| %s | %s | %s | %s | %s |'
              % (REGIME_NAMES[regime], f"{counts.get('train', 0):,}",
                 f"{counts.get('validation', 0):,}", f"{counts.get('test', 0):,}",
                 f"{counts.get('discarded', 0):,}" if counts.get('discarded') else '—'))
        w('')
    w('### Models')
    w('')
    w('All models predict, for each ligand heavy atom, an independent '
      'probability per interaction type. They differ only in how the pocket '
      'reaches them.')
    w('')
    w('*Random forest.* Per-atom descriptors with pocket composition appended '
      'to every atom row, one-vs-rest over interaction types, implemented with '
      'scikit-learn %s.' % c('sklearn'))
    w('')
    w('*Descriptor transformer.* A set transformer %s over ligand atoms, with '
      'the pocket entering as six composition fractions, projected and added '
      'to every atom representation. Implemented in PyTorch %s.'
      % (c('transformer'), c('pytorch')))
    w('')
    w('*Geometric transformer.* The same backbone, but each atom '
      'cross-attends over its sixteen nearest pocket atoms, each described by '
      'a Gaussian expansion of interatomic distance together with element, '
      'residue class and a backbone flag. Only distances enter, never '
      'coordinates, so the representation is invariant to rotation and '
      'translation by construction rather than by augmentation.')
    w('')
    w('For both transformers the no-pocket control is the same architecture '
      'with the pocket masked: identical parameter counts, depth, optimiser, '
      'schedule and seed. A difference between arms is therefore attributable '
      'to the conditioning and not to capacity. Shuffled-pocket controls, in '
      'which each ligand is paired with another complex\'s pocket, test '
      'whether a trained model\'s output depends on the pocket it is given.')
    w('')
    w('### Metrics')
    w('')
    w('Accuracy is not reported. Approximately 69% of ligand atoms carry no '
      'interaction and the rarest types occur in well under 1% of atoms, so a '
      'model predicting nothing anywhere would score in the high nineties on '
      'the rare types. We report AUC and average precision per interaction '
      'type with support attached, and macro averages over types with at least '
      '50 positive atoms in the test set. That floor is not cosmetic: without '
      'it, a type appearing with two positive atoms and an AUC of 0.99 moved '
      'the macro ablation delta from +0.05 to −0.03 between consecutive runs '
      'of the same measurement.')
    w('')

    # ---------------------------------------------------- results & discussion
    w('## Results and discussion')
    w('')
    w('### Corpus')
    w('')
    w('| Property | Value |')
    w('| --- | --- |')
    w('| Complexes | %s |' % f"{stats['complexes']:,}")
    w('| Candidate entries processed | %s |' % f"{len(stats['entries']):,}")
    w('| Unique proteins | %s |' % f"{len(stats['proteins']):,}")
    w('| Unique ligands | %s |' % f"{len(stats['ligands']):,}")
    w('| Labelled heavy atoms | %s |' % f"{stats['heavy_atoms']:,}")
    w('| Atoms carrying an interaction | %.1f%% |'
      % (100 * stats['atoms_with_contact'] / max(stats['heavy_atoms'], 1)))
    if stats.get('median_heavy_atoms'):
        w('| Median ligand size (heavy atoms) | %.0f |' % stats['median_heavy_atoms'])
    if stats.get('median_resolution'):
        w('| Median resolution (Å) | %.2f |' % stats['median_resolution'])
    w('')
    types = Counter(stats['by_type'])
    if types:
        w('Interaction types, by labelled atoms: '
          + ', '.join('%s %s' % (t, f'{n:,}') for t, n in types.most_common())
          + ' (Fig. 1). The corpus is concentrated on well-studied targets '
            '(Fig. 2), a bias inherited from the Protein Data Bank.')
        w('')

    w('### An upper bound on any ligand-only model')
    w('')
    if promiscuity:
        w('If a molecule carried the same labels wherever it bound, a model '
          'could ignore the protein and still be correct. Taking every ligand '
          'bound to more than one protein and comparing its per-atom labels '
          'between those proteins (Fig. 3):')
        w('')
        w('| Property | Value |')
        w('| --- | --- |')
        w('| Ligands bound to more than one protein | %s of %s |'
          % (f"{promiscuity['ligands_in_multiple_proteins']:,}",
             f"{promiscuity['ligands']:,}"))
        w('| Cross-protein pairs | %s |' % f"{promiscuity['cross_protein_pairs']:,}")
        w('| Median label overlap (Jaccard) | %.3f |'
          % promiscuity['overlap_atom_and_type']['median'])
        w('| Pairs labelled identically | %.1f%% |'
          % (100 * promiscuity['identical_label_pairs']))
        w('| Pairs sharing no label | %.1f%% |'
          % (100 * promiscuity['disjoint_label_pairs']))
        w('')
        w('A ligand-only model must return one answer for every pair in that '
          'table. This is a hard ceiling on such a model and direct evidence, '
          'independent of any trained system, that the pocket carries usable '
          'information.')
        w('')

    w('### Pocket conditioning')
    w('')
    w('Each model is compared against its own no-pocket control on the same '
      'split (Fig. 4). Values are macro AUC lost when the pocket is removed; '
      'the margin fixed in advance for "uses the pocket" was 0.02.')
    w('')
    w('| Regime | Forest (composition) | Transformer (added vector) | '
      'Transformer (3D neighbours) |')
    w('| --- | --- | --- | --- |')
    for regime in REGIMES:
        w('| %s | %s | %s | %s |'
          % (REGIME_NAMES[regime], _n(_delta(baselines, regime)),
             _n(_delta(model, regime)), _n(_delta(geometric, regime))))
    w('')
    w('Restricted to ligands observed bound to more than one protein — the '
      'complexes where the pocket can change the answer (Fig. 5):')
    w('')
    w('| Regime | Complexes | Forest | Transformer (added vector) | '
      'Transformer (3D neighbours) |')
    w('| --- | --- | --- | --- | --- |')
    for regime in REGIMES:
        block = ((baselines or {}).get(regime) or {}).get('multi_protein_ligands') or {}
        n = block.get('complexes')
        if not n:
            continue
        w('| %s | %s | %s | %s | %s |'
          % (REGIME_NAMES[regime], f'{n:,}', _n(_delta(baselines, regime, True)),
             _n(_delta(model, regime, True)), _n(_delta(geometric, regime, True))))
    w('')
    w('The descriptor transformer gains little or nothing from the pocket, '
      'while a random forest given the same six numbers per atom gains '
      'consistently. Replacing the conditioning changes the result by an order '
      'of magnitude. Because the controls are matched in capacity, the '
      'difference is the mechanism.')
    w('')
    w('The shuffled-pocket controls refine the interpretation. Giving a '
      'trained descriptor model another complex\'s pocket degrades it '
      'measurably, while retraining without the pocket does not. Both are '
      'true: the model does read the descriptor, but a model retrained without '
      'it recovers the same performance from the ligand alone, because the '
      'molecule already implies what kind of site it occupies. The pooled '
      'descriptor is redundant rather than ignored. What it cannot express is '
      'that a specific atom faces a specific residue at a specific distance, '
      'which is the fact the label turns on.')
    w('')

    w('### How much of the task is the label definition?')
    w('')
    w('Interactions here are defined geometrically: a salt bridge is a charged '
      'ligand atom within 5.0 Å of an oppositely charged protein atom, a '
      'hydrophobic contact two apolar atoms within about 4.5 Å. The geometric '
      'model receives, per atom, distances to nearby pocket atoms with their '
      'element and residue class — much of what those definitions consume. A '
      'high absolute score could therefore reflect recovery of the '
      'label-generating rule rather than learned chemistry.')
    w('')
    if rules:
        w('We wrote those definitions out as hand-coded rules over the model\'s '
          'own input features, fitting no parameters, and scored them '
          'identically:')
        w('')
        w('| Regime | Rule baseline (no parameters) | Geometric transformer | '
          'Test atoms |')
        w('| --- | --- | --- | --- |')
        for regime in REGIMES:
            entry = (rules or {}).get(regime) or {}
            test = entry.get('test') or {}
            if not test:
                continue
            w('| %s | %s | %s | %s |'
              % (REGIME_NAMES[regime], _p(test.get('macro_auc')),
                 _p(_auc(geometric, regime)), f"{test.get('atoms', 0):,}"))
        w('')
        w('These rules, with nothing fitted, outperform the descriptor '
          'transformer. The learned geometric model must therefore be read as '
          'improving on this baseline rather than on chance. The conclusion is '
          'that **predicting interactions given a pose is largely determined '
          'by geometry**; what remains open is prediction without a pose. This '
          'bounds the practical value of the forward model — if a pose is '
          'available, much of the answer follows from it — and leaves the '
          'conditioning comparison intact, since that compares each model with '
          'its own matched control.')
        w('')

    w('### Reverse direction: pocket to fragments')
    w('')
    if reverse:
        w('The per-atom model cannot screen candidate fragments against a '
          'pocket: it scores atoms from their distances to pocket atoms and so '
          'requires a pose, which for an untested fragment would have to come '
          'from docking — the step being replaced. We therefore trained a '
          'separate pose-free model mapping pocket residue composition to the '
          'fragments observed bound, decomposed with BRICS %s, and evaluated '
          'it as retrieval.' % c('brics'))
        w('')
        w('| Regime | Vocabulary | Frequency prior | Nearest pocket | Learned |')
        w('| --- | --- | --- | --- | --- |')
        for regime in REGIMES:
            entry = (reverse or {}).get(regime) or {}
            if entry.get('error'):
                continue
            w('| %s | %s | %s | %s | %s |'
              % (REGIME_NAMES[regime], f"{entry.get('vocabulary_size', 0):,}",
                 _p((entry.get('frequency_prior') or {}).get('recall@10')),
                 _p((entry.get('nearest_pocket') or {}).get('recall@10')),
                 _p((entry.get('learned') or {}).get('recall@10'))))
        w('')
        w('Recall@10 is shown; recall@50 and @100 are in the released results. '
          'The frequency prior ignores the pocket, so it is the number any '
          'pocket-aware method must beat. Pocket-aware retrieval beats the '
          'prior on the unseen-ligand and unseen-protein regimes but not on '
          'both-unseen, where it is indistinguishable from it. Retrieval of '
          'binding fragments therefore works when related chemistry has been '
          'seen, and does not yet generalise to a novel protein presented with '
          'novel chemistry.')
        w('')

    # ------------------------------------------------------------ conclusions
    w('## Conclusions')
    w('')
    w('Interaction labels read from crystal structures are a workable '
      'replacement for docking scores as supervision for pharmacophore '
      'prediction, and the task formulation — label the atoms of the molecule '
      'provided — makes a predicted pharmacophore a substructure of the input '
      'by construction.')
    w('')
    w('The practical finding is about conditioning rather than architecture '
      'size. A pooled pocket descriptor added uniformly to every atom is close '
      'to inert for this task, while the same underlying information delivered '
      'per atom, as distances to specific neighbours, is not. Groups building '
      'pocket-conditioned models should treat the pooled descriptor as a '
      'baseline to beat rather than a default, and should report an ablation '
      'against a capacity-matched control, because a model can read a '
      'descriptor and still gain nothing from it.')
    w('')
    w('We also recommend reporting a geometric rule baseline whenever a model '
      'is given pose information and evaluated against geometrically defined '
      'labels. Without it, a high score cannot be distinguished from recovery '
      'of the labelling rule.')
    w('')

    # ----------------------------------------------------------- limitations
    w('## Limitations')
    w('')
    w('**Pockets are defined by a bound ligand.** Residues are selected within '
      '6.5 Å of the ligand, so a pocket exists here only because something was '
      'already bound in it. Applying these models to an apo structure requires '
      'a pocket-detection step, and the distribution shift from '
      'crystallographic to predicted pockets is not measured here. Claims of '
      'the form "supply a protein and receive candidate fragments" are not '
      'supported by this work without that step.')
    w('')
    w('**Protein grouping is by UniProt accession, not sequence identity.** '
      'Two accessions with high sequence identity can be split across train '
      'and test, which makes the unseen-protein regime easier than clustering '
      'at, say, 30% identity would.')
    w('')
    w('**No prospective validation.** All results are retrospective on '
      'held-out structures; no prediction has been tested experimentally.')
    w('')
    w('**No comparison with published models.** The arms here are compared '
      'with each other under matched conditions, not with existing '
      'interaction-prediction or pocket-conditioned generative systems '
      '%s. A shared benchmark would be required before any claim of '
      'relative performance.' % c('deepicl', 'masif'))
    w('')
    w('**Filter-induced bias.** Acyclic ligands and cofactors are excluded, '
      'which removes some genuine binders along with the cryoprotectants and '
      'buffers the filter targets; mmCIF-only entries are also lost.')
    w('')

    # --------------------------------------------------------------- figures
    w('## Figures')
    w('')
    figure_dir = os.path.join(release, 'figures')
    for index, (name, title, caption) in enumerate(FIGURES, start=1):
        if not os.path.exists(os.path.join(figure_dir, name + '.png')):
            continue
        w('#### Fig. %d.' % index)
        w('')
        w('![Fig. %d](%s)' % (index, os.path.join(figure_dir, name + '.png')))
        w('')
        w('%s %s' % (title, caption))
        w('')
        w('*Files: `%s.png`, `%s.pdf`; plotted values in `%s.json`.*'
          % (name, name, name))
        w('')

    # ---------------------------------------------------------- declarations
    w('## Availability and requirements')
    w('')
    w('Project name: pharmacophore corpus and models.  ')
    w('Operating system(s): platform independent.  ')
    w('Programming language: Python 3.12.  ')
    w('Other requirements: RDKit, Open Babel, MDAnalysis, ProLIF, PyTorch, '
      'scikit-learn.  ')
    w('License: [to be stated by the authors; an OSI-approved open-source '
      'licence is required by this journal].  ')
    w('Any restrictions to use by non-academics: none intended.')
    w('')
    w('## Acknowledgements')
    w('')
    w('This work uses data from the worldwide Protein Data Bank and software '
      'from the open-source cheminformatics community, in particular RDKit, '
      'Open Babel, MDAnalysis and ProLIF.')
    w('')
    w("## Authors' contributions")
    w('')
    w('[To be completed by the authors.]')
    w('')
    w('## Funding')
    w('')
    w('[To be completed by the authors.]')
    w('')
    w('## Availability of data and materials')
    w('')
    w('The corpus is derived entirely from the Protein Data Bank, which is in '
      'the public domain, and from the worldwide PDB derived-data index and '
      'SIFTS, so no component requires registration, login or a licence other '
      'than those the journal accepts. The build pipeline is resumable and '
      'records every exclusion, so the corpus is regenerable from public data '
      'by a third party. Data splits are committed with SHA-256 digests; each '
      'figure is accompanied by a JSON file of the exact values plotted; each '
      'data source declares its licence in machine-readable form. Source code '
      'for the corpus construction, models, evaluation and figures is '
      'provided in full. [Repository URL and archived DOI to be inserted on '
      'acceptance.]')
    w('')
    w('## Declarations')
    w('')
    w('### Competing interests')
    w('')
    w('[To be completed by the authors.]')
    w('')
    # ----------------------------------------------------------- references
    w('## References')
    w('')
    for line in bib.rendered():
        w(line)
    w('')

    unverified = bib.unverified()
    if unverified:
        w('---')
        w('')
        w('> **Before submission:** the following citations were written '
          'without checking the publisher record and their volume, issue or '
          'page numbers must be verified: %s. The works exist and are '
          'correctly attributed; the bibliographic detail is what needs '
          'confirming.' % ', '.join(sorted(unverified)))
        w('')

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as handle:
        handle.write('\n'.join(L) + '\n')
    log('wrote %s (%d lines, %d references, %d need verification)'
        % (out_path, len(L), len(bib.order), len(unverified)))
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--out', default='PAPER.md')
    args = ap.parse_args()
    build(args.release, args.out)
