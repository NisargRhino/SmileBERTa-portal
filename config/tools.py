"""The tool registry: one source of truth for what SmileBERTa offers.

Before this existed the same facts lived in three places. `core.js` held the
titles and the nav order, `home.js` held the badge and the long description
keyed by href, and the homepage headline had the count typed into it by hand.
They drifted, which is how the site came to advertise eight tools while
offering nine.

Everything that names a tool now reads from here: the nav dropdown, the footer,
the toolkit grid, the homepage headline and count, the pricing table and the
agent's capability list.

The frontend is a static site with no build step, so it cannot import Python.
`scripts/sync_registry.py` writes this list into `frontend/assets/js/core.js`
between generated markers, and `tests/test_registry.py` fails if the two ever
disagree. Edit this file, then run the generator.

Fields
------
id           stable identifier, never shown to a visitor
name         what the tool is called, in sentence case
slug         the route, relative to the site root
category     one of CATEGORIES, for the Phase 7 filters
tags         free-text, for search; the first tag is the card badge
badge_colour the badge's colour class on the homepage card
short        one line, used in the nav and the footer
long         a paragraph, used on the homepage card
tier         lowest tier that may use it: free, researcher or lab
cost_class   what a run costs us: free, docking or bert
icon         a key in core.js's icon set
bert_tool    the agent's tool name, or None if the agent cannot drive it
enabled      shipped and reachable; a False entry stays out of every surface
"""

# Phase 7.3's filter set. Kept here so a new tool cannot invent a category.
CATEGORIES = ['predict', 'dock', 'build', 'analyze', 'search', 'prepare']

TIERS = ['free', 'researcher', 'lab']

# What a single run costs to serve. Phase 4 prices these; the registry only
# classifies them, so no number lives in this file.
COST_CLASSES = ['free', 'docking', 'bert']


TOOLS = [
    {
        'id': 'pharmacophore',
        'name': 'Pharmacophore Predictor',
        'slug': 'pharmacophore',
        'category': 'predict',
        'tags': ['Crystal-trained', 'pharmacophore', 'interactions', 'binding', 'per-atom'],
        'badge_colour': 'violet',
        'short': 'Per-atom interactions, trained on crystal contacts',
        'long': (
            'For every heavy atom of a molecule, which protein interactions it is predicted '
            'to make: hydrogen bonds, salt bridges, π-stacking, hydrophobic contact. '
            'Trained on contacts measured in crystal structures, not on docking scores. It '
            'labels atoms of your own molecule, so the answer is always a real substructure '
            'of what you gave it.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'target',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'drug_class',
        'name': 'Drug Classification',
        'slug': 'drug_class',
        'category': 'predict',
        'tags': ['AI model', 'classification', 'therapeutic class', 'RoBERTa'],
        'badge_colour': 'blue',
        'short': 'Therapeutic class from structure',
        'long': (
            'Predict the therapeutic class of a compound: anti-infective, antineoplastic, '
            'CNS, cardiovascular and more. Shown with ranked alternatives and a '
            'drug-likeness profile.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'tag',
        'bert_tool': 'classify_drug',
        'enabled': True,
    },
    {
        'id': 'combine',
        'name': 'Fragment Linking',
        'slug': 'combine',
        'category': 'build',
        'tags': ['Chemistry', 'linking', 'fragments', 'Lipinski', 'QED'],
        'badge_colour': 'violet',
        'short': 'Merge fragments into drug-like leads',
        'long': (
            'Link two fragments through short amine or ester bridges. Only candidates that '
            'pass Lipinski and QED filters are kept.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'merge',
        'bert_tool': 'link_fragments',
        'enabled': True,
    },
    {
        'id': 'builder',
        'name': 'Molecule Builder',
        'slug': 'builder',
        'category': 'build',
        'tags': ['Force field', 'builder', '3D', 'MMFF94', 'conformers'],
        'badge_colour': 'cyan',
        'short': 'Build in 3D, optimise with MMFF94',
        'long': (
            'An Avogadro-style 3D builder. Click to grow molecules atom by atom, then relax '
            'them with the MMFF94 or UFF force fields and search for conformers.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'atom',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'docking',
        'name': 'Docking',
        'slug': 'docking',
        'category': 'dock',
        'tags': ['Physics', 'docking', 'AutoDock Vina', 'smina', 'consensus', 'screening', 'batch',
                 'poses', 'affinity'],
        'badge_colour': 'green',
        'short': 'Protein–ligand docking, cross-checked by a second engine',
        'long': (
            'Load any PDB target, define a search box around the pocket, and dock ligands '
            'with AutoDock Vina. Inspect poses, affinities and hydrogen bonds. Tick the '
            'cross-check box and the same prepared receptor, ligand and box go to smina '
            'as well, and you get the distance between the two engines’ top poses: '
            'agreement means the pose does not rest on one scoring function, which is '
            'something a single score can never tell you. Paste one SMILES per line to '
            'screen a set instead: the receptor is prepared once, every ligand is docked '
            'into the same box, and the table ranks them by affinity with ligand '
            'efficiency beside it, because affinity alone favours the biggest '
            'molecule in a set and efficiency alone favours the smallest.'),
        'tier': 'free',
        'cost_class': 'docking',
        'icon': 'target',
        'bert_tool': 'dock',
        'enabled': True,
    },
    {
        'id': 'studio',
        'name': 'Structure Studio',
        'slug': 'studio',
        'category': 'analyze',
        'tags': ['Visualization', 'structure', 'chains', 'surfaces', 'PDB'],
        'badge_colour': 'amber',
        'short': 'Explore chains, backbones, surfaces',
        'long': (
            'A Chimera-style viewer. Isolate chains, show backbones and surfaces, colour by '
            'secondary structure or B-factor, and measure distances and angles.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'helix',
        'bert_tool': 'inspect_structure',
        'enabled': True,
    },
    {
        'id': 'admet',
        'name': 'ADMET Profiler',
        'slug': 'admet',
        'category': 'analyze',
        'tags': ['Pharmacokinetics', 'ADMET', 'solubility', 'PAINS', 'drug-likeness'],
        'badge_colour': 'green',
        'short': 'Absorption, solubility, drug-likeness, alerts',
        'long': (
            'Profile absorption, water solubility, blood–brain barrier crossing, seven '
            'drug-likeness filters and PAINS/Brenk structural alerts. Every number cites the '
            'paper it comes from, and it screens up to 200 compounds at once.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'gauge',
        'bert_tool': 'admet_profile',
        'enabled': True,
    },
    {
        'id': 'models',
        'name': 'Model Hub',
        'slug': 'models',
        'category': 'search',
        'tags': ['Notebooks', 'Hugging Face', 'models', 'Colab'],
        'badge_colour': 'violet',
        'short': 'Hugging Face models, as runnable notebooks',
        'long': (
            'Browse drug-discovery models on Hugging Face and generate a Colab-ready '
            'notebook wired to your own CSV, with SMILES validation, batching and export '
            'already written.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'atom',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'alphafold',
        'name': 'AlphaFold Structures',
        'slug': 'alphafold',
        'category': 'search',
        'tags': ['Structures', 'AlphaFold', 'UniProt', 'pLDDT', 'prediction'],
        'badge_colour': 'cyan',
        'short': 'Predicted structures for 200M+ proteins',
        'long': (
            'Look up any protein by gene name, protein name or UniProt accession and get '
            'its AlphaFold structure, coloured by per-residue confidence. The structure comes '
            'from the public database, so there is no GPU and no wait. The confidence '
            'bands are shown because a low-confidence loop is a guess, not a structure.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'helix',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'liabilities',
        'name': 'Liability Filters',
        'slug': 'liabilities',
        'category': 'analyze',
        'tags': ['Alerts', 'PAINS', 'Brenk', 'NIH', 'synthetic accessibility'],
        'badge_colour': 'amber',
        'short': 'PAINS, Brenk and NIH alerts with the atoms highlighted',
        'long': (
            'One red, amber or green verdict for a molecule, from the RDKit alert '
            'catalogs plus synthetic accessibility and QED. Every alert highlights the '
            'substructure that triggered it on the molecule, because an alert you cannot '
            'see is hard to act on.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'alert',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'prep',
        'name': 'Structure Prep',
        'slug': 'prep',
        'category': 'prepare',
        'tags': ['Standardise', 'salts', 'tautomers', 'formats', 'conversion'],
        'badge_colour': 'violet',
        'short': 'Salt stripping, charge and tautomer standardisation, format conversion',
        'long': (
            'Clean a structure before anything else touches it: strip salts, neutralise '
            'charges, canonicalise the tautomer, then convert between SMILES, InChI, '
            'molblock, PDB and XYZ. Every step reports what it changed, so a standardiser '
            'cannot quietly drop the active component of a salt.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'ruler',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'search',
        'name': 'Similarity Search',
        'slug': 'search',
        'category': 'search',
        'tags': ['Search', 'Tanimoto', 'fingerprints', 'SMARTS', 'substructure'],
        'badge_colour': 'blue',
        'short': 'Find molecules like this one, or containing this substructure',
        'long': (
            'Morgan fingerprint similarity and SMARTS substructure search over a labelled '
            'set of 8,336 compounds with their therapeutic classes, so a hit tells you '
            'what the neighbour is used for. The set is small, and every response '
            'reports how many structures it actually searched.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'search',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'conformers',
        'name': 'Conformer Generator',
        'slug': 'conformers',
        'category': 'build',
        'tags': ['Conformers', 'ETKDG', 'MMFF94', 'clustering', 'SDF'],
        'badge_colour': 'cyan',
        'short': 'Generate, minimise and cluster conformers, export as SDF',
        'long': (
            'ETKDG embedding followed by MMFF94 or UFF minimisation, then clustering by RMSD '
            'so the set holds distinct shapes, not fifty copies of one. Download it as '
            'SDF, or send the lowest-energy conformer straight into docking.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'cube',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'fragmentation',
        'name': 'Fragment Prediction',
        'slug': 'fragmentation',
        'category': 'predict',
        'tags': ['AI model', 'fragments', 'RoBERTa', 'Rule of Three'],
        'badge_colour': 'blue',
        'short': 'Predict binding fragments with SmileBERTa',
        'long': (
            'Give it a drug-like molecule and SmileBERTa predicts the fragment most relevant '
            'to binding. You get Rule-of-Three checks, a 3D conformer and a side-by-side '
            'property comparison. Its scaffold-split benchmark is weak and the benchmark '
            'page says so.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'split',
        'bert_tool': 'predict_fragment',
        'enabled': True,
    },
    {
        'id': 'matched_pairs',
        'name': 'Matched Molecular Pairs',
        'slug': 'matched-pairs',
        'category': 'analyze',
        'tags': ['Analogues', 'MMP', 'SAR', 'transforms', 'medicinal chemistry'],
        'badge_colour': 'violet',
        'short': 'Analogues that differ by one change, and what it moved',
        'long': (
            'Find the molecules in the reference set that share a core with yours and '
            'differ in exactly one substituent, then see how that single change moved '
            'weight, logP, polar surface area and hydrogen bonding. This is how a '
            'medicinal chemist actually reasons. The property changes are computed from '
            'structure: there is no measured activity data here, so no activity change is '
            'reported.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'split',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'scaffolds',
        'name': 'Scaffold Analysis',
        'slug': 'scaffolds',
        'category': 'analyze',
        'tags': ['Scaffolds', 'Bemis-Murcko', 'R-groups', 'series', 'clustering'],
        'badge_colour': 'cyan',
        'short': 'Bemis-Murcko decomposition and R-group tables over a set',
        'long': (
            'Paste a list of molecules and see the ring systems underneath them: which '
            'scaffolds repeat, which appear once, and which differ only by a ring '
            'heteroatom. Decompose a series against a core to get the R-group table. '
            'Molecules with no ring system have no Murcko scaffold, so they are counted '
            'on their own line.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'layers',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'targets',
        'name': 'Target Lookup',
        'slug': 'targets',
        'category': 'search',
        'tags': ['ChEMBL', 'UniProt', 'affinities', 'sequences', 'targets'],
        'badge_colour': 'amber',
        'short': 'Known actives, measured affinities and sequences for a target',
        'long': (
            'Search ChEMBL for a target and read the potencies actually reported against '
            'it in the literature, each with its assay, plus the drugs annotated to it. '
            'Fetch the UniProt sequence and its features, and align two sequences to see '
            'how much they share. These are the only measured affinities on this '
            'platform; everything else here is computed.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'search',
        'bert_tool': None,
        'enabled': True,
    },

    # ── Public-data tools (tools_data.py) ─────────────────────────────────
    # Six free public APIs. These answer the questions that come *before* a
    # calculation -- what is this compound, has anyone tried it, is the target
    # worth the work, does a structure already exist -- which the platform
    # previously had no way to ask at all.
    {
        'id': 'compounds',
        'name': 'Compound Lookup',
        'slug': 'compounds',
        'category': 'search',
        'tags': ['PubChem', 'name to structure', 'CAS', 'InChIKey', 'synonyms'],
        'badge_colour': 'cyan',
        'short': 'A drug name, CAS number or InChIKey to a structure',
        'long': (
            'Type a drug name, a CAS number or an InChIKey and get the structure, the '
            'formula, PubChem\'s computed properties and the synonym list. This is the '
            'step that comes before every other tool here: everything on this platform '
            'wants SMILES, and a chemist starts with a name.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'search',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'literature',
        'name': 'Literature Search',
        'slug': 'literature',
        'category': 'search',
        'tags': ['Europe PMC', 'papers', 'abstracts', 'preprints', 'citations'],
        'badge_colour': 'amber',
        'short': 'Papers and preprints, with abstracts, for any target or drug',
        'long': (
            'Search Europe PMC for the published work on a target, a compound or a '
            'method, with abstracts in the result and preprints included. Ranked by '
            'citation count, which measures attention and not quality, so '
            'preprint and open-access status are shown next to every hit.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'book',
        'bert_tool': 'search_papers',
        'enabled': True,
    },
    {
        'id': 'trials',
        'name': 'Clinical Trials',
        'slug': 'trials',
        'category': 'search',
        'tags': ['ClinicalTrials.gov', 'phases', 'sponsors', 'evidence'],
        'badge_colour': 'violet',
        'short': 'What has actually been tried in humans, and how it went',
        'long': (
            'Interventional trials matching a drug, a target or a condition, with '
            'phase, status, enrolment and sponsor. Everything else on this platform is '
            'a prediction; this is the record of what happened when somebody dosed '
            'people. Registration is not success, and most compounds that reach phase '
            'I never reach a label.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'activity',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'disease_targets',
        'name': 'Target Validation',
        'slug': 'disease-targets',
        'category': 'search',
        'tags': ['Open Targets', 'genetics', 'disease', 'evidence', 'validation'],
        'badge_colour': 'emerald',
        'short': 'Which diseases a target is tied to, and on what evidence',
        'long': (
            'Open Targets associations for a gene, broken down by the kind of evidence '
            'behind each one: genetic association, known drugs, somatic mutations, '
            'pathways, expression, text mining. This is the question that belongs '
            'before any docking run: not whether you can bind a protein, but whether '
            'binding it helps anyone. The evidence breakdown matters more than the '
            'score it adds up to: a target held up only by text mining is marked as '
            'such, because a much-discussed protein accumulates score without any '
            'causal evidence behind it.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'helix',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'domains',
        'name': 'Protein Domains',
        'slug': 'domains',
        'category': 'analyze',
        'tags': ['InterPro', 'Pfam', 'domains', 'families', 'boundaries'],
        'badge_colour': 'cyan',
        'short': 'The domains and families annotated on a protein',
        'long': (
            'InterPro domains, families and superfamilies for a UniProt entry, with '
            'residue boundaries. A protein is not one thing: EGFR is a ligand-binding '
            'region, a transmembrane helix and a kinase domain, and a small molecule '
            'targets one of those, not the protein. "82% identical" means nothing '
            'until you say over which domain.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'layers',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'structures',
        'name': 'Structure Finder',
        'slug': 'structures',
        'category': 'prepare',
        'tags': ['RCSB', 'PDB', 'resolution', 'ligands', 'crystal'],
        'badge_colour': 'blue',
        'short': 'Which experimental structures exist, and what is bound in them',
        'long': (
            'Every experimental PDB structure mapped to a UniProt accession, sorted by '
            'resolution, with the ligands actually bound in each one. Docking into a '
            'predicted model when a crystal structure exists is a self-inflicted '
            'wound, and a structure with a drug-like ligand already in the pocket is '
            'the best starting point there is: the pocket is in a conformation known '
            'to accommodate something, and the ligand defines the box.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'cube',
        'bert_tool': None,
        'enabled': True,
    },

    # ── Design tools (tools_design.py) ────────────────────────────────────
    # Native RDKit, nothing resident, no network.
    {
        'id': 'tautomers',
        'name': 'Tautomer Explorer',
        'slug': 'tautomers',
        'category': 'prepare',
        'tags': ['tautomers', 'preparation', 'donors', 'docking input'],
        'badge_colour': 'blue',
        'short': 'The forms your molecule can take, and which to dock',
        'long': (
            'Enumerate a molecule\'s tautomers and see which hydrogen-bond donors and '
            'acceptors each one presents. The same compound on paper is different '
            'molecules to a docking program: 2-hydroxypyridine and 2-pyridone offer '
            'opposite donors to the same pocket, and the form a chemist draws is '
            'frequently not the one that predominates. A docking result is only as '
            'good as the tautomer handed to it.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'refresh',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'reactions',
        'name': 'Reaction Enumerator',
        'slug': 'reactions',
        'category': 'build',
        'tags': ['reactions', 'SMARTS', 'analogues', 'enumeration', 'series'],
        'badge_colour': 'violet',
        'short': 'Apply a real reaction and see what it would give',
        'long': (
            'Run amide couplings, Suzuki couplings, reductive aminations, sulfonamide '
            'formation, ester hydrolysis and nitro reduction over your starting '
            'materials, or supply your own reaction SMARTS. This is how an analogue '
            'series gets built by hand. It is enumeration, not synthesis planning: it '
            'says what the transformation would give, not whether it works or what the '
            'yield would be.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'merge',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'synthesis',
        'name': 'Synthesisability',
        'slug': 'synthesis',
        'category': 'analyze',
        'tags': ['SA score', 'NP likeness', 'complexity', 'make it'],
        'badge_colour': 'amber',
        'short': 'How hard this will be to make, with the published basis',
        'long': (
            'Synthetic accessibility (Ertl & Schuffenhauer 2009) and '
            'natural-product likeness (Ertl, Roggo & Schuffenhauer 2008), with the '
            'ring, stereocentre and sp3 counts behind them. Both are fragment-frequency '
            'statistics against a reference set: they say how usual a molecule looks, '
            'not whether a route to it exists. No route is proposed and no yield is '
            'predicted.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'gauge',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'overlay',
        'name': 'Shape Overlay',
        'slug': 'overlay',
        'category': 'analyze',
        'tags': ['Open3DAlign', 'shape', 'scaffold hop', '3D', 'overlay'],
        'badge_colour': 'emerald',
        'short': 'Overlay two molecules in 3D, even with nothing in common',
        'long': (
            'Open3DAlign overlays one molecule on another by MMFF94 atom type, so it '
            'works on molecules that share no scaffold at all. That is the '
            'scaffold-hopping question: a '
            'fingerprint says two compounds are unrelated, an overlay says whether '
            'they could still bind the same pocket the same way.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'layers',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'isosteres',
        'name': 'Bioisostere Finder',
        'slug': 'isosteres',
        'category': 'build',
        'tags': ['bioisosteres', 'replacements', 'medchem', 'cited'],
        'badge_colour': 'cyan',
        'short': 'Literature replacements for the groups in your molecule',
        'long': (
            'Finds the groups in your structure that have well-attested bioisosteric '
            'replacements: carboxylic acids, amides, ethers, aryl rings, CF3 and '
            'nitro. Each replacement comes with the reason a chemist reaches for it '
            'and the paper it comes from. Nothing is suggested for a group that is '
            'not present in what you drew, so an empty result means your molecule '
            'has none of the patterns this knows about.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'split',
        'bert_tool': None,
        'enabled': True,
    },

    # ── Structure tools ──────────────────────────────────────────────────
    {
        'id': 'pockets',
        'name': 'Pocket Finder',
        'slug': 'pockets',
        'category': 'prepare',
        'tags': ['fpocket', 'binding site', 'druggability', 'box', 'cavity'],
        'badge_colour': 'blue',
        'short': 'Where the binding sites are, and which are worth docking into',
        'long': (
            'fpocket\'s alpha-sphere detection over a structure, ranked by '
            'druggability, with the centre and box size for each pocket and the '
            'residues lining it. Measured on three structures with the ligand '
            'stripped, the top-ranked pocket\'s box fully contained the real ligand '
            'in one case of three: on trypsin the correct cavity was found to within '
            '0.4 angstrom and ranked second. Work down the ranked list, and check '
            'the lining residues against what you expect.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'target',
        'bert_tool': None,
        'enabled': True,
    },
    {
        'id': 'interactions',
        'name': 'Interaction Fingerprint',
        'slug': 'interactions',
        'category': 'analyze',
        'tags': ['interactions', 'contacts', 'poses', 'comparison'],
        'badge_colour': 'violet',
        'short': 'Which residues a pose touches, and how two poses differ',
        'long': (
            'Turn a docked pose into the set of residue contacts it makes (hydrogen '
            'bonds, hydrophobic contact, aromatic stacking) and compare two poses '
            'residue by residue. Give it a second pose and both fingerprints are '
            'built over the same residue list, so the bits line up and you get a '
            'Tanimoto plus the residues each pose touches alone. Two poses can score '
            'within a tenth of a kcal of each other while sitting in different parts '
            'of the pocket, and the score alone will never tell you that.'),
        'tier': 'free',
        'cost_class': 'free',
        'icon': 'link',
        'bert_tool': None,
        'enabled': True,
    },
]


# The guides, which share the nav and the homepage grid with the tools.
LEARN = [
    {'slug': 'learn-pharmacophore', 'icon': 'target',
     'name': 'Pharmacophores from crystal contacts',
     'short': 'Measured interactions, pocket conditioning, and the baseline that bounds the task'},
    {'slug': 'learn-fragmentation', 'icon': 'split',
     'name': 'How fragmentation works',
     'short': 'Tokenizers, transformers, decoding'},
    {'slug': 'learn-classification', 'icon': 'tag',
     'name': 'How classification works',
     'short': 'From SMILES to therapeutic class'},
    {'slug': 'learn-docking', 'icon': 'target',
     'name': 'Docking and scoring',
     'short': 'Search boxes, Vina scoring, poses'},
    {'slug': 'learn-forcefields', 'icon': 'activity',
     'name': 'Force fields',
     'short': 'MMFF94, UFF and energy minimisation'},
    {'slug': 'benchmark', 'icon': 'gauge',
     'name': 'Model benchmark',
     'short': 'Scaffold-split numbers for both models, good and bad'},
]


# Bert drives the tools; he is not one of them, so he has no registry entry.
# These are the capabilities shown beside him on the homepage, derived from the
# tools he can actually call plus the two abilities that have no tool page.
EXTRA_AGENT_SKILLS = ['Properties', 'Literature']


def enabled_tools():
    """Tools that are shipped and reachable, in nav order."""
    return [t for t in TOOLS if t['enabled']]


def tool_count():
    """How many tools the site offers. Nothing may hardcode this."""
    return len(enabled_tools())


def by_id(tool_id):
    for t in TOOLS:
        if t['id'] == tool_id:
            return t
    raise KeyError(tool_id)


def by_category():
    """{category: [tool, ...]} over enabled tools, in CATEGORIES order."""
    out = {c: [] for c in CATEGORIES}
    for t in enabled_tools():
        out[t['category']].append(t)
    return {c: v for c, v in out.items() if v}


def agent_tool_names():
    """The agent's tool names, as the registry believes them to be."""
    return [t['bert_tool'] for t in enabled_tools() if t['bert_tool']]


def agent_skills():
    """Capability labels to show beside the agent."""
    return [t['name'] for t in enabled_tools() if t['bert_tool']] + list(EXTRA_AGENT_SKILLS)


# Numbers under twenty read better spelled out in a headline. Anything larger
# falls back to the numeral rather than inventing a rule nobody asked for.
_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
          'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen',
          'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty']


def spelled(n):
    return _WORDS[n] if 0 <= n < len(_WORDS) else str(n)


def validate():
    """Check the registry's own invariants. Raises on the first problem."""
    seen_ids, seen_slugs = set(), set()
    for t in TOOLS:
        for field in ('id', 'name', 'slug', 'category', 'tags', 'badge_colour',
                      'short', 'long', 'tier', 'cost_class', 'icon', 'enabled'):
            if field not in t:
                raise ValueError('tool %r is missing %r' % (t.get('id'), field))
        if t['id'] in seen_ids:
            raise ValueError('duplicate tool id %r' % t['id'])
        if t['slug'] in seen_slugs:
            raise ValueError('duplicate slug %r' % t['slug'])
        seen_ids.add(t['id'])
        seen_slugs.add(t['slug'])
        if t['category'] not in CATEGORIES:
            raise ValueError('%s has unknown category %r' % (t['id'], t['category']))
        if t['tier'] not in TIERS:
            raise ValueError('%s has unknown tier %r' % (t['id'], t['tier']))
        if t['cost_class'] not in COST_CLASSES:
            raise ValueError('%s has unknown cost_class %r' % (t['id'], t['cost_class']))
        if not t['tags']:
            raise ValueError('%s has no tags' % t['id'])
    return True
