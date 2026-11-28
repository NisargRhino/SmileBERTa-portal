"""Bibliography, kept separate so citations are data rather than prose.

Each entry is cited by key in `paper.py` and numbered in order of first
appearance, which is the style Journal of Cheminformatics uses.

`verified` records whether the bibliographic details were checked against the
publisher during this work. Anything False is a reference whose *existence* is
certain but whose volume or page numbers were written from memory, and memory
is exactly where fabricated citations come from. Those must be checked against
the publisher before submission, and the generated manuscript prints a warning
listing them rather than letting them pass silently.
"""

REFERENCES = {
    'pdb': {
        'text': 'Berman HM, Westbrook J, Feng Z, Gilliland G, Bhat TN, Weissig H, '
                'Shindyalov IN, Bourne PE. The Protein Data Bank. Nucleic Acids Res. '
                '2000;28(1):235–42.',
        'verified': False,
    },
    'prolif': {
        'text': 'Bouysset C, Fiorucci S. ProLIF: a library to encode molecular '
                'interactions as fingerprints. J Cheminform. 2021;13:72. '
                'doi:10.1186/s13321-021-00548-6',
        'verified': True,
    },
    'deepicl': {
        'text': 'Zhung W, Kim H, Kim WY. 3D molecular generative framework for '
                'interaction-guided drug design. Nat Commun. 2024;15:2688. '
                'doi:10.1038/s41467-024-47011-2',
        'verified': True,
    },
    'masif': {
        'text': 'Gainza P, Sverrisson F, Monti F, Rodolà E, Boscaini D, Bronstein MM, '
                'Correia BE. Deciphering interaction fingerprints from protein '
                'molecular surfaces using geometric deep learning. Nat Methods. '
                '2020;17(2):184–92.',
        'verified': False,
    },
    'vina': {
        'text': 'Trott O, Olson AJ. AutoDock Vina: improving the speed and accuracy '
                'of docking with a new scoring function, efficient optimization and '
                'multithreading. J Comput Chem. 2010;31(2):455–61.',
        'verified': False,
    },
    'vina12': {
        'text': 'Eberhardt J, Santos-Martins D, Tillack AF, Forli S. AutoDock Vina '
                '1.2.0: new docking methods, expanded force field, and Python '
                'bindings. J Chem Inf Model. 2021;61(8):3891–8.',
        'verified': False,
    },
    'murcko': {
        'text': 'Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular '
                'frameworks. J Med Chem. 1996;39(15):2887–93.',
        'verified': False,
    },
    'brics': {
        'text': 'Degen J, Wegscheid-Gerlach C, Zaliani A, Rarey M. On the art of '
                'compiling and using "drug-like" chemical fragment spaces. '
                'ChemMedChem. 2008;3(10):1503–7.',
        'verified': False,
    },
    'openbabel': {
        'text': 'O\'Boyle NM, Banck M, James CA, Morley C, Vandermeersch T, '
                'Hutchison GR. Open Babel: an open chemical toolbox. J Cheminform. '
                '2011;3:33.',
        'verified': False,
    },
    'mdanalysis': {
        'text': 'Michaud-Agrawal N, Denning EJ, Woolf TB, Beckstein O. MDAnalysis: a '
                'toolkit for the analysis of molecular dynamics simulations. J Comput '
                'Chem. 2011;32(10):2319–27.',
        'verified': False,
    },
    'sklearn': {
        'text': 'Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine '
                'learning in Python. J Mach Learn Res. 2011;12:2825–30.',
        'verified': False,
    },
    'pytorch': {
        'text': 'Paszke A, Gross S, Massa F, et al. PyTorch: an imperative style, '
                'high-performance deep learning library. In: Advances in Neural '
                'Information Processing Systems 32. 2019. p. 8024–35.',
        'verified': False,
    },
    'transformer': {
        'text': 'Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. '
                'In: Advances in Neural Information Processing Systems 30. 2017. '
                'p. 5998–6008.',
        'verified': False,
    },
    'rdkit': {
        'text': 'RDKit: open-source cheminformatics. https://www.rdkit.org',
        'verified': True,
    },
    'sifts': {
        'text': 'Velankar S, Dana JM, Jacobsen J, et al. SIFTS: Structure Integration '
                'with Function, Taxonomy and Sequences resource. Nucleic Acids Res. '
                '2013;41(D1):D483–9.',
        'verified': False,
    },
    'fbdd': {
        'text': 'Erlanson DA, Fesik SW, Hubbard RE, Jahnke W, Jhoti H. Twenty years '
                'on: the impact of fragments on drug discovery. Nat Rev Drug Discov. '
                '2016;15(9):605–19.',
        'verified': False,
    },
    'chemberta': {
        'text': 'Chithrananda S, Grand G, Ramsundar B. ChemBERTa: large-scale '
                'self-supervised pretraining for molecular property prediction. arXiv '
                'preprint arXiv:2010.09885. 2020.',
        'verified': False,
    },
    'posebusters': {
        'text': 'Buttenschoen M, Morris GM, Deane CM. PoseBusters: AI-based docking '
                'methods fail to generate physically valid poses or generalise to '
                'novel sequences. Chem Sci. 2024;15(9):3130–9.',
        'verified': False,
    },
}


class Bibliography:
    """Numbers references in order of first citation."""

    def __init__(self):
        self.order = []

    def cite(self, *keys):
        numbers = []
        for key in keys:
            if key not in REFERENCES:
                raise KeyError('unknown reference %r' % key)
            if key not in self.order:
                self.order.append(key)
            numbers.append(self.order.index(key) + 1)
        return '[%s]' % ', '.join(str(n) for n in sorted(numbers))

    def rendered(self):
        return ['%d. %s' % (i + 1, REFERENCES[k]['text'])
                for i, k in enumerate(self.order)]

    def unverified(self):
        return [k for k in self.order if not REFERENCES[k]['verified']]
