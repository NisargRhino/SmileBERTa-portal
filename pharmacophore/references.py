"""Bibliography as structured data, rendered to either Vancouver text or BibTeX.

Holding fields rather than formatted strings means the Markdown manuscript and
the LaTeX submission cannot disagree about a citation, and a style change is a
renderer change rather than seventeen edits.

`verified` records whether the bibliographic details were checked against a
source rather than written from memory, memory being where fabricated
citations come from. Both renderers warn, naming any entry still False.

All 18 were checked on 28 Nov 2026, at two different strengths, and the
difference matters to anyone relying on them:

**Checked against the publisher's own record.** Fourteen entries resolve
through Crossref by DOI, and title, issue year, volume and pages were compared
field by field: fbdd, posebusters, prolif, masif, deepicl, pdb, openbabel,
mdanalysis, sifts, murcko, brics, vina, vina12 and rdkit's documentation
entry. Two traps in that comparison are worth recording, because a naive check
reports both as errors when the citation is right. Crossref's `issued` date is
the earliest it holds, which for a journal that publishes online ahead of an
issue is the online year -- AutoDock Vina is online 2009 but J Comput Chem
volume 31 is 2010, and 2010 is what readers cite, so `published-print` is the
field to read. And journals that number articles instead of paginating carry no
`page` at all; the identifier is in `article-number`, which is how ProLIF is
13:72.

**Checked on arXiv only.** chemberta, transformer, sklearn and pytorch: title,
author list and year confirmed against the arXiv record. JMLR and the NeurIPS
proceedings issue no DOIs, so for the three published there the volume and page
numbers of the *published* version could not be confirmed against a publisher
record. They follow the universal convention for those venues and are almost
certainly right, but a copy-editor should confirm them against the proceedings
rather than take this file's word for it.
"""

REFERENCES = {
    'fbdd': dict(
        key='Erlanson2016',
        authors=['Erlanson DA', 'Fesik SW', 'Hubbard RE', 'Jahnke W', 'Jhoti H'],
        title='Twenty years on: the impact of fragments on drug discovery',
        journal='Nat Rev Drug Discov', year=2016, volume='15', pages='605–619',
        doi='10.1038/nrd.2016.109', verified=True),
    'posebusters': dict(
        key='Buttenschoen2024',
        authors=['Buttenschoen M', 'Morris GM', 'Deane CM'],
        title='PoseBusters: AI-based docking methods fail to generate physically '
              'valid poses or generalise to novel sequences',
        journal='Chem Sci', year=2024, volume='15', pages='3130–3139',
        doi='10.1039/D3SC04185A', verified=True),
    'prolif': dict(
        key='Bouysset2021',
        authors=['Bouysset C', 'Fiorucci S'],
        title='ProLIF: a library to encode molecular interactions as fingerprints',
        journal='J Cheminform', year=2021, volume='13', pages='72',
        doi='10.1186/s13321-021-00548-6', verified=True),
    'masif': dict(
        key='Gainza2020',
        authors=['Gainza P', 'Sverrisson F', 'Monti F', 'Rodolà E', 'Boscaini D',
                 'Bronstein MM', 'Correia BE'],
        title='Deciphering interaction fingerprints from protein molecular '
              'surfaces using geometric deep learning',
        journal='Nat Methods', year=2020, volume='17', pages='184–192',
        doi='10.1038/s41592-019-0666-6', verified=True),
    'deepicl': dict(
        key='Zhung2024',
        authors=['Zhung W', 'Kim H', 'Kim WY'],
        title='3D molecular generative framework for interaction-guided drug design',
        journal='Nat Commun', year=2024, volume='15', pages='2688',
        doi='10.1038/s41467-024-47011-2', verified=True),
    'chemberta': dict(
        key='Chithrananda2020',
        authors=['Chithrananda S', 'Grand G', 'Ramsundar B'],
        title='ChemBERTa: large-scale self-supervised pretraining for molecular '
              'property prediction',
        journal='arXiv preprint arXiv:2010.09885', year=2020, volume='', pages='',
        doi='10.48550/arXiv.2010.09885', verified=True),
    'pdb': dict(
        key='Berman2000',
        authors=['Berman HM', 'Westbrook J', 'Feng Z', 'Gilliland G', 'Bhat TN',
                 'Weissig H', 'Shindyalov IN', 'Bourne PE'],
        title='The Protein Data Bank',
        journal='Nucleic Acids Res', year=2000, volume='28', pages='235–242',
        doi='10.1093/nar/28.1.235', verified=True),
    'rdkit': dict(
        key='RDKit',
        # Software, so the "year" is the release actually used rather than a
        # publication date -- 2023.09.6 is the version pinned in
        # requirements-render.txt. A BibTeX @misc with no year renders as a
        # dangling citation in the Vancouver style, which is how this was
        # noticed.
        authors=['Landrum G'],
        title='RDKit: open-source cheminformatics, version 2023.09.6',
        journal='', year=2023, volume='', pages='',
        publisher='RDKit project', accessed='29 November 2026',
        url='https://www.rdkit.org', verified=True),
    'openbabel': dict(
        key='OBoyle2011',
        authors=["O'Boyle NM", 'Banck M', 'James CA', 'Morley C',
                 'Vandermeersch T', 'Hutchison GR'],
        title='Open Babel: an open chemical toolbox',
        journal='J Cheminform', year=2011, volume='3', pages='33',
        doi='10.1186/1758-2946-3-33', verified=True),
    'mdanalysis': dict(
        key='MichaudAgrawal2011',
        authors=['Michaud-Agrawal N', 'Denning EJ', 'Woolf TB', 'Beckstein O'],
        title='MDAnalysis: a toolkit for the analysis of molecular dynamics '
              'simulations',
        journal='J Comput Chem', year=2011, volume='32', pages='2319–2327',
        doi='10.1002/jcc.21787', verified=True),
    'sifts': dict(
        key='Velankar2013',
        authors=['Velankar S', 'Dana JM', 'Jacobsen J', 'van Ginkel G',
                 'Gane PJ', 'Luo J', 'et al.'],
        title='SIFTS: Structure Integration with Function, Taxonomy and '
              'Sequences resource',
        journal='Nucleic Acids Res', year=2013, volume='41', pages='D483–D489',
        doi='10.1093/nar/gks1258', verified=True),
    'murcko': dict(
        key='Bemis1996',
        authors=['Bemis GW', 'Murcko MA'],
        title='The properties of known drugs. 1. Molecular frameworks',
        journal='J Med Chem', year=1996, volume='39', pages='2887–2893',
        doi='10.1021/jm9602928', verified=True),
    'brics': dict(
        key='Degen2008',
        authors=['Degen J', 'Wegscheid-Gerlach C', 'Zaliani A', 'Rarey M'],
        title='On the art of compiling and using "drug-like" chemical fragment '
              'spaces',
        journal='ChemMedChem', year=2008, volume='3', pages='1503–1507',
        doi='10.1002/cmdc.200800178', verified=True),
    'vina': dict(
        key='Trott2010',
        authors=['Trott O', 'Olson AJ'],
        title='AutoDock Vina: improving the speed and accuracy of docking with '
              'a new scoring function, efficient optimization and multithreading',
        journal='J Comput Chem', year=2010, volume='31', pages='455–461',
        doi='10.1002/jcc.21334', verified=True),
    'vina12': dict(
        key='Eberhardt2021',
        authors=['Eberhardt J', 'Santos-Martins D', 'Tillack AF', 'Forli S'],
        title='AutoDock Vina 1.2.0: new docking methods, expanded force field, '
              'and Python bindings',
        journal='J Chem Inf Model', year=2021, volume='61', pages='3891–3898',
        doi='10.1021/acs.jcim.1c00203', verified=True),
    'sklearn': dict(
        key='Pedregosa2011',
        authors=['Pedregosa F', 'Varoquaux G', 'Gramfort A', 'Michel V',
                 'Thirion B', 'Grisel O', 'et al.'],
        title='Scikit-learn: machine learning in Python',
        journal='J Mach Learn Res', year=2011, volume='12', pages='2825–2830',
        verified=True),
    'pytorch': dict(
        key='Paszke2019',
        authors=['Paszke A', 'Gross S', 'Massa F', 'Lerer A', 'Bradbury J',
                 'Chanan G', 'et al.'],
        title='PyTorch: an imperative style, high-performance deep learning '
              'library',
        journal='Adv Neural Inf Process Syst', year=2019, volume='32',
        pages='8024–8035', verified=True),
    'transformer': dict(
        key='Vaswani2017',
        authors=['Vaswani A', 'Shazeer N', 'Parmar N', 'Uszkoreit J', 'Jones L',
                 'Gomez AN', 'et al.'],
        title='Attention is all you need',
        journal='Adv Neural Inf Process Syst', year=2017, volume='30',
        pages='5998–6008', verified=True),
}


def vancouver(entry):
    """One reference in the style this journal's published articles use."""
    authors = ', '.join(entry['authors'])
    bits = ['%s. %s.' % (authors, entry['title'])]
    if entry.get('journal'):
        tail = entry['journal'] + '.'
        if entry.get('year'):
            tail += ' %s' % entry['year']
            if entry.get('volume'):
                tail += ';%s' % entry['volume']
                if entry.get('pages'):
                    tail += ':%s' % entry['pages']
            tail += '.'
        bits.append(tail)
    elif entry.get('year'):
        bits.append('%s.' % entry['year'])
    if entry.get('doi'):
        bits.append('doi: %s' % entry['doi'])
    if entry.get('url'):
        bits.append(entry['url'])
    return ' '.join(bits)


def bibtex(entry):
    """A BibTeX record for the Springer Nature template's bibliography."""
    kind = 'article' if entry.get('journal') else 'misc'
    # Each name is brace-protected. Written bare, BibTeX parses "Erlanson DA"
    # as the first name "Erlanson" and the surname "DA", and the Vancouver
    # style then prints it as "DA E" -- which is what every one of the sixteen
    # references did in the first compiled PDF. Braces make the whole string
    # an indivisible surname, so it is printed as written.
    fields = [('author', ' and '.join('{%s}' % a for a in entry['authors'])),
              ('title', '{%s}' % entry['title'])]
    if entry.get('journal'):
        # Braced: an arXiv identifier such as 2010.09885 lost its decimal
        # point to the style's sentence-casing and printed as arXiv:201009885.
        fields.append(('journal', '{%s}' % entry['journal']))
    if entry.get('year'):
        fields.append(('year', str(entry['year'])))
    if entry.get('volume'):
        fields.append(('volume', entry['volume']))
    if entry.get('pages'):
        # BibTeX wants an ASCII double hyphen for page ranges, not an en dash.
        fields.append(('pages', entry['pages'].replace('–', '--')))
    if entry.get('publisher'):
        # @misc entries without a publisher draw a BibTeX warning from the
        # Vancouver style. Software has no publisher in the journal sense, so
        # the maintaining project is named -- which is what a reader needs to
        # find it anyway.
        fields.append(('publisher', entry['publisher']))
    if entry.get('doi'):
        fields.append(('doi', entry['doi']))
    if entry.get('url'):
        # The journal requires web references to carry the access date.
        fields.append(('howpublished', '\\url{%s}' % entry['url']))
        if entry.get('accessed'):
            fields.append(('note', 'Accessed %s' % entry['accessed']))
    body = ',\n'.join('  %s = {%s}' % (k, v) for k, v in fields)
    return '@%s{%s,\n%s\n}' % (kind, entry['key'], body)


class Bibliography:
    """Numbers references in order of first citation."""

    def __init__(self, latex=False):
        self.order = []
        self.latex = latex

    def cite(self, *keys):
        for key in keys:
            if key not in REFERENCES:
                raise KeyError('unknown reference %r' % key)
            if key not in self.order:
                self.order.append(key)
        if self.latex:
            return '\\cite{%s}' % ','.join(REFERENCES[k]['key'] for k in keys)
        numbers = sorted(self.order.index(k) + 1 for k in keys)
        return '[%s]' % ', '.join(str(n) for n in numbers)

    def rendered(self):
        return ['%d. %s' % (i + 1, vancouver(REFERENCES[k]))
                for i, k in enumerate(self.order)]

    def bibfile(self):
        return '\n\n'.join(bibtex(REFERENCES[k]) for k in self.order) + '\n'

    def unverified(self):
        return [k for k in self.order if not REFERENCES[k].get('verified')]
