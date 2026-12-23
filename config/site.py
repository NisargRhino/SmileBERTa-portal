"""Site-wide facts: the canonical URL, and the title and description per page.

Everything that identifies the site to the outside world lives here. Phase 6
swaps `SITE_URL` for the custom domain, and nothing else has to change:
`scripts/sync_meta.py` rewrites every canonical and Open Graph tag from it.

Tool pages take their description from `config/tools.py` rather than repeating
it, so a tool described once is described everywhere.
"""
import re

from config import tools as T

# The custom domain, live since 2026-12-22. It is the only place the
# deployed hostname is written down for the frontend's metadata: canonicals,
# Open Graph tags, sitemap.xml and robots.txt all derive from it.
SITE_URL = 'https://smileberta.com'

SITE_NAME = 'SmileBERTa'
TWITTER_CARD = 'summary_large_image'

# 1200x630, built from the brand logo by scripts/make_og_image.sh.
OG_IMAGE = 'assets/img/og-cover.png'

# Titles use a pipe, not an em dash. The voice rules ban em dashes, and every
# page title used one as its separator.
TITLE_SUFFIX = ' | SmileBERTa'


# ── Who and where ───────────────────────────────────────────────────────────
# One place for the facts that appear on the About page, the press kit and the
# footer, so a change to a link or a date lands everywhere at once.

FOUNDER_NAME = 'Nisarg Shah'
FOUNDER_ROLE = 'Founder, SmileBERTa'
FOUNDER_EMAIL = 'nisarg.shah@emory.edu'

GITHUB_URL = 'https://github.com/NisargRhino/SmileBERTa-portal'
HUGGINGFACE_URL = 'https://huggingface.co/NisargRhino'
LINKEDIN_URL = 'https://www.linkedin.com/in/nisarg-shah-6b1772317/'

# Exact wording for the backers strip, agreed in the launch brief. It names an
# accelerator cohort and a centre. It does not claim investment, funding or
# endorsement, and it must not be reworded into something that does.
BACKERS_LINE = ('Backed by Techstars Emory Founder Catalyst and the '
                'Emory Hatchery Center for Innovation.')
BACKERS = [
    {'name': 'Techstars', 'style': 'dark'},
    {'name': 'Emory Hatchery Center for Innovation', 'style': 'light'},
]
PROGRAM_NAME = 'Techstars Emory Founder Catalyst'
PROGRAM_WINDOW = 'January to April 2027'
PROGRAM_DEMO_DAY = 'Demo Day in late April 2027'


# Pages that are not tools. Tool pages are generated from the registry below.
# Descriptions are one or two plain sentences, written for a person reading a
# search result or a link preview.
STATIC_PAGES = {
    'index': {
        'title': 'SmileBERTa',
        'suffix': False,
        'description': (
            'Open computational drug-discovery tools that run in your browser. Predict '
            'pharmacophores and fragments, classify compounds, build molecules in 3D and '
            'dock them into protein targets. Free, no install.'),
    },
    'for-labs': {
        'title': 'SmileBERTa for labs',
        'description': (
            'Pooled usage for a research group or teaching lab, with shared projects, '
            'Academy access, and invoicing for departments that cannot pay by card. '
            'Multi-user seats are planned and not built yet.'),
    },
    'metrics': {
        'title': 'Business metrics',
        'description': ('Admin dashboard: signups, activation, retention, revenue and '
                        'margin, each computed from rows that exist.'),
        'noindex': True,
    },
    'academy': {
        'title': 'SmileBERTa Academy',
        'description': (
            'Five courses on computational drug discovery and the research skills around it, '
            'written to be honest about '
            'what these methods can and cannot do. Free to start, with the real tools '
            'embedded in the lessons.'),
    },
    'academy-unit': {
        'title': 'Academy lesson',
        'description': (
            'A SmileBERTa Academy lesson, with an embedded live tool and a short check '
            'at the end.'),
        'noindex': True,
    },
    'academy-mastery': {
        'title': 'Mastery test',
        'description': (
            'The whole-course mastery test. Pass it to earn a certificate with a public '
            'verification page.'),
        'noindex': True,
    },
    'certificate': {
        'title': 'Certificate',
        'description': (
            'Verify a SmileBERTa Academy certificate. Anyone with the code can check it, '
            'which is what makes it worth sharing.'),
        'noindex': True,
    },
    'api': {
        'title': 'API',
        'description': (
            'Call every SmileBERTa tool from a script. Create a key, send it as a bearer '
            'token, and the same endpoints the site uses answer as you, against your '
            'plan’s allowance.'),
    },
    'org': {
        'title': 'Your lab',
        'description': (
            'Invite your group to one Lab plan, pool its limits across every seat, and '
            'see which Academy courses each member has worked through.'),
        # Nothing on this page means anything without an account, and an invite
        # code in the URL is a capability. Neither belongs in an index.
        'noindex': True,
    },
    'library': {
        'title': 'Library',
        'description': (
            'Every conversation with Bert, every saved prompt and every project, kept and '
            'searchable. Export a conversation as Markdown, or rerun a saved prompt with '
            'new values.'),
    },
    'tools': {
        'title': 'Tools',
        'description': (
            'Every tool on SmileBERTa, searchable by name, tag or what it does. '
            'Prediction, docking, building, analysis, search and structure preparation, '
            'all running on CPU or a free public API.'),
    },
    'alphafold': {
        'title': 'AlphaFold Structures',
        'description': (
            'Look up any protein by gene name or UniProt accession and get its AlphaFold '
            'structure, coloured by per-residue confidence. Free, no GPU, no wait.'),
    },
    'liabilities': {
        'title': 'Liability Filters',
        'description': (
            'PAINS, Brenk and NIH structural alerts in one verdict, with synthetic '
            'accessibility and drug-likeness, and the offending substructure highlighted '
            'on the molecule.'),
    },
    'prep': {
        'title': 'Structure Prep',
        'description': (
            'Strip salts, neutralise charges and canonicalise tautomers, then convert '
            'between SMILES, InChI, molblock, PDB and XYZ. Every step reports what it '
            'changed.'),
    },
    'search': {
        'title': 'Similarity Search',
        'description': (
            'Find molecules shaped like yours by Morgan fingerprint, or every molecule '
            'containing a SMARTS substructure, across a labelled set of 8,336 compounds '
            'with their therapeutic classes.'),
    },
    'conformers': {
        'title': 'Conformer Generator',
        'description': (
            'Generate 3D conformers with ETKDG, minimise them with MMFF94 or UFF and '
            'cluster by RMSD so you get distinct shapes. Export the set as SDF.'),
    },
    'matched-pairs': {
        'title': 'Matched Molecular Pairs',
        'description': (
            'Find analogues that share a core with your molecule and differ in exactly '
            'one substituent, and see how that single change moved weight, logP, polar '
            'surface area and hydrogen bonding.'),
    },
    'scaffolds': {
        'title': 'Scaffold Analysis',
        'description': (
            'Bemis-Murcko decomposition over a set of molecules: which ring systems '
            'repeat, which appear once, which differ only by a heteroatom, plus R-group '
            'tables against any core.'),
    },
    'compounds': {
        'title': 'Compound Lookup',
        'description': (
            'Turn a drug name, CAS number or InChIKey into a structure, with formula, '
            'computed properties and synonyms from PubChem. The step that comes before '
            'every other tool here.'),
    },
    'literature': {
        'title': 'Literature Search',
        'description': (
            'Search Europe PMC for papers and preprints on any target, compound or '
            'method, with abstracts and citation counts, and open-access status shown '
            'on every hit.'),
    },
    'trials': {
        'title': 'Clinical Trials',
        'description': (
            'Interventional trials for a drug, target or condition, with phase, status, '
            'enrolment and sponsor, from ClinicalTrials.gov. What was actually tried in '
            'humans, not what was predicted.'),
    },
    'disease-targets': {
        'title': 'Target Validation',
        'description': (
            'Open Targets disease associations for a gene, split by evidence type, with '
            'associations resting on text mining alone flagged as such. The question '
            'that belongs before any docking run.'),
    },
    'domains': {
        'title': 'Protein Domains',
        'description': (
            'InterPro domains, families and superfamilies for a UniProt entry, with '
            'residue boundaries, so a sequence identity figure can be tied to the '
            'region it actually covers.'),
    },
    'structures': {
        'title': 'Structure Finder',
        'description': (
            'Every experimental PDB structure for a UniProt accession, sorted by '
            'resolution, with the ligands bound in each, so docking can start from a '
            'real structure instead of a predicted model.'),
    },
    'tautomers': {
        'title': 'Tautomer Explorer',
        'description': (
            'Enumerate a molecule\'s tautomers and compare the hydrogen-bond donors '
            'and acceptors each presents, because a docking result is only as good as '
            'the tautomer handed to it.'),
    },
    'reactions': {
        'title': 'Reaction Enumerator',
        'description': (
            'Apply amide couplings, Suzuki couplings, reductive aminations and more to '
            'your starting materials, or your own reaction SMARTS, and see the products '
            'with their properties.'),
    },
    'synthesis': {
        'title': 'Synthesisability',
        'description': (
            'Synthetic accessibility and natural-product likeness with the published '
            'basis for each, plus the ring, stereocentre and sp3 counts behind them. '
            'No route is proposed and no yield is predicted.'),
    },
    'overlay': {
        'title': 'Shape Overlay',
        'description': (
            'Overlay two molecules in 3D with Open3DAlign, which matches on MMFF94 '
            'atom type instead of a shared substructure, so it works on compounds '
            'with no scaffold in common.'),
    },
    'isosteres': {
        'title': 'Bioisostere Finder',
        'description': (
            'Literature bioisosteric replacements for the groups present in your '
            'molecule, each with the reason a chemist reaches for it and the paper it '
            'comes from. A cited table, not a model.'),
    },
    'pockets': {
        'title': 'Pocket Finder',
        'description': (
            'fpocket alpha-sphere binding-site detection ranked by druggability, with '
            'the centre and box size for each pocket and the residues lining it, ready '
            'for a docking run.'),
    },
    'interactions': {
        'title': 'Interaction Fingerprint',
        'description': (
            'Turn a docked pose into its residue contacts and compare two poses '
            'residue by residue. Two poses can score alike and touch completely '
            'different parts of the pocket.'),
    },
    'targets': {
        'title': 'Target Lookup',
        'description': (
            'Potencies reported against a target in the literature, each with its assay, '
            'the drugs annotated to it, and its UniProt sequence, features and pairwise '
            'alignment.'),
    },
    'bert': {
        'title': 'Bert, the research agent',
        'description': (
            'Bert runs SmileBERTa’s tools for you. Ask in plain language and he plans '
            'the work, docks compounds, predicts fragments, profiles ADMET and finds the '
            'papers behind a result, showing every tool call as it happens.'),
    },
    'workspace': {
        'title': 'Workspace',
        'description': (
            'Your saved molecules, docking runs, structures and fragment library, in one '
            'place. Everything you keep on SmileBERTa is private to your account.'),
    },
    'learn': {
        'title': 'Learn',
        'description': (
            'The science behind SmileBERTa, explained: chemical language models, '
            'pharmacophores from crystal contacts, docking and scoring, force fields, and '
            'how to read an evaluation page.'),
    },
    'learn-pharmacophore': {
        'title': 'Pharmacophores from crystal contacts',
        'description': (
            'How per-atom interaction labels are read from crystal structures, how the '
            'pocket conditions the prediction, and the zero-parameter baseline that bounds '
            'the task.'),
    },
    'learn-fragmentation': {
        'title': 'How fragment prediction works',
        'description': (
            'A technical walkthrough of SmileBERTa’s fragment model: tokenizers, the '
            'transformer encoder, decoding, and the validation that catches an invalid '
            'answer.'),
    },
    'learn-classification': {
        'title': 'How drug classification works',
        'description': (
            'How SmileBERTa predicts the therapeutic class of a molecule from its SMILES '
            'string, and what the scaffold-split numbers say about when to trust it.'),
    },
    'learn-docking': {
        'title': 'How docking works',
        'description': (
            'Molecular docking with AutoDock Vina explained: receptor and ligand '
            'preparation, the search box, exhaustiveness, reading poses, and validating a '
            'setup by redocking.'),
    },
    'learn-forcefields': {
        'title': 'Force fields and geometry optimisation',
        'description': (
            'How molecular mechanics force fields such as MMFF94 and UFF compute energy, '
            'and how energy minimisation turns a rough structure into a usable geometry.'),
    },
    'benchmark': {
        'title': 'Model benchmark',
        'description': (
            'Scaffold-split evaluation of both SmileBERTa models, per class, including the '
            'cases where they fail. Every model here ships with the page that shows its '
            'limits.'),
    },
    'pricing': {
        'title': 'Pricing',
        'description': (
            'What SmileBERTa costs and what each plan includes. Every tool is free to use '
            'today.'),
    },
    'credits': {
        'title': 'Credits and citations',
        'description': (
            'Every tool, model, dataset and published method SmileBERTa is built on, with '
            'the citation and licence for each. Cite the primary sources for whatever you '
            'used.'),
    },
    'terms': {
        'title': 'Terms and privacy',
        'description': (
            'SmileBERTa’s terms of use and privacy policy: research-only use, what is '
            'stored, and what is never used to train a model.'),
    },
    'login': {
        'title': 'Sign in',
        'description': (
            'Sign in to SmileBERTa, or create a free account to save molecules, docking '
            'runs and structures to your workspace.'),
    },
    'about': {
        'title': 'About',
        'description': (
            'SmileBERTa gives students and small labs the computational chemistry tools that '
            'usually need expensive software. Who built it, why, where it stands, and how to '
            'get your lab set up.'),
    },
    'about-press': {
        'title': 'Press kit',
        'description': (
            'Logo, descriptions, founder bio and headshot for SmileBERTa, ready to use. '
            'Short and long versions of everything.'),
    },
    'admin': {
        'title': 'Admin',
        'description': 'Administration for SmileBERTa.',
        'noindex': True,
    },
}


# Google truncates a description near 160 characters. Longer is not penalised,
# it is simply cut, usually mid-word.
MAX_DESCRIPTION = 160


# Below this a description wastes the space a search result gives it, so it is
# better to carry part of the next sentence than to stop early.
MIN_DESCRIPTION = 110


def trim(text, limit=MAX_DESCRIPTION):
    """Whole sentences up to `limit`, never a cut-off word.

    Taking only complete sentences can stop far too early: a 37-character
    opener followed by a long second sentence would leave most of the space
    unused. When that happens the text is cut at a word boundary instead, with
    an ellipsis so the reader can see it continues.
    """
    text = ' '.join(text.split())
    if len(text) <= limit:
        return text

    whole = ''
    for piece in re.findall(r'[^.!?]*[.!?]', text):
        if len(whole) + len(piece) > limit:
            break
        whole += piece
    whole = whole.strip()
    if len(whole) >= MIN_DESCRIPTION:
        return whole

    head = text[:limit - 1]
    cut = head.rsplit(' ', 1)[0].rstrip(' ,;:.')
    if len(cut) < len(whole):
        return whole or cut + '…'
    return cut + '…'


def page_meta():
    """{slug: {title, description, canonical, noindex}} for every page."""
    out = {}
    for slug, info in STATIC_PAGES.items():
        title = info['title']
        if info.get('suffix', True):
            title += TITLE_SUFFIX
        out[slug] = {
            'title': title,
            'description': trim(info['description']),
            'noindex': info.get('noindex', False),
        }
    for t in T.TOOLS:
        # The card paragraph is the fullest honest description of a tool that
        # already exists, so the link preview reuses its opening sentences
        # rather than inventing a second description that can drift from it.
        out[t['slug']] = {
            'title': t['name'] + TITLE_SUFFIX,
            'description': trim(t['long']),
            'noindex': not t['enabled'],
        }
    return out


def canonical(slug):
    """The absolute URL a page should declare as its own."""
    if slug == 'index':
        return SITE_URL + '/'
    return '%s/%s' % (SITE_URL, slug)


def indexable_slugs():
    """Slugs that belong in sitemap.xml."""
    return sorted(s for s, m in page_meta().items() if not m['noindex'])
