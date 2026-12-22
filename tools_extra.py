"""Phase 7 tools. Every one of these is CPU-only or a free public API.

The rule from the launch brief: nothing that needs a GPU, nothing that adds a
recurring cost. Where a structure is needed, fetch a precomputed one rather
than predicting it.

Each function returns plain dicts and raises ToolError with a message meant
for a person. Nothing here imports Flask, so it is testable on its own.
"""
import os
import sys

import requests
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem import FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize

USER_AGENT = 'SmileBERTa/2.0 (research platform; +https://smileberta.com)'
TIMEOUT = 30


class ToolError(Exception):
    """Something the user can act on, not a crash."""


# ── Synthetic accessibility ─────────────────────────────────────────────────
# sascorer ships inside the RDKit wheel's Contrib directory rather than the
# importable package, so it is loaded defensively: a missing file means the
# score is omitted, never that the whole panel fails.
_sa = {'mod': None, 'tried': False}


def _sascorer():
    if not _sa['tried']:
        _sa['tried'] = True
        try:
            from rdkit.Chem import RDConfig
            path = os.path.join(RDConfig.RDContribDir, 'SA_Score')
            if path not in sys.path:
                sys.path.append(path)
            import sascorer                      # noqa: PLC0415
            _sa['mod'] = sascorer
        except Exception:
            _sa['mod'] = None
    return _sa['mod']


def _mol(smiles):
    if not smiles or not str(smiles).strip():
        raise ToolError('Give me a SMILES string.')
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ToolError('That SMILES string could not be parsed by RDKit.')
    return mol


# ── 1. AlphaFold structure fetch ────────────────────────────────────────────
# The AlphaFold Protein Structure Database is a free public API over 200M+
# predicted structures. Fetching one costs nothing and needs no GPU, which is
# the whole reason this is a tool here rather than a model we run.

ALPHAFOLD_API = 'https://alphafold.ebi.ac.uk/api/prediction/'
UNIPROT_SEARCH = 'https://rest.uniprot.org/uniprotkb/search'

# pLDDT is a per-residue confidence, not a quality score for the whole model.
# These are the bands the AlphaFold authors define, and the viewer colours by
# them so nobody reads a disordered loop as a solved structure.
PLDDT_BANDS = [
    (90, 100, 'Very high', '#0053D6', 'Backbone and side chains both reliable'),
    (70, 90, 'Confident', '#65CBF3', 'Backbone reliable, side chains less so'),
    (50, 70, 'Low', '#FFDB13', 'Treat with caution, often flexible'),
    (0, 50, 'Very low', '#FF7D45', 'Likely disordered, do not interpret'),
]


def alphafold_lookup(query):
    """Resolve a gene name or protein name to UniProt accessions.

    Accepts an accession directly, so a user who knows it skips the search.
    """
    q = (query or '').strip()
    if not q:
        raise ToolError('Give me a UniProt accession, a gene name or a protein name.')

    # An accession looks like P00533 or A0A0B4J2F0; try it as-is first.
    if 2 <= len(q) <= 12 and q[0].isalpha() and any(c.isdigit() for c in q):
        return [{'accession': q.upper(), 'name': q.upper(), 'gene': None,
                 'organism': None, 'exact': True}]

    try:
        r = requests.get(UNIPROT_SEARCH, timeout=TIMEOUT,
                         headers={'User-Agent': USER_AGENT},
                         params={'query': q, 'format': 'json', 'size': 8,
                                 'fields': 'accession,id,protein_name,gene_names,organism_name'})
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        raise ToolError('Could not reach UniProt: %s' % e) from e

    out = []
    for item in data.get('results', [])[:8]:
        desc = (item.get('proteinDescription') or {}).get('recommendedName') or {}
        genes = item.get('genes') or []
        out.append({
            'accession': item.get('primaryAccession'),
            'name': (desc.get('fullName') or {}).get('value') or item.get('uniProtkbId'),
            'gene': ((genes[0].get('geneName') or {}).get('value') if genes else None),
            'organism': (item.get('organism') or {}).get('scientificName'),
            'exact': False,
        })
    if not out:
        raise ToolError('No UniProt entry matched %r.' % q)
    return out


def alphafold_structure(accession):
    """The predicted structure plus its per-residue confidence."""
    acc = (accession or '').strip().upper()
    if not acc:
        raise ToolError('Give me a UniProt accession.')
    try:
        r = requests.get(ALPHAFOLD_API + acc, timeout=TIMEOUT,
                         headers={'User-Agent': USER_AGENT})
    except requests.RequestException as e:
        raise ToolError('Could not reach the AlphaFold database: %s' % e) from e
    if r.status_code == 404:
        raise ToolError('AlphaFold has no predicted structure for %s.' % acc)
    if not r.ok:
        raise ToolError('AlphaFold returned %d for %s.' % (r.status_code, acc))

    entries = r.json()
    if not entries:
        raise ToolError('AlphaFold has no predicted structure for %s.' % acc)
    entry = entries[0]

    pdb_url = entry.get('pdbUrl')
    pdb_text = None
    if pdb_url:
        try:
            pr = requests.get(pdb_url, timeout=TIMEOUT, headers={'User-Agent': USER_AGENT})
            if pr.ok:
                pdb_text = pr.text
        except requests.RequestException:
            pdb_text = None
    if not pdb_text:
        raise ToolError('AlphaFold listed %s but its structure file could not be fetched.' % acc)

    plddt = _plddt_from_pdb(pdb_text)
    return {
        'accession': acc,
        'uniprot_id': entry.get('uniprotId'),
        'description': entry.get('uniprotDescription'),
        'organism': entry.get('organismScientificName'),
        'gene': entry.get('gene'),
        'sequence_length': entry.get('uniprotEnd'),
        'model_version': entry.get('latestVersion'),
        'created': entry.get('modelCreatedDate'),
        'pdb': pdb_text,
        'pdb_url': pdb_url,
        'cif_url': entry.get('cifUrl'),
        'pae_url': entry.get('paeImageUrl'),
        'plddt': plddt,
        'bands': [{'min': lo, 'max': hi, 'label': lab, 'colour': col, 'meaning': why}
                  for lo, hi, lab, col, why in PLDDT_BANDS],
        'is_prediction': True,
    }


def _plddt_from_pdb(pdb_text):
    """AlphaFold stores pLDDT in the B-factor column, one value per residue."""
    per_residue = {}
    for line in pdb_text.splitlines():
        if not line.startswith('ATOM'):
            continue
        try:
            resi = int(line[22:26])
            b = float(line[60:66])
        except (ValueError, IndexError):
            continue
        per_residue[resi] = b
    if not per_residue:
        return {'mean': None, 'residues': 0, 'distribution': {}}

    values = list(per_residue.values())
    dist = {}
    for lo, hi, label, _c, _w in PLDDT_BANDS:
        n = sum(1 for v in values if lo <= v < hi or (hi == 100 and v == 100))
        dist[label] = {'residues': n, 'percent': round(100.0 * n / len(values), 1)}
    return {
        'mean': round(sum(values) / len(values), 1),
        'min': round(min(values), 1),
        'max': round(max(values), 1),
        'residues': len(values),
        'distribution': dist,
    }


# ── 2. Structure preparation and standardisation ────────────────────────────
# Unglamorous and used constantly: salt stripping, charge neutralisation,
# tautomer canonicalisation and format conversion.

def standardize(smiles, steps=None):
    """Clean a structure, reporting what each step actually changed.

    The report matters more than the result. A silent standardiser that
    quietly drops the active component of a salt is how people lose a
    molecule without noticing.
    """
    want = set(steps or ['salts', 'charges', 'tautomer', 'fragments'])
    mol = _mol(smiles)
    original = Chem.MolToSmiles(mol)
    log = []

    def note(step, before, after, detail=''):
        changed = before != after
        log.append({'step': step, 'changed': changed, 'before': before,
                    'after': after, 'detail': detail})

    try:
        cleaned = rdMolStandardize.Cleanup(mol)
        note('cleanup', original, Chem.MolToSmiles(cleaned),
             'Sanitise, fix valences, normalise functional groups')
        mol = cleaned
    except Exception as e:
        raise ToolError('RDKit could not clean that structure: %s' % e) from e

    if 'fragments' in want or 'salts' in want:
        before = Chem.MolToSmiles(mol)
        parent = rdMolStandardize.FragmentParent(mol)
        if parent is not None:
            mol = parent
        removed = before.count('.') - Chem.MolToSmiles(mol).count('.')
        note('strip_salts', before, Chem.MolToSmiles(mol),
             'Keep the largest organic fragment'
             + (' (%d fragment(s) removed)' % removed if removed > 0 else ''))

    if 'charges' in want:
        before = Chem.MolToSmiles(mol)
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        note('neutralise', before, Chem.MolToSmiles(mol),
             'Neutralise charges where a proton can be added or removed')

    if 'tautomer' in want:
        before = Chem.MolToSmiles(mol)
        try:
            enumerator = rdMolStandardize.TautomerEnumerator()
            mol = enumerator.Canonicalize(mol)
            note('tautomer', before, Chem.MolToSmiles(mol),
                 'Pick the canonical tautomer so two drawings of one molecule match')
        except Exception as e:
            note('tautomer', before, before, 'Skipped: %s' % e)

    final = Chem.MolToSmiles(mol)
    return {
        'input': original,
        'output': final,
        'changed': final != original,
        'steps': log,
        'inchikey': Chem.MolToInchiKey(mol),
        'formula': rdMolDescriptors.CalcMolFormula(mol),
    }


FORMATS = ('smiles', 'inchi', 'inchikey', 'molblock', 'pdb', 'xyz')


def convert(smiles, fmt='molblock', embed=True):
    """Format conversion, with 3D coordinates where the format needs them."""
    fmt = (fmt or 'molblock').lower()
    if fmt not in FORMATS:
        raise ToolError('Unknown format %r. One of: %s' % (fmt, ', '.join(FORMATS)))
    mol = _mol(smiles)

    if fmt == 'smiles':
        return {'format': fmt, 'text': Chem.MolToSmiles(mol)}
    if fmt == 'inchi':
        return {'format': fmt, 'text': Chem.MolToInchi(mol)}
    if fmt == 'inchikey':
        return {'format': fmt, 'text': Chem.MolToInchiKey(mol)}

    work = Chem.AddHs(mol)
    if embed or fmt in ('pdb', 'xyz'):
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xC0FFEE
        if AllChem.EmbedMolecule(work, params) != 0:
            raise ToolError('Could not generate 3D coordinates for that molecule.')
        try:
            AllChem.MMFFOptimizeMolecule(work, maxIters=500)
        except Exception:
            pass                                  # geometry is still usable

    if fmt == 'molblock':
        return {'format': fmt, 'text': Chem.MolToMolBlock(work)}
    if fmt == 'pdb':
        return {'format': fmt, 'text': Chem.MolToPDBBlock(work)}
    if fmt == 'xyz':
        return {'format': fmt, 'text': Chem.MolToXYZBlock(work)}
    raise ToolError('Unknown format %r' % fmt)


# ── 3. Liability filters ────────────────────────────────────────────────────
# PAINS, Brenk and NIH alerts from RDKit's own catalogs, plus synthetic
# accessibility and QED, in one red/amber/green panel.

_CATALOGS = {
    'PAINS': FilterCatalogParams.FilterCatalogs.PAINS,
    'Brenk': FilterCatalogParams.FilterCatalogs.BRENK,
    'NIH': FilterCatalogParams.FilterCatalogs.NIH,
}
_catalog_cache = {}


def _catalog(name):
    if name not in _catalog_cache:
        params = FilterCatalogParams()
        params.AddCatalog(_CATALOGS[name])
        _catalog_cache[name] = FilterCatalog.FilterCatalog(params)
    return _catalog_cache[name]


def _matched_atoms(entry, mol):
    """Atom indices a catalog entry matched, for highlighting.

    RDKit exposes this as FilterMatch.atomPairs, each pair being
    (query index, molecule index). Older and newer builds have moved this
    attribute around, so the SMARTS pattern is re-matched as a fallback
    rather than silently returning nothing: an alert nobody can see on the
    molecule is close to useless.
    """
    atoms = set()
    try:
        for fm in entry.GetFilterMatches(mol):
            pairs = getattr(fm, 'atomPairs', None)
            if pairs:
                atoms.update(int(p[1]) for p in pairs)
                continue
            pattern = fm.filterMatch.GetPattern()
            for hit in mol.GetSubstructMatches(pattern):
                atoms.update(int(a) for a in hit)
    except Exception:
        return []
    return sorted(atoms)


def liabilities(smiles):
    """Structural alerts and tractability, with the matched atoms returned.

    Every alert carries the atom indices it matched, so the UI can highlight
    the offending substructure rather than just naming it. An alert you
    cannot see on the molecule is hard to act on.
    """
    mol = _mol(smiles)
    alerts = []
    for name in _CATALOGS:
        try:
            cat = _catalog(name)
            for entry in cat.GetMatches(mol):
                alerts.append({'family': name,
                               'name': entry.GetDescription(),
                               'atoms': _matched_atoms(entry, mol)})
        except Exception:
            continue

    qed = round(float(QED.qed(mol)), 3)
    sa = None
    scorer = _sascorer()
    if scorer is not None:
        try:
            sa = round(float(scorer.calculateScore(mol)), 2)
        except Exception:
            sa = None

    mw = round(float(Descriptors.MolWt(mol)), 2)
    logp = round(float(Crippen.MolLogP(mol)), 2)
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))

    # Red, amber or green.
    #
    # The three catalogs do not carry equal weight and must not be summed.
    # PAINS identifies compounds that interfere with assays, which is a real
    # reason to distrust a screening hit. Brenk and NIH are advisory lists
    # about groups the authors would avoid in a lead series, and plenty of
    # marketed drugs trigger them: aspirin matches the Brenk ester alert.
    # Treating any single advisory match as a red light would flag half the
    # pharmacopoeia and teach people to ignore the panel.
    pains = [a for a in alerts if a['family'] == 'PAINS']
    advisory = [a for a in alerts if a['family'] != 'PAINS']

    reasons = []
    if pains:
        reasons.append('%d PAINS alert%s (frequent assay interference)'
                       % (len(pains), '' if len(pains) == 1 else 's'))
    if sa is not None and sa > 6:
        reasons.append('synthetic accessibility %.1f (hard to make)' % sa)
    if qed < 0.34:
        reasons.append('QED %.2f (low drug-likeness)' % qed)

    amber = []
    if advisory:
        families = sorted({a['family'] for a in advisory})
        amber.append('%d advisory alert%s (%s)'
                     % (len(advisory), '' if len(advisory) == 1 else 's',
                        ', '.join(families)))
    if sa is not None and 4.5 < sa <= 6:
        amber.append('synthetic accessibility %.1f' % sa)
    if 0.34 <= qed < 0.5:
        amber.append('QED %.2f' % qed)
    if mw > 500:
        amber.append('molecular weight %.0f' % mw)
    if logp > 5:
        amber.append('cLogP %.1f' % logp)

    verdict = 'red' if reasons else ('amber' if amber else 'green')
    return {
        'smiles': Chem.MolToSmiles(mol),
        'verdict': verdict,
        'reasons': reasons,
        'cautions': amber,
        'alerts': alerts,
        'alert_count': len(alerts),
        'scores': {'qed': qed, 'sa_score': sa, 'molecular_weight': mw,
                   'log_p': logp, 'tpsa': tpsa, 'rotatable_bonds': rotb,
                   'hbd': hbd, 'hba': hba},
        'sa_available': sa is not None,
    }


# ── 4. Similarity and substructure search ───────────────────────────────────
# Fingerprint search over a local set. The set is small and is named in the
# response: calling a few thousand compounds "a database" would be a lie.

# Canonical SMILES strings and fingerprints, never the parsed molecules.
#
# Retaining 8,336 RDKit Mol objects measured at 246 MB resident, on a service
# that idles near 404 MB against a 512 MB tier: the first similarity search in
# production would have taken the whole API down. Strings plus fingerprints are
# a few megabytes, and the handful of molecules a query actually needs are
# parsed on demand and thrown away.
_library = {'smiles': None, 'names': None, 'fps': None, 'source': None}


def _load_library(path, limit=20000):
    """Build the searchable set once, from a CSV of SMILES already in the repo."""
    if _library['smiles'] is not None:
        return
    import csv
    smiles, names, fps = [], [], []
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            reader = csv.reader(fh)
            header = next(reader, None) or []
            idx = 0
            for i, col in enumerate(header):
                if 'smile' in col.lower():
                    idx = i
                    break
            # 'tags' is the therapeutic class in this repo's own set, which
            # makes a hit far more informative than a bare structure.
            name_idx = next((i for i, c in enumerate(header)
                             if c.lower() in ('name', 'drug', 'compound', 'title', 'tags')), None)
            for row in reader:
                if len(row) <= idx:
                    continue
                smi = (row[idx] or '').strip()
                if not smi:
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                # The fingerprint is taken here and the molecule released, so
                # peak memory is one molecule rather than the whole set.
                fps.append(gen.GetFingerprint(m))
                smiles.append(Chem.MolToSmiles(m))
                names.append(row[name_idx].strip() if name_idx is not None
                             and len(row) > name_idx else None)
                if len(smiles) >= limit:
                    break
    except OSError as e:
        raise ToolError('The reference set could not be read: %s' % e) from e
    if not smiles:
        # Distinguish the two ways this fails. An empty read of a file that is
        # plainly there happens on a contended network filesystem, and reporting
        # it as "no readable SMILES" sends the reader looking at the chemistry
        # instead of at the disk.
        try:
            size = os.path.getsize(path)
        except OSError:
            size = None
        if size:
            raise ToolError(
                'The reference set at %s is %d bytes on disk but read as empty '
                'or unparseable. If this is a network or synced filesystem, the '
                'read may have failed rather than the data being bad.'
                % (os.path.basename(path), size))
        raise ToolError('The reference set contained no readable SMILES.')
    _library['smiles'] = smiles
    _library['names'] = names
    _library['fps'] = fps
    _library['source'] = os.path.basename(path)


def _library_pairs():
    """(canonical smiles, name) for every entry, in fingerprint order."""
    return zip(_library['smiles'], _library['names'])


def similarity_search(smiles, library_path, top=20, threshold=0.3):
    """Nearest neighbours by Morgan fingerprint Tanimoto."""
    from rdkit import DataStructs
    _load_library(library_path)
    query = _mol(smiles)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    qfp = gen.GetFingerprint(query)
    sims = DataStructs.BulkTanimotoSimilarity(qfp, _library['fps'])

    hits = []
    for (smi, name), score in zip(_library_pairs(), sims):
        if score < threshold:
            continue
        hits.append({'smiles': smi, 'name': name,
                     'similarity': round(float(score), 3)})
    hits.sort(key=lambda h: -h['similarity'])
    return {
        'query': Chem.MolToSmiles(query),
        'hits': hits[:max(1, min(int(top), 100))],
        'searched': len(_library['fps']),
        'source': _library['source'],
        'threshold': threshold,
        'method': 'Morgan fingerprint, radius 2, 2048 bits, Tanimoto similarity',
    }


def substructure_search(smarts, library_path, top=50):
    """Exact substructure match over the same set, by SMARTS."""
    _load_library(library_path)
    pattern = Chem.MolFromSmarts((smarts or '').strip()) if smarts else None
    if pattern is None:
        raise ToolError('That SMARTS pattern could not be parsed.')
    hits = []
    # Each molecule is parsed, tested and released. Keeping the whole set
    # parsed is what made this tool a memory problem.
    for smi, name in _library_pairs():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.HasSubstructMatch(pattern):
            hits.append({'smiles': smi, 'name': name,
                         'matches': len(mol.GetSubstructMatches(pattern))})
            if len(hits) >= max(1, min(int(top), 200)):
                break
    return {'pattern': smarts, 'hits': hits, 'searched': len(_library['smiles']),
            'source': _library['source']}
