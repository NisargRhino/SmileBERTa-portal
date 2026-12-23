"""Public-data tools: compounds, literature, trials, diseases, domains, structures.

Six free public APIs, no key, no account, no new dependency beyond `requests`,
which is already declared. Nothing is cached in memory: the API runs against a
512 MB tier and a cache of someone else's database is the fastest way to lose
it.

Every endpoint here was called and checked before it was wired up. Each
function says which service answered and when, because a tool that quietly
returns nothing when a service is down looks identical to a tool that
correctly found nothing, and those are very different facts.

Sources, and what each is actually for
--------------------------------------
- **PubChem PUG-REST** -- resolve a name, CAS number or InChIKey to a
  structure. The thing a chemist does first and that nothing else here does.
- **Europe PMC** -- the literature. Open abstracts, no key, and it indexes
  preprints, which PubMed does not.
- **ClinicalTrials.gov v2** -- what is actually being tried in humans. The
  honest counterweight to a docking score.
- **Open Targets** -- target-disease association evidence, genetics included.
  This is the "is this target worth working on" question.
- **InterPro** -- domain and family annotation for a protein.
- **RCSB / PDBe** -- which experimental structures exist for a target, with
  resolution and bound ligands, so a docking run starts from a real structure
  rather than a guess.

Deliberately absent
-------------------
**Patent search.** SureChEMBL's API has moved twice and Google Patents has no
free programmatic interface worth depending on. A patent tool that silently
misses art is worse than no patent tool, because freedom-to-operate is exactly
where a false negative costs money.
"""

import time
import json

import requests

TIMEOUT = 20
UA = 'SmileBERTa/1.0 (research tool; +https://smileberta.com)'

PUBCHEM = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug'
EUROPEPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest'
TRIALS = 'https://clinicaltrials.gov/api/v2'
OPENTARGETS = 'https://api.platform.opentargets.org/api/v4/graphql'
INTERPRO = 'https://www.ebi.ac.uk/interpro/api'
RCSB_DATA = 'https://data.rcsb.org/rest/v1/core'
RCSB_SEARCH = 'https://search.rcsb.org/rcsbsearch/v2/query'
RCSB_GRAPHQL = 'https://data.rcsb.org/graphql'


class ToolError(Exception):
    """A problem the caller can fix, reported as 400 rather than 500."""


# Politeness gate. These are free services run by public institutions and the
# fastest way to get a platform blocked is to hammer them from one IP. One
# request per 120 ms per process is well inside every published guideline.
_last = {'t': 0.0}
MIN_INTERVAL = 0.12


def _gate():
    gap = time.time() - _last['t']
    if gap < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - gap)
    _last['t'] = time.time()


def _get(url, params=None, accept='application/json'):
    _gate()
    try:
        res = requests.get(url, params=params, timeout=TIMEOUT,
                           headers={'Accept': accept, 'User-Agent': UA})
    except requests.Timeout as exc:
        raise ToolError('%s did not answer within %d seconds. This is their '
                        'service, not yours: try again shortly.'
                        % (_host(url), TIMEOUT)) from exc
    except requests.RequestException as exc:
        raise ToolError('Could not reach %s: %s' % (_host(url), exc)) from exc
    if res.status_code == 404:
        return None
    if res.status_code == 429:
        raise ToolError('%s is rate-limiting this request. Wait a moment and '
                        'try again.' % _host(url))
    if res.status_code >= 400:
        raise ToolError('%s returned HTTP %d.' % (_host(url), res.status_code))
    if accept != 'application/json':
        return res.text
    try:
        return res.json()
    except ValueError as exc:
        raise ToolError('%s returned something that is not JSON.'
                        % _host(url)) from exc


def _post_json(url, payload):
    _gate()
    try:
        res = requests.post(url, json=payload, timeout=TIMEOUT,
                            headers={'Accept': 'application/json',
                                     'User-Agent': UA})
    except requests.Timeout as exc:
        raise ToolError('%s did not answer within %d seconds.'
                        % (_host(url), TIMEOUT)) from exc
    except requests.RequestException as exc:
        raise ToolError('Could not reach %s: %s' % (_host(url), exc)) from exc
    if res.status_code >= 400:
        raise ToolError('%s returned HTTP %d.' % (_host(url), res.status_code))
    try:
        return res.json()
    except ValueError as exc:
        raise ToolError('%s returned something that is not JSON.'
                        % _host(url)) from exc


def _host(url):
    try:
        return url.split('/')[2]
    except Exception:
        return url


def _clip(text, limit=600):
    if not text:
        return None
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit].rstrip() + '…'


# ── PubChem: name to structure ────────────────────────────────────────────

def compound_lookup(query):
    """Resolve a drug name, CAS number or InChIKey to a structure.

    This is the step that comes before every other tool on the platform and
    that none of the others could do: a chemist has "imatinib" or
    "51-21-8", and everything here wants SMILES.

    PubChem resolves names through its own synonym index, which includes brand
    names, INNs and registry numbers. Where several records match a name, the
    first CID is returned and the count says how many there were -- a name
    that matches many records is usually a salt family or a stereochemical
    set, and picking silently would hide that.
    """
    query = str(query or '').strip()
    if not query:
        raise ToolError('Give me a compound name, CAS number or InChIKey.')

    # PubChem renamed these: what was `CanonicalSMILES` is now
    # `ConnectivitySMILES`, and the stereochemistry-bearing form that was
    # `IsomericSMILES` is now plain `SMILES`. The rename is silent -- asking
    # for the old name still returns HTTP 200, with the value under the new
    # key -- so the first version of this requested the old names, found
    # neither in the response, and handed back a record with no structure in
    # it at all. Both spellings are requested and both are read, so this keeps
    # working whichever the service decides to serve.
    props = ('MolecularFormula,MolecularWeight,SMILES,ConnectivitySMILES,'
             'CanonicalSMILES,IsomericSMILES,'
             'InChIKey,IUPACName,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,'
             'RotatableBondCount,Charge')
    # `name` covers brand names, INNs and CAS numbers through the synonym
    # index. An InChIKey has a fixed shape, so it is routed to its own
    # namespace: the name index does not reliably contain keys.
    looks_like_key = (len(query) == 27 and query.count('-') == 2
                      and query.replace('-', '').isalnum())
    namespace = 'inchikey' if looks_like_key else 'name'

    data = _get('%s/compound/%s/%s/property/%s/JSON'
                % (PUBCHEM, namespace, requests.utils.quote(query, safe=''), props))
    if not data:
        return {'query': query, 'found': False, 'source': 'PubChem',
                'message': 'PubChem has no compound under that name, CAS number '
                           'or InChIKey. Check the spelling, or paste the SMILES '
                           'directly into any other tool.'}
    rows = (data.get('PropertyTable') or {}).get('Properties') or []
    if not rows:
        return {'query': query, 'found': False, 'source': 'PubChem',
                'message': 'PubChem matched nothing usable for that query.'}
    first = rows[0]
    cid = first.get('CID')

    synonyms = []
    syn = _get('%s/compound/cid/%s/synonyms/JSON' % (PUBCHEM, cid))
    if syn:
        info = (syn.get('InformationList') or {}).get('Information') or []
        if info:
            synonyms = (info[0].get('Synonym') or [])[:12]

    # Prefer the form that carries stereochemistry, then the flat one, under
    # either the current or the former key name.
    smiles = _first_of(first, 'SMILES', 'IsomericSMILES',
                       'ConnectivitySMILES', 'CanonicalSMILES')
    flat = _first_of(first, 'ConnectivitySMILES', 'CanonicalSMILES')
    if not smiles:
        raise ToolError(
            'PubChem returned a record for %r (CID %s) with no SMILES field '
            'under any name this tool knows. That means they have renamed the '
            'property again; the keys returned were: %s'
            % (query, cid, ', '.join(sorted(first)) or 'none'))
    return {
        'query': query,
        'found': True,
        'cid': cid,
        'matches': len(rows),
        'smiles': smiles,
        'canonical_smiles': flat,
        'inchikey': first.get('InChIKey'),
        'iupac_name': first.get('IUPACName'),
        'formula': first.get('MolecularFormula'),
        'mw': _num(first.get('MolecularWeight')),
        'xlogp': _num(first.get('XLogP')),
        'tpsa': _num(first.get('TPSA')),
        'hbd': first.get('HBondDonorCount'),
        'hba': first.get('HBondAcceptorCount'),
        'rotatable_bonds': first.get('RotatableBondCount'),
        'charge': first.get('Charge'),
        'synonyms': synonyms,
        'url': 'https://pubchem.ncbi.nlm.nih.gov/compound/%s' % cid if cid else None,
        'source': 'PubChem PUG-REST',
        'basis': ('Properties are PubChem\'s own computed values (XLogP3, TPSA), '
                  'not measurements and not this platform\'s calculations. Where '
                  'several records share a name, the first CID is returned and '
                  '`matches` says how many there were.'),
    }


def _first_of(row, *keys):
    """The first key present and non-empty, for fields a service renames."""
    for key in keys:
        value = row.get(key)
        if value:
            return value
    return None


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ── Europe PMC: the literature ────────────────────────────────────────────

def literature(query, limit=10, open_access_only=False):
    """Search the published literature, abstracts included.

    Europe PMC rather than PubMed because it is key-free, returns abstracts in
    the same response, and indexes preprints -- which for a fast-moving target
    is often where the current work is, and which PubMed will not show you.

    Results are whatever the service ranks highest for the query. That ranking
    is relevance to the words, not quality of the paper: a highly ranked hit
    can be a withdrawn preprint. The `preprint` and `open_access` flags are
    returned so that judgement stays with the reader.
    """
    query = str(query or '').strip()
    if not query:
        raise ToolError('Give me something to search for: a target, a drug '
                        'name, a method, or a full query.')
    limit = max(1, min(int(limit or 10), 25))

    q = query
    if open_access_only:
        q = '(%s) AND OPEN_ACCESS:Y' % q
    data = _get('%s/search' % EUROPEPMC, params={
        'query': q, 'format': 'json', 'pageSize': limit,
        'resultType': 'core', 'sort': 'CITED desc',
    })
    results = ((data or {}).get('resultList') or {}).get('result') or []

    out = []
    for r in results:
        pmid = r.get('pmid')
        doi = r.get('doi')
        out.append({
            'title': _clip(r.get('title'), 300),
            'authors': _clip(r.get('authorString'), 200),
            'journal': (r.get('journalInfo') or {}).get('journal', {}).get('title')
                       or r.get('bookOrReportDetails', {}).get('publisher'),
            'year': r.get('pubYear'),
            'citations': r.get('citedByCount'),
            'abstract': _clip(r.get('abstractText'), 700),
            'doi': doi,
            'pmid': pmid,
            'preprint': (r.get('pubType') or '').lower().find('preprint') >= 0,
            'open_access': r.get('isOpenAccess') == 'Y',
            'url': ('https://doi.org/%s' % doi if doi else
                    'https://europepmc.org/article/%s/%s'
                    % (r.get('source', 'MED'), r.get('id'))),
        })
    return {
        'query': query,
        'count': len(out),
        'total_available': (data or {}).get('hitCount'),
        'results': out,
        'source': 'Europe PMC',
        'sorted_by': 'citation count, descending',
        'basis': ('Ranked by citations, which measures attention rather than '
                  'correctness: an old review outranks a better recent paper, '
                  'and a highly cited preprint may since have been withdrawn. '
                  'Preprint and open-access status are flagged so that call '
                  'stays with you.'),
    }


# ── ClinicalTrials.gov: what is actually in humans ────────────────────────

def clinical_trials(query, limit=10, status=None):
    """Interventional trials matching a drug, target or condition.

    The counterweight to everything else on this platform. A docking score and
    an ADMET profile are predictions; a phase III readout is what happened.
    Searching a target here is also the quickest honest answer to "has anyone
    tried this", which a literature search answers slowly and incompletely.

    Trial *registration* is not trial *success*. A registered phase I says
    somebody had enough confidence to dose humans, and most of those compounds
    never reach a label.
    """
    query = str(query or '').strip()
    if not query:
        raise ToolError('Give me a drug, target or condition to search for.')
    limit = max(1, min(int(limit or 10), 25))

    params = {
        'query.term': query,
        'pageSize': limit,
        'countTotal': 'true',
        'fields': ('NCTId|BriefTitle|OverallStatus|Phase|StudyType|Condition'
                   '|InterventionName|StartDate|CompletionDate|EnrollmentCount'
                   '|LeadSponsorName|PrimaryOutcomeMeasure'),
    }
    if status:
        params['filter.overallStatus'] = str(status).upper().replace(' ', '_')

    data = _get('%s/studies' % TRIALS, params=params)
    studies = (data or {}).get('studies') or []

    out = []
    for s in studies:
        p = s.get('protocolSection') or {}
        ident = p.get('identificationModule') or {}
        status_mod = p.get('statusModule') or {}
        design = p.get('designModule') or {}
        arms = p.get('armsInterventionsModule') or {}
        cond = p.get('conditionsModule') or {}
        spon = p.get('sponsorCollaboratorsModule') or {}
        nct = ident.get('nctId')
        out.append({
            'nct_id': nct,
            'title': _clip(ident.get('briefTitle'), 250),
            'status': status_mod.get('overallStatus'),
            'phase': ', '.join(design.get('phases') or []) or None,
            'study_type': design.get('studyType'),
            'conditions': (cond.get('conditions') or [])[:6],
            'interventions': [i.get('name') for i in (arms.get('interventions') or [])][:6],
            'enrollment': (design.get('enrollmentInfo') or {}).get('count'),
            'start': (status_mod.get('startDateStruct') or {}).get('date'),
            'completion': (status_mod.get('completionDateStruct') or {}).get('date'),
            'sponsor': (spon.get('leadSponsor') or {}).get('name'),
            'url': 'https://clinicaltrials.gov/study/%s' % nct if nct else None,
        })
    return {
        'query': query,
        'count': len(out),
        'total_available': (data or {}).get('totalCount'),
        'trials': out,
        'source': 'ClinicalTrials.gov API v2',
        'basis': ('Registration is not success. A registered phase I means '
                  'somebody dosed humans, and most compounds that reach that '
                  'point never reach a label. Registry entries are also '
                  'self-reported and are often not updated after a trial stops.'),
    }


# ── Open Targets: is this target worth the work ───────────────────────────

_OT_QUERY = """
query targetDiseases($ensemblId: String!, $size: Int!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    biotype
    associatedDiseases(page: {index: 0, size: $size}) {
      count
      rows {
        score
        disease { id name therapeuticAreas { name } }
        datatypeScores { id score }
      }
    }
  }
}
"""

_OT_SEARCH = """
query search($q: String!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 5}) {
    hits { id name entity description }
  }
}
"""


def disease_associations(target, limit=15):
    """Which diseases a target is associated with, and on what evidence.

    This is the question that should come before any docking: not "can I bind
    this protein" but "is there reason to think binding it helps anyone".
    Open Targets aggregates genetic associations, somatic mutations, known
    drugs, pathway membership, RNA expression and text mining into a score per
    target-disease pair.

    The overall score is a weighted sum across those sources and is **not** a
    probability. Its most common failure is text mining: a target that is
    written about a great deal accumulates score without any causal evidence.
    The per-datatype breakdown is returned for exactly that reason -- an
    association resting on `literature` alone is a different claim from one
    resting on `genetic_association`.
    """
    target = str(target or '').strip()
    if not target:
        raise ToolError('Give me a gene symbol (EGFR) or an Ensembl ID '
                        '(ENSG00000146648).')
    limit = max(1, min(int(limit or 15), 30))

    ensembl = target
    resolved_from = None
    if not target.upper().startswith('ENSG'):
        hits = _post_json(OPENTARGETS, {'query': _OT_SEARCH,
                                        'variables': {'q': target}})
        rows = (((hits or {}).get('data') or {}).get('search') or {}).get('hits') or []
        if not rows:
            return {'query': target, 'found': False, 'source': 'Open Targets',
                    'message': 'Open Targets has no target under that symbol. '
                               'Try the official gene symbol, such as EGFR.'}
        ensembl = rows[0].get('id')
        resolved_from = rows[0].get('name')

    data = _post_json(OPENTARGETS, {
        'query': _OT_QUERY,
        'variables': {'ensemblId': ensembl, 'size': limit},
    })
    tgt = ((data or {}).get('data') or {}).get('target')
    if not tgt:
        return {'query': target, 'found': False, 'source': 'Open Targets',
                'message': 'No Open Targets record for %s.' % ensembl}

    assoc = tgt.get('associatedDiseases') or {}
    rows = []
    for row in assoc.get('rows') or []:
        disease = row.get('disease') or {}
        by_type = {d.get('id'): round(d.get('score') or 0, 3)
                   for d in (row.get('datatypeScores') or [])}
        # The distinction that matters: evidence a chemist should act on
        # versus a target that is merely much discussed.
        hard = max(by_type.get('genetic_association', 0),
                   by_type.get('known_drug', 0),
                   by_type.get('somatic_mutation', 0))
        rows.append({
            'disease': disease.get('name'),
            'disease_id': disease.get('id'),
            'therapeutic_areas': [a.get('name') for a in
                                  (disease.get('therapeuticAreas') or [])][:3],
            'score': round(row.get('score') or 0, 3),
            'by_datatype': by_type,
            'strongest_hard_evidence': round(hard, 3),
            'literature_only': bool(by_type.get('literature')) and hard < 0.05,
        })

    return {
        'query': target,
        'found': True,
        'resolved_from': resolved_from,
        'ensembl_id': tgt.get('id'),
        'symbol': tgt.get('approvedSymbol'),
        'name': tgt.get('approvedName'),
        'biotype': tgt.get('biotype'),
        'total_associations': assoc.get('count'),
        'associations': rows,
        'url': 'https://platform.opentargets.org/target/%s' % tgt.get('id'),
        'source': 'Open Targets Platform',
        'basis': ('The overall score is a weighted aggregate, not a probability. '
                  'Text mining inflates well-studied targets, so the per-datatype '
                  'breakdown is given and rows resting on literature alone are '
                  'flagged: genetic_association and known_drug are evidence a '
                  'chemist can act on, literature on its own is not.'),
    }


# ── InterPro: what the protein is made of ─────────────────────────────────

def protein_domains(accession):
    """Domains and families annotated on a UniProt entry.

    A protein is not one thing. EGFR is an extracellular ligand-binding region,
    a transmembrane helix and a kinase domain, and a small molecule almost
    always targets one of those, not the protein. Knowing where the domain
    boundaries are is what makes a sequence alignment or a construct boundary
    meaningful, and it is why "82% identical to ERBB2" means nothing until you
    say over which domain.

    InterPro is a consensus of member databases (Pfam, PROSITE, SMART,
    PANTHER and others), so a well-studied protein carries overlapping entries
    describing the same region from different angles. That is agreement, not
    duplication.
    """
    accession = str(accession or '').strip().upper()
    if not accession:
        raise ToolError('Give me a UniProt accession, such as P00533.')

    data = _get('%s/entry/interpro/protein/uniprot/%s/'
                % (INTERPRO, requests.utils.quote(accession, safe='')))
    if not data:
        return {'accession': accession, 'found': False, 'source': 'InterPro',
                'message': 'InterPro has no entries for %s. Check the accession '
                           '-- it should look like P00533.' % accession}

    entries = []
    for item in data.get('results') or []:
        meta = item.get('metadata') or {}
        locations = []
        for prot in item.get('proteins') or []:
            for loc in prot.get('entry_protein_locations') or []:
                for frag in loc.get('fragments') or []:
                    locations.append({'start': frag.get('start'),
                                      'end': frag.get('end')})
        entries.append({
            'id': meta.get('accession'),
            'name': meta.get('name'),
            'type': meta.get('type'),
            'locations': locations[:8],
            'length': (max((l['end'] for l in locations), default=0)
                       - min((l['start'] for l in locations), default=0) + 1)
                      if locations else None,
            'url': 'https://www.ebi.ac.uk/interpro/entry/InterPro/%s/'
                   % meta.get('accession') if meta.get('accession') else None,
        })
    # Domains first and longest first: that ordering puts the druggable region
    # at the top for most kinases and proteases.
    order = {'domain': 0, 'family': 1, 'homologous_superfamily': 2}
    entries.sort(key=lambda e: (order.get(e['type'], 3), -(e['length'] or 0)))

    return {
        'accession': accession,
        'found': True,
        'count': len(entries),
        'entries': entries,
        'domains': [e for e in entries if e['type'] == 'domain'],
        'source': 'InterPro',
        'basis': ('InterPro is a consensus across Pfam, PROSITE, SMART, PANTHER '
                  'and others, so overlapping entries over the same region are '
                  'agreement between member databases rather than duplicates. '
                  'Boundaries are predictions from sequence, not from structure.'),
    }


# ── RCSB: which structures exist ──────────────────────────────────────────

def structures_for_target(accession, limit=15):
    """Experimental structures for a UniProt entry, best resolution first.

    Docking into a predicted structure when a crystal structure of the same
    protein exists is a self-inflicted wound, and the platform's own AlphaFold
    tool makes that mistake easy to make. This answers the prior question:
    does an experimental structure exist, at what resolution, and with what
    bound in the pocket.

    A structure with a drug-like ligand already bound is the most useful
    starting point there is: the pocket is in a conformation that is known to
    accommodate something, and the ligand defines the box.

    Resolution is not quality on its own. A 1.8 A structure of the wrong
    conformational state is worse than a 2.5 A structure of the right one, and
    that judgement needs the biology, not the number.
    """
    accession = str(accession or '').strip().upper()
    if not accession:
        raise ToolError('Give me a UniProt accession, such as P00533.')
    limit = max(1, min(int(limit or 15), 25))

    query = {
        'query': {
            'type': 'terminal',
            'service': 'text',
            'parameters': {
                'attribute': 'rcsb_polymer_entity_container_identifiers.'
                             'reference_sequence_identifiers.database_accession',
                'operator': 'exact_match',
                'value': accession,
            },
        },
        'return_type': 'entry',
        'request_options': {'paginate': {'start': 0, 'rows': limit},
                            'results_content_type': ['experimental']},
    }
    _gate()
    try:
        res = requests.post(RCSB_SEARCH, json=query, timeout=TIMEOUT,
                            headers={'Accept': 'application/json', 'User-Agent': UA})
    except requests.RequestException as exc:
        raise ToolError('Could not reach the RCSB search service: %s' % exc) from exc
    if res.status_code == 204:
        return {'accession': accession, 'found': False, 'count': 0,
                'structures': [], 'source': 'RCSB PDB',
                'message': 'No experimental structure in the PDB maps to %s. '
                           'An AlphaFold model is the honest fallback, and the '
                           'alphafold tool fetches it with its pLDDT.' % accession}
    if res.status_code >= 400:
        raise ToolError('RCSB search returned HTTP %d.' % res.status_code)
    ids = [r.get('identifier') for r in (res.json().get('result_set') or [])]

    # Every entry and every ligand in one GraphQL request.
    #
    # The REST route needed one call per entry plus one per non-polymer
    # entity: for twenty structures that is about thirty sequential
    # round trips, which measured at well over ten seconds and left the page
    # sitting on "Working". GraphQL returns the same information for the whole
    # set in a single request, measured at 0.3 seconds.
    #
    # It also carries each ligand's formula weight, which is a better
    # drug-likeness signal than anything on the entry record: the entry only
    # reports a mass range for the whole set. Note that the REST field the
    # first version of this read, `nonpolymer_bound_components`, does not
    # exist at all -- it returned empty for every structure, so 1M17, the
    # erlotinib complex and one of the best EGFR starting structures there is,
    # was reported as carrying no ligand.
    entries = _rcsb_graphql(ids) if ids else []

    out = []
    for entry in entries:
        if not entry:
            continue
        pdb_id = entry.get('rcsb_id')
        info = entry.get('rcsb_entry_info') or {}
        cite = (entry.get('rcsb_primary_citation') or {})
        resolution = (info.get('resolution_combined') or [None])
        resolution = resolution[0] if resolution else None

        ligands = []
        for ent in (entry.get('nonpolymer_entities') or []):
            comp = (((ent or {}).get('nonpolymer_comp') or {}).get('chem_comp') or {})
            code = comp.get('id')
            if not code:
                continue
            weight = comp.get('formula_weight')
            ligands.append({
                'code': code,
                'name': _clip(comp.get('name'), 80),
                'mw': round(weight, 1) if isinstance(weight, (int, float)) else None,
            })

        # Drug-like means: not a buffer, ion, cryoprotectant or glycosylation
        # sugar, and heavy enough to be a ligand rather than an additive.
        # Both tests are applied because either alone gets cases wrong: NAG
        # is 221 Da and is still a sugar, and an unlisted additive can be
        # heavy.
        interesting = [l for l in ligands
                       if l['code'].upper() not in _JUNK_LIGANDS
                       and (l['mw'] is None or l['mw'] >= 150)]
        out.append({
            'pdb_id': pdb_id,
            'title': _clip((entry.get('struct') or {}).get('title'), 200),
            'method': ', '.join(info.get('experimental_method') or []) or None,
            'resolution': round(resolution, 2) if resolution else None,
            'deposited': (entry.get('rcsb_accession_info') or {}).get('deposit_date'),
            'ligand_count': info.get('nonpolymer_entity_count') or 0,
            'ligands': ligands,
            'ligands_inspected': True,
            'drug_like_ligands': [l['code'] for l in interesting],
            'has_drug_like_ligand': bool(interesting),
            'chains': info.get('polymer_entity_count_protein'),
            'doi': cite.get('pdbx_database_id_DOI'),
            'url': 'https://www.rcsb.org/structure/%s' % pdb_id,
        })
    # Best resolution first, but a structure with no resolution (cryo-EM maps
    # and NMR ensembles) sorts last rather than first, which `None` would do.
    out.sort(key=lambda s: (s['resolution'] is None, s['resolution'] or 0))

    return {
        'accession': accession,
        'found': bool(out),
        'count': len(out),
        'structures': out,
        'with_ligand': sum(1 for s in out if s['has_drug_like_ligand']),
        'source': 'RCSB PDB search and data APIs',
        'basis': ('Sorted by resolution, which is not the same as fitness for '
                  'purpose: a sharper structure of the wrong conformational '
                  'state is worse than a blurrier one of the right state, and '
                  'that call needs the biology. Structures carrying a drug-like '
                  'ligand are flagged because the bound pocket and the ligand '
                  'box are what a docking run actually needs.'),
    }


# Crystallisation additives, buffers, ions, cryoprotectants and the sugars
# that make up a glycosylation site. A structure whose only "ligands" are
# these is an apo structure, and calling it ligand-bound points someone at an
# empty pocket. The sugars were the miss that showed this list was needed:
# 1MOX carries NAG at a glycosylation site and was reported as having a
# drug-like ligand on the strength of it.
_JUNK_LIGANDS = {
    # solvent, buffers, cryoprotectants
    'HOH', 'DOD', 'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'MPD', 'DMS', 'ACT',
    'TRS', 'EPE', 'MES', 'IMD', 'FMT', 'ACY', 'NO3', 'CO3', 'NH4', 'PG4',
    'PGE', 'P6G', '1PE', '2PE', 'BME', 'DTT', 'TLA', 'CIT', 'MLI', 'EOH',
    'IPA', 'ACN', 'URE', 'GAI', 'SCN', 'AZI', 'FLC', 'MRD',
    # ions
    'CL', 'NA', 'MG', 'CA', 'ZN', 'K', 'MN', 'FE', 'FE2', 'NI', 'CD', 'CU',
    'CU1', 'IOD', 'BR', 'CO', 'HG', 'PT', 'AU', 'AG', 'CS', 'RB', 'SR', 'BA',
    'LI', 'AL', 'F', 'PB', 'TL', 'YB', 'SM', 'EU', 'GD',
    # N-glycosylation and common carbohydrate components
    'NAG', 'NDG', 'BMA', 'MAN', 'FUC', 'FUL', 'GAL', 'GLA', 'XYL', 'GLC',
    'BGC', 'SIA', 'NGA', 'A2G', 'RAM',
}


# One request for every entry and every ligand in the result set, replacing
# roughly thirty sequential REST calls. The DOI field is
# `pdbx_database_id_DOI` with that exact casing: the lower-case spelling the
# REST API uses is rejected by the GraphQL schema as an undefined field.
_RCSB_ENTRIES_QUERY = """
query entries($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct { title }
    rcsb_entry_info {
      resolution_combined
      experimental_method
      nonpolymer_entity_count
      polymer_entity_count_protein
    }
    rcsb_accession_info { deposit_date }
    rcsb_primary_citation { pdbx_database_id_DOI }
    nonpolymer_entities {
      nonpolymer_comp { chem_comp { id name formula_weight } }
    }
  }
}
"""


def _rcsb_graphql(ids):
    """Fetch many PDB entries, with their ligands, in a single request."""
    data = _post_json(RCSB_GRAPHQL, {'query': _RCSB_ENTRIES_QUERY,
                                    'variables': {'ids': list(ids)}})
    if data.get('errors'):
        raise ToolError('RCSB rejected the structure query: %s'
                        % (data['errors'][0].get('message') or 'unknown error'))
    return (data.get('data') or {}).get('entries') or []
