"""Phase 7: the tools that read free public APIs.

Target lookup through ChEMBL, and sequence retrieval and comparison through
UniProt. No API keys, no accounts, no recurring cost, and nothing here needs a
GPU or a new Python dependency beyond `requests`, which is already pinned.

Two things these tools deliberately do not do:

* They do not cache to the database. Every response says when it was fetched
  and from where, so a stale number is visible rather than silent. ChEMBL and
  UniProt both ask for polite use rather than a key; the rate limiting here is
  a per-process minimum interval, not a queue, because a queue that survives
  a restart needs state this service does not have.

* They do not run NCBI BLAST. The brief lists it, and the public URL API
  works, but a BLAST search is a submit-then-poll job that routinely takes
  minutes, against a gunicorn worker count of one. Holding a worker for three
  minutes would stall every other request on the service. `align_pair` does a
  local Needleman-Wunsch instead, which answers "how similar are these two
  sequences" without leaving the process. BLAST needs the job queue the
  docking service already has, and that is a deploy decision.
"""
import os
import threading
import time
from datetime import datetime, timezone

import requests

from tools_extra import ToolError, USER_AGENT, TIMEOUT

CHEMBL = 'https://www.ebi.ac.uk/chembl/api/data'
UNIPROT = 'https://rest.uniprot.org'

# ChEMBL and UniProt both ask for considerate use. One in-flight request at a
# time per process, with a floor on the gap between them, is enough to be a
# good citizen without pretending to be a real scheduler.
_MIN_INTERVAL = 0.34
_gate = threading.Lock()
_last = [0.0]


def _get(url, params=None):
    with _gate:
        wait = _MIN_INTERVAL - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT,
                         headers={'User-Agent': USER_AGENT,
                                  'Accept': 'application/json'})
    except requests.Timeout as e:
        raise ToolError('%s did not respond within %d seconds. It is a free '
                        'service and is sometimes busy; try again shortly.'
                        % (_host(url), TIMEOUT)) from e
    except requests.RequestException as e:
        raise ToolError('Could not reach %s: %s' % (_host(url), e)) from e
    if r.status_code == 404:
        return None
    if r.status_code == 429:
        raise ToolError('%s is rate limiting this request. Wait a few seconds '
                        'and try again.' % _host(url))
    if not r.ok:
        raise ToolError('%s returned %d.' % (_host(url), r.status_code))
    try:
        return r.json()
    except ValueError as e:
        raise ToolError('%s returned something that was not JSON.'
                        % _host(url)) from e


def _host(url):
    return url.split('/')[2] if '://' in url else url


def _now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ── Target lookup (ChEMBL) ──────────────────────────────────────────────────

# Only these activity types are comparable enough to put in one table. Mixing
# a Kd with a percent-inhibition would make the ranking meaningless.
AFFINITY_TYPES = ('IC50', 'Ki', 'Kd', 'EC50')


def _nm_display(nm):
    """A potency in the unit a chemist would read it in.

    Sub-nanomolar values are the interesting ones and are exactly what fixed
    decimal places destroy, so the unit changes instead of the precision.
    """
    if nm <= 0:
        return 'reported as 0'
    if nm < 0.001:
        return '%.3g pM' % (nm * 1000.0)
    if nm < 1:
        return '%.3g nM' % nm
    if nm < 1000:
        return '%.4g nM' % nm
    if nm < 1e6:
        return '%.4g uM' % (nm / 1000.0)
    return '%.4g mM' % (nm / 1e6)


def find_targets(query, limit=10):
    """Search ChEMBL for a target by name or gene symbol."""
    if not query or not str(query).strip():
        raise ToolError('Give a target name, gene symbol or ChEMBL ID.')
    q = str(query).strip()
    # Ask for more than requested: ChEMBL's own relevance order puts protein
    # complexes and other organisms above the obvious answer, so searching
    # "EGFR" returned EGFR/PPP1CA and mouse Egfr before human CHEMBL203.
    # Re-ranking below is what makes the first row the one people meant.
    want = max(1, min(int(limit), 25))
    data = _get('%s/target/search.json' % CHEMBL,
                {'q': q, 'limit': max(want * 3, 25)})
    rows = []
    for t in ((data or {}).get('targets') or []):
        comps = t.get('target_components') or []
        gene = next((s.get('component_synonym') for c in comps
                     for s in (c.get('target_component_synonyms') or [])
                     if s.get('syn_type') == 'GENE_SYMBOL'), None)
        rows.append({
            'chembl_id': t.get('target_chembl_id'),
            'name': t.get('pref_name'),
            'type': t.get('target_type'),
            'organism': t.get('organism'),
            'accession': (comps[0].get('accession') if comps else None),
            'gene': gene,
            'components': len(comps),
        })

    ql = q.lower()

    def rank(r):
        gene = (r.get('gene') or '').lower()
        name = (r.get('name') or '').lower()
        return (
            0 if gene == ql else 1,                    # exact gene symbol
            0 if r.get('type') == 'SINGLE PROTEIN' else 1,
            0 if r.get('organism') == 'Homo sapiens' else 1,
            r.get('components') or 99,                 # a complex is not a target
            0 if name == ql else 1,
            len(name),
        )

    rows.sort(key=rank)
    return {'query': q, 'targets': rows[:want], 'found': len(rows),
            'source': 'ChEMBL target search',
            'fetched_at': _now(),
            'ranking': 'Re-ranked after fetching: exact gene symbol, then '
                       'single proteins over complexes, then Homo sapiens. '
                       'ChEMBL\'s own relevance order does not put the obvious '
                       'answer first.'}


def target_activities(chembl_id, limit=50, activity_types=AFFINITY_TYPES):
    """Measured potencies reported against one target.

    These are experimental values from the literature, which makes them the
    only measured affinities anywhere on this platform. Everything else here
    is computed, so the distinction is stated in the response.
    """
    if not chembl_id or not str(chembl_id).strip().upper().startswith('CHEMBL'):
        raise ToolError('Give a ChEMBL target id, for example CHEMBL203.')
    tid = str(chembl_id).strip().upper()
    limit = max(1, min(int(limit), 200))
    data = _get('%s/activity.json' % CHEMBL, {
        'target_chembl_id': tid,
        'standard_type__in': ','.join(activity_types),
        'limit': limit,
        'order_by': 'standard_value',
    })
    if data is None:
        raise ToolError('ChEMBL has no target with the id %s.' % tid)

    rows, skipped = [], 0
    for a in (data.get('activities') or []):
        value, units = a.get('standard_value'), a.get('standard_units')
        if value is None or units != 'nM':
            # A value in other units is not comparable in a sorted nM table.
            skipped += 1
            continue
        try:
            nm = float(value)
        except (TypeError, ValueError):
            skipped += 1
            continue
        rows.append({
            'molecule_chembl_id': a.get('molecule_chembl_id'),
            'smiles': a.get('canonical_smiles'),
            'type': a.get('standard_type'),
            'relation': a.get('standard_relation'),
            'value_nm': nm,
            # Rounding to three decimals turned a 0.0005 nM record into
            # "0.000 nM", which reads as zero. The literal value is kept and
            # the display string is built here so no caller has to guess the
            # precision.
            'value_display': _nm_display(nm),
            # ChEMBL carries transcription errors. The tightest binding ever
            # measured is around a femtomolar (1e-6 nM); CHEMBL5073622 is in
            # there at 5e-9 nM, which is five attomolar and cannot be a real
            # measurement. Flagged, not dropped: it is their record, not ours
            # to silently delete, and a reader sorting by potency needs to know
            # the top row is suspect.
            'implausible': nm <= 0.0 or nm < 1e-6 or nm > 1e8,
            'pchembl': a.get('pchembl_value'),
            'assay_chembl_id': a.get('assay_chembl_id'),
            'assay_description': (a.get('assay_description') or '')[:300],
            'document': a.get('document_chembl_id'),
        })
    rows.sort(key=lambda r: r['value_nm'])
    return {
        'target': tid,
        'activities': rows,
        'count': len(rows),
        'skipped_non_nm': skipped,
        'types': list(activity_types),
        'source': 'ChEMBL activity records',
        'fetched_at': _now(),
        'basis': 'These are measured values reported in the literature, not '
                 'predictions. Each row carries its assay, because an IC50 '
                 'without its assay conditions is close to meaningless.',
        'caveat': 'Values from different assays are not strictly comparable '
                  'even when both are in nM. Rows in other units were left out '
                  'rather than converted.',
        'implausible_n': sum(1 for r in rows if r['implausible']),
        'implausible_note': 'Rows flagged implausible are below a femtomolar or '
                            'above 100 mM, which no assay measures. They are '
                            'transcription errors in the source database, kept '
                            'and marked rather than quietly removed.',
    }


def approved_drugs(chembl_id, limit=25):
    """Approved drugs recorded against a target, by maximum trial phase."""
    if not chembl_id or not str(chembl_id).strip().upper().startswith('CHEMBL'):
        raise ToolError('Give a ChEMBL target id, for example CHEMBL203.')
    tid = str(chembl_id).strip().upper()
    data = _get('%s/mechanism.json' % CHEMBL,
                {'target_chembl_id': tid, 'limit': max(1, min(int(limit), 100))})
    rows = []
    for m in ((data or {}).get('mechanisms') or []):
        rows.append({
            'molecule_chembl_id': m.get('molecule_chembl_id'),
            'mechanism': m.get('mechanism_of_action'),
            'action': m.get('action_type'),
            'direct': m.get('direct_interaction'),
            'comment': (m.get('mechanism_comment') or '')[:200] or None,
        })
    return {'target': tid, 'mechanisms': rows, 'count': len(rows),
            'source': 'ChEMBL mechanism of action',
            'fetched_at': _now(),
            'note': 'A mechanism record means a drug is annotated against this '
                    'target. It does not by itself mean the drug is approved in '
                    'any particular country.'}


# ── Sequence tools (UniProt) ────────────────────────────────────────────────

AA_CLASS = {
    'A': 'hydrophobic', 'V': 'hydrophobic', 'L': 'hydrophobic',
    'I': 'hydrophobic', 'M': 'hydrophobic', 'F': 'aromatic',
    'W': 'aromatic', 'Y': 'aromatic', 'P': 'special', 'G': 'special',
    'C': 'special', 'S': 'polar', 'T': 'polar', 'N': 'polar', 'Q': 'polar',
    'D': 'acidic', 'E': 'acidic', 'K': 'basic', 'R': 'basic', 'H': 'basic',
}

# Kyte-Doolittle hydropathy, the standard scale for a GRAVY score.
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
      'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
      'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
      'Y': -1.3, 'V': 4.2}


def fetch_sequence(accession):
    """One UniProt entry: sequence, gene, organism and its features."""
    if not accession or not str(accession).strip():
        raise ToolError('Give a UniProt accession, for example P00533.')
    acc = str(accession).strip().upper()
    data = _get('%s/uniprotkb/%s.json' % (UNIPROT, acc))
    if data is None:
        raise ToolError('UniProt has no entry with the accession %s.' % acc)
    seq = ((data.get('sequence') or {}).get('value') or '')
    genes = [g.get('geneName', {}).get('value') for g in (data.get('genes') or [])]
    feats = []
    for f in (data.get('features') or [])[:60]:
        loc = f.get('location') or {}
        feats.append({
            'type': f.get('type'),
            'start': (loc.get('start') or {}).get('value'),
            'end': (loc.get('end') or {}).get('value'),
            'description': (f.get('description') or '')[:160] or None,
        })
    return {
        'accession': acc,
        'id': data.get('uniProtkbId'),
        'name': (((data.get('proteinDescription') or {}).get('recommendedName')
                  or {}).get('fullName') or {}).get('value'),
        'gene': next((g for g in genes if g), None),
        'genes': [g for g in genes if g],
        'organism': (data.get('organism') or {}).get('scientificName'),
        'length': len(seq),
        'sequence': seq,
        'features': feats,
        'feature_n': len(data.get('features') or []),
        'reviewed': data.get('entryType') == 'UniProtKB reviewed (Swiss-Prot)',
        'source': 'UniProtKB',
        'fetched_at': _now(),
    }


def sequence_properties(sequence):
    """Composition, molecular weight and GRAVY for a protein sequence."""
    seq = ''.join(str(sequence or '').split()).upper()
    if not seq:
        raise ToolError('Give a protein sequence.')
    # A FASTA header is the most common thing people paste; drop it rather
    # than counting '>' as a residue.
    if seq.startswith('>'):
        seq = ''.join(seq.split('\n')[1:])
    unknown = sorted({c for c in seq if c not in KD})
    known = [c for c in seq if c in KD]
    if not known:
        raise ToolError('That does not look like a protein sequence: no '
                        'standard amino acid letters were found. A nucleotide '
                        'sequence will do this.')
    classes = {}
    for c in known:
        classes[AA_CLASS[c]] = classes.get(AA_CLASS[c], 0) + 1
    # Average residue masses, minus one water per peptide bond.
    weights = {'A': 71.08, 'R': 156.19, 'N': 114.10, 'D': 115.09, 'C': 103.14,
               'Q': 128.13, 'E': 129.12, 'G': 57.05, 'H': 137.14, 'I': 113.16,
               'L': 113.16, 'K': 128.17, 'M': 131.19, 'F': 147.18, 'P': 97.12,
               'S': 87.08, 'T': 101.10, 'W': 186.21, 'Y': 163.18, 'V': 99.13}
    mw = sum(weights[c] for c in known) + 18.02
    return {
        'length': len(seq),
        'counted': len(known),
        'unknown_letters': unknown,
        'molecular_weight': round(mw, 1),
        'composition': {c: known.count(c) for c in sorted(set(known))},
        'classes': {k: {'count': v, 'percent': round(100.0 * v / len(known), 1)}
                    for k, v in sorted(classes.items())},
        'gravy': round(sum(KD[c] for c in known) / len(known), 3),
        'basis': 'GRAVY is the mean Kyte-Doolittle hydropathy. Molecular '
                 'weight uses average residue masses and is an estimate, not a '
                 'measured mass.',
        'note': ('%d letter(s) were not standard amino acids and were excluded: '
                 '%s' % (len(seq) - len(known), ', '.join(unknown)))
                if unknown else None,
    }


# Needleman-Wunsch with a flat substitution score. BLOSUM62 would be better and
# is a table this service has no reason to carry; the flat score answers
# "how much of this aligns" honestly, and the response says which it used.
MATCH, MISMATCH, GAP = 1, -1, -2
MAX_ALIGN = 2000


def align_pair(a, b):
    """Global alignment of two sequences, with percent identity."""
    sa = ''.join(str(a or '').split()).upper()
    sb = ''.join(str(b or '').split()).upper()
    if not sa or not sb:
        raise ToolError('Give two sequences to align.')
    if len(sa) > MAX_ALIGN or len(sb) > MAX_ALIGN:
        raise ToolError('These sequences are longer than %d residues. A full '
                        'dynamic-programming alignment of that size does not '
                        'belong in a web request; use a dedicated aligner.'
                        % MAX_ALIGN)

    n, m = len(sa), len(sb)
    prev = [GAP * j for j in range(m + 1)]
    pointers = []
    for i in range(1, n + 1):
        cur = [GAP * i] + [0] * m
        row = bytearray(m + 1)
        for j in range(1, m + 1):
            diag = prev[j - 1] + (MATCH if sa[i - 1] == sb[j - 1] else MISMATCH)
            up = prev[j] + GAP
            left = cur[j - 1] + GAP
            best = diag
            move = 1
            if up > best:
                best, move = up, 2
            if left > best:
                best, move = left, 3
            cur[j] = best
            row[j] = move
        pointers.append(row)
        prev = cur

    i, j = n, m
    out_a, out_b = [], []
    while i > 0 and j > 0:
        move = pointers[i - 1][j]
        if move == 1:
            out_a.append(sa[i - 1])
            out_b.append(sb[j - 1])
            i, j = i - 1, j - 1
        elif move == 2:
            out_a.append(sa[i - 1])
            out_b.append('-')
            i -= 1
        else:
            out_a.append('-')
            out_b.append(sb[j - 1])
            j -= 1
    while i > 0:
        out_a.append(sa[i - 1])
        out_b.append('-')
        i -= 1
    while j > 0:
        out_a.append('-')
        out_b.append(sb[j - 1])
        j -= 1
    al_a = ''.join(reversed(out_a))
    al_b = ''.join(reversed(out_b))

    identical = sum(1 for x, y in zip(al_a, al_b) if x == y and x != '-')
    aligned = sum(1 for x, y in zip(al_a, al_b) if x != '-' and y != '-')
    return {
        'alignment_a': al_a,
        'alignment_b': al_b,
        'midline': ''.join('|' if x == y and x != '-' else
                           (' ' if '-' in (x, y) else '.')
                           for x, y in zip(al_a, al_b)),
        'length': len(al_a),
        'identical': identical,
        'aligned_columns': aligned,
        'percent_identity': round(100.0 * identical / aligned, 2) if aligned else None,
        'score': prev[m],
        'gaps': al_a.count('-') + al_b.count('-'),
        'method': 'Needleman-Wunsch global alignment, match %+d, mismatch %+d, '
                  'gap %+d. A flat substitution score, not BLOSUM62.'
                  % (MATCH, MISMATCH, GAP),
        'caveat': 'Percent identity is over aligned columns only, so a short '
                  'well-matched region in two otherwise unrelated proteins can '
                  'still read high. Check the alignment length against both '
                  'sequence lengths.',
    }
