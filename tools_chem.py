"""Phase 7, part two: the chemistry tools that need no new dependency.

Matched molecular pairs, Bemis-Murcko scaffold analysis, a geometric pocket
finder and interaction fingerprints. Every one of these is computed with the
RDKit already pinned in requirements-render.txt.

Two deliberate deviations from the launch brief are recorded here rather than
hidden, because both change what the tool can honestly claim:

* The brief specifies **mmpdb** for matched pairs. RDKit ships `rdMMPA`, the
  same Hussain-Rea fragmentation mmpdb is built on, so the dependency buys
  nothing. What mmpdb adds is a curated database of measured property deltas;
  this platform has no measured properties to pair, so the tool reports the
  structural transform and the computed property change, and says so. It does
  not invent an activity delta.

* The brief specifies **fpocket** for pocket finding. fpocket is a C binary
  that is not on the image and cannot be added without a Dockerfile change.
  `find_pockets` is a grid-and-buriedness method written in its place, and it
  **is not exposed as a tool, because it was measured and it does not work
  well enough to be one.**

  Validated against two structures with their ligands stripped, asking how far
  the top-ranked pocket centre fell from the real ligand centroid:

      burial   3PTB (trypsin/BEN)   1M17 (EGFR/AQ4)
      0.55           11.7 A              11.2 A
      0.70            6.5 A              10.0 A
      0.80         no pocket found        2.6 A

  No threshold gets both right. The tool's stated purpose is to place a
  docking box automatically, and a 16 A box centred 6 to 11 A off the site
  barely overlaps it, so the box would be wrong while looking fine. That is
  the exact failure this platform's own docking course warns about. The
  function stays here, with its numbers, so the next person starts from a
  measurement rather than from scratch; a real pocket finder needs fpocket on
  the image.

Nothing here imports Flask, so it is testable on its own.
"""
import math
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMMPA, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from tools_extra import ToolError


# ── Matched molecular pairs ─────────────────────────────────────────────────

# A transform is only interesting if the unchanged part is most of the
# molecule. Fragmenting on up to two bonds is what mmpdb does by default.
MAX_CUTS = 2
MIN_CORE_FRACTION = 0.5


def _heavy(mol):
    return mol.GetNumHeavyAtoms()


def _props(mol):
    """The properties a medicinal chemist would look at after a change."""
    return {
        'mw': round(Descriptors.MolWt(mol), 2),
        'logp': round(Crippen.MolLogP(mol), 2),
        'tpsa': round(rdMolDescriptors.CalcTPSA(mol), 2),
        'hbd': rdMolDescriptors.CalcNumHBD(mol),
        'hba': rdMolDescriptors.CalcNumHBA(mol),
        'rotatable': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'heavy_atoms': _heavy(mol),
    }


def _piece_size(smi):
    """Heavy atoms in a fragment SMILES, not counting attachment points."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0
    return _heavy(m) - smi.count('*')


def _fragment_index(mol, max_cuts=MAX_CUTS):
    """{conserved part: variable part} for one molecule.

    rdMMPA reports a single cut as an empty core with both halves in the
    chains string ("A[*:1].B[*:1]"), and a double cut as a real core with the
    two substituents as chains. Both are matched pairs: for a single cut
    either half can be the conserved one, so both orientations are indexed.
    Reading only the non-empty cores, as this function first did, threw away
    exactly the single-substituent change the brief asks for and returned no
    pairs at all.
    """
    out = {}
    try:
        frags = rdMMPA.FragmentMol(mol, maxCuts=max_cuts, resultsAsMols=False)
    except Exception as exc:                              # noqa: BLE001
        raise ToolError('This molecule could not be fragmented: %s' % exc) from exc
    total = max(_heavy(mol), 1)
    for core, chains in frags:
        if not chains:
            continue
        if core:
            size = _piece_size(core)
            if size and size / total >= MIN_CORE_FRACTION:
                out.setdefault(core, chains)
            continue
        parts = chains.split('.')
        if len(parts) != 2:
            continue
        for keep, vary in ((parts[0], parts[1]), (parts[1], parts[0])):
            size = _piece_size(keep)
            if size and size / total >= MIN_CORE_FRACTION:
                out.setdefault(keep, vary)
    return out


# How many fingerprint neighbours to fragment. A matched pair is by definition
# a near neighbour, so prefiltering by similarity costs almost no recall.
#
# The first version of this built a fragment index over the whole library and
# cached it. That worked and was fast on the second call, but it measured at
# 206 MB resident, on a service that already peaks around 565 MB against a
# 512 MB tier. An index that OOMs the API is not a feature. Fragmenting a few
# hundred neighbours per request costs a few seconds and no memory at all.
CANDIDATES = 300
CANDIDATE_SIMILARITY = 0.35


def _candidates(query, library_path, limit=CANDIDATES,
                threshold=CANDIDATE_SIMILARITY):
    """The library molecules worth fragmenting for this query."""
    from rdkit import DataStructs                       # noqa: PLC0415
    from rdkit.Chem import AllChem as _AllChem          # noqa: PLC0415
    from tools_extra import _library, _load_library     # noqa: PLC0415

    _load_library(library_path)
    gen = _AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    qfp = gen.GetFingerprint(query)
    sims = DataStructs.BulkTanimotoSimilarity(qfp, _library['fps'])
    ranked = sorted(((s, i) for i, s in enumerate(sims) if s >= threshold),
                    reverse=True)[:int(limit)]
    out = []
    for s, i in ranked:
        mol = Chem.MolFromSmiles(_library['smiles'][i])
        if mol is not None:
            out.append((mol, _library['names'][i], s))
    return out, len(_library['smiles'])


def matched_pairs(smiles, library_path, top=25, max_cuts=MAX_CUTS):
    """Analogues of a molecule that differ by one structural change.

    Each hit shares a conserved part with the query and differs in one
    substituent. The property deltas are computed, not measured: this
    platform has no assay data, and a made-up activity change would be worse
    than none.
    """
    if not smiles or not str(smiles).strip():
        raise ToolError('Give a SMILES string to find analogues of.')
    query = Chem.MolFromSmiles(str(smiles).strip())
    if query is None:
        raise ToolError('That SMILES string could not be parsed.')
    if _heavy(query) < 6:
        raise ToolError('That molecule is too small to split into a core and '
                        'a substituent. Matched pairs need at least 6 heavy atoms.')

    max_cuts = max(1, min(int(max_cuts), 2))
    q_index = _fragment_index(query, max_cuts)
    if not q_index:
        raise ToolError('No conserved core survived fragmentation, so this '
                        'molecule has no matched pairs to report.')
    q_canon = Chem.MolToSmiles(query)
    q_props = _props(query)
    candidates, library_size = _candidates(query, library_path)

    best = {}
    for mol, name, sim in candidates:
        canon = Chem.MolToSmiles(mol)
        if canon == q_canon:
            continue
        try:
            frags = _fragment_index(mol, max_cuts)
        except ToolError:
            continue
        for keep, vary in q_index.items():
            other = frags.get(keep)
            if other is None or other == vary:
                continue
            size = _piece_size(keep)
            prev = best.get(canon)
            if prev and prev[0] >= size:
                continue
            best[canon] = (size, keep, vary, other, name, sim)

    hits = []
    for canon, (size, keep, vary, other, name, sim) in best.items():
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            continue
        p = _props(mol)
        hits.append({
            'smiles': canon,
            'name': name,
            'core': keep,
            'transform': '%s >> %s' % (vary, other),
            'from': vary,
            'to': other,
            'core_atoms': size,
            'similarity': round(sim, 3),
            'properties': p,
            'delta': {k: round(p[k] - q_props[k], 2)
                      for k in ('mw', 'logp', 'tpsa', 'hbd', 'hba',
                                'rotatable', 'heavy_atoms')},
        })

    # A bigger conserved core means a smaller, more interpretable change.
    hits.sort(key=lambda h: (-h['core_atoms'], abs(h['delta']['mw'])))
    return {
        'query': q_canon,
        'query_properties': q_props,
        'pairs': hits[:int(top)],
        'found': len(hits),
        'fragmented': len(candidates),
        'searched': library_size,
        'max_cuts': int(max_cuts),
        'method': 'RDKit rdMMPA fragmentation (Hussain-Rea). The %d nearest '
                  'fingerprint neighbours above Tanimoto %.2f are fragmented '
                  'and pairs are those sharing a conserved part, with up to %d '
                  'cut bonds.' % (len(candidates), CANDIDATE_SIMILARITY,
                                  int(max_cuts)),
        'recall_note': 'Candidates are prefiltered by fingerprint similarity. A '
                       'matched pair is a near neighbour by construction, so '
                       'little is lost, but this is a search of %d molecules '
                       'rather than all %d.' % (len(candidates), library_size),
        'basis': 'Property changes are computed from structure. No measured '
                 'activity data is available on this platform, so no activity '
                 'delta is reported.',
    }


# ── Scaffold analysis ───────────────────────────────────────────────────────

def _murcko(mol, generic=False):
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if generic and scaf is not None and scaf.GetNumAtoms():
            scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        return Chem.MolToSmiles(scaf) if scaf is not None else ''
    except Exception:                                     # noqa: BLE001
        return ''


def scaffold_analysis(smiles_list, top=50):
    """Bemis-Murcko decomposition across a set of molecules.

    Reports each scaffold, how many molecules carry it, and the generic
    (element- and bond-agnostic) form, which is what groups two series that
    differ only by a ring heteroatom.
    """
    if not smiles_list:
        raise ToolError('Give at least one SMILES string.')
    if isinstance(smiles_list, str):
        smiles_list = [s for s in smiles_list.replace(',', '\n').split('\n')
                       if s.strip()]
    if len(smiles_list) > 5000:
        raise ToolError('That is more than 5,000 molecules. Split the set and '
                        'run it in batches.')

    groups = defaultdict(list)
    generic_of = {}
    unparsed = []
    acyclic = 0
    for raw in smiles_list:
        s = str(raw).strip()
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            unparsed.append(s[:120])
            continue
        scaf = _murcko(mol)
        if not scaf:
            # A molecule with no ring system has no Murcko scaffold. Counting
            # it as a scaffold of its own would invent a series.
            acyclic += 1
            continue
        groups[scaf].append(Chem.MolToSmiles(mol))
        if scaf not in generic_of:
            generic_of[scaf] = _murcko(mol, generic=True)

    rows = []
    for scaf, members in groups.items():
        scaf_mol = Chem.MolFromSmiles(scaf)
        rows.append({
            'scaffold': scaf,
            'generic': generic_of.get(scaf, ''),
            'count': len(members),
            'members': members[:25],
            'rings': rdMolDescriptors.CalcNumRings(scaf_mol) if scaf_mol else None,
            'heavy_atoms': _heavy(scaf_mol) if scaf_mol else None,
        })
    rows.sort(key=lambda r: (-r['count'], r['scaffold']))

    generic_counts = Counter()
    for scaf, members in groups.items():
        generic_counts[generic_of.get(scaf, '')] += len(members)

    parsed = sum(len(m) for m in groups.values()) + acyclic
    return {
        'scaffolds': rows[:int(top)],
        'distinct_scaffolds': len(groups),
        'distinct_generic': len([g for g in generic_counts if g]),
        'molecules': parsed,
        'acyclic': acyclic,
        'unparsed': unparsed[:20],
        'unparsed_n': len(unparsed),
        'singletons': sum(1 for r in rows if r['count'] == 1),
        'method': 'Bemis-Murcko scaffolds (RDKit MurckoScaffold). The generic '
                  'form replaces every element with carbon and every bond with '
                  'a single bond.',
        'note': 'Molecules with no ring system have no Murcko scaffold and are '
                'counted separately rather than being given one.',
    }


def r_groups(smiles_list, core_smarts):
    """R-group table for a set of molecules against one core.

    The core is a SMARTS the caller supplies, usually the scaffold that came
    back from scaffold_analysis.
    """
    from rdkit.Chem import rdRGroupDecomposition     # noqa: PLC0415

    if not core_smarts or not str(core_smarts).strip():
        raise ToolError('Give the core to decompose against, as SMILES or SMARTS.')
    core = Chem.MolFromSmarts(str(core_smarts).strip()) or \
        Chem.MolFromSmiles(str(core_smarts).strip())
    if core is None:
        raise ToolError('That core could not be parsed as SMARTS or SMILES.')
    if isinstance(smiles_list, str):
        smiles_list = [s for s in smiles_list.replace(',', '\n').split('\n')
                       if s.strip()]

    mols, kept = [], []
    for raw in smiles_list or []:
        m = Chem.MolFromSmiles(str(raw).strip())
        if m is None:
            continue
        if m.HasSubstructMatch(core):
            mols.append(m)
            kept.append(Chem.MolToSmiles(m))
    if not mols:
        raise ToolError('None of those molecules contain that core.')

    try:
        decomp, unmatched = rdRGroupDecomposition.RGroupDecompose(
            [core], mols, asSmiles=True, asRows=True)
    except Exception as exc:                              # noqa: BLE001
        raise ToolError('The decomposition failed: %s' % exc) from exc

    labels = sorted({k for row in decomp for k in row if k != 'Core'},
                    key=lambda k: (len(k), k))
    rows = []
    for smi, row in zip(kept, decomp):
        rows.append({'molecule': smi, 'core': row.get('Core', ''),
                     'groups': {k: row.get(k, '') for k in labels}})
    return {
        'core': str(core_smarts).strip(),
        'labels': labels,
        'rows': rows,
        'matched': len(rows),
        'unmatched': len(unmatched) if unmatched is not None else 0,
        'method': 'RDKit RGroupDecompose against the supplied core.',
    }


# ── Pocket finder ───────────────────────────────────────────────────────────

GRID_SPACING = 1.0
PROBE_CLASH = 3.0          # Å: closer than this to a heavy atom is inside it
BURIAL_RADIUS = 8.0        # Å: how far to look when asking "is this enclosed"
MIN_BURIAL = 0.55          # fraction of directions that must hit protein
MIN_POCKET_POINTS = 25


def _pdb_heavy_atoms(pdb_text):
    """(x, y, z, resname, resseq, chain) for every heavy protein atom."""
    atoms = []
    for line in str(pdb_text or '').splitlines():
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ''
        name = line[12:16].strip()
        if element == 'H' or (not element and name.startswith('H')):
            continue
        if line.startswith('HETATM') and line[17:20].strip() in ('HOH', 'WAT'):
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        atoms.append((x, y, z, line[17:20].strip(), line[22:26].strip(),
                      line[21:22].strip()))
    return atoms


def find_pockets(pdb_text, top=5, spacing=GRID_SPACING):
    """Rank candidate pockets by how enclosed they are. NOT VALIDATED.

    Measured at 6.5 to 11.2 A from the true site on the two test structures in
    the module docstring, which is too far to place a docking box. It is not
    registered as a tool for that reason. Kept for future work, with its
    numbers recorded, so the result is not rediscovered from scratch.
    """
    atoms = _pdb_heavy_atoms(pdb_text)
    if len(atoms) < 50:
        raise ToolError('That does not look like a protein structure: fewer '
                        'than 50 heavy atoms were found.')
    if len(atoms) > 60000:
        raise ToolError('That structure is very large. Strip it to one chain '
                        'and try again.')

    coords = [(a[0], a[1], a[2]) for a in atoms]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    pad = 2.0
    lo = (min(xs) - pad, min(ys) - pad, min(zs) - pad)
    hi = (max(xs) + pad, max(ys) + pad, max(zs) + pad)

    # Bucket the atoms so the clash and burial tests stay local.
    cell = PROBE_CLASH
    buckets = defaultdict(list)
    for c in coords:
        buckets[(int(c[0] // cell), int(c[1] // cell), int(c[2] // cell))].append(c)

    def near(p, radius):
        out = []
        r = int(radius // cell) + 1
        bx, by, bz = int(p[0] // cell), int(p[1] // cell), int(p[2] // cell)
        for i in range(bx - r, bx + r + 1):
            for j in range(by - r, by + r + 1):
                for k in range(bz - r, bz + r + 1):
                    out.extend(buckets.get((i, j, k), ()))
        return out

    # 14 directions: the 6 axes plus the 8 diagonals. Enough to tell a pocket
    # from a dent without the cost of a real sphere.
    d = 1.0 / math.sqrt(3.0)
    directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                  (d, d, d), (d, d, -d), (d, -d, d), (d, -d, -d),
                  (-d, d, d), (-d, d, -d), (-d, -d, d), (-d, -d, -d)]

    step = max(float(spacing), 0.8)
    free = []
    gx = lo[0]
    while gx <= hi[0]:
        gy = lo[1]
        while gy <= hi[1]:
            gz = lo[2]
            while gz <= hi[2]:
                p = (gx, gy, gz)
                local = near(p, PROBE_CLASH)
                inside = any((p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2
                             + (p[2] - a[2]) ** 2 < PROBE_CLASH ** 2
                             for a in local)
                if not inside:
                    free.append(p)
                gz += step
            gy += step
        gx += step

    buried = []
    for p in free:
        local = near(p, BURIAL_RADIUS)
        if not local:
            continue
        hitcount = 0
        for dx, dy, dz in directions:
            for t in (3.0, 5.0, 7.0):
                qx, qy, qz = p[0] + dx * t, p[1] + dy * t, p[2] + dz * t
                if any((qx - a[0]) ** 2 + (qy - a[1]) ** 2 + (qz - a[2]) ** 2
                       < PROBE_CLASH ** 2 for a in local):
                    hitcount += 1
                    break
        if hitcount / len(directions) >= MIN_BURIAL:
            buried.append((p, hitcount / len(directions)))

    if not buried:
        raise ToolError('No enclosed site was found on this structure. An open '
                        'surface, or a structure with its pocket collapsed, can '
                        'genuinely have none.')

    # Single-link clustering on the grid: neighbours within one step join up.
    index = {}
    for i, (p, _b) in enumerate(buried):
        index[(round(p[0] / step), round(p[1] / step), round(p[2] / step))] = i
    seen = set()
    clusters = []
    for key, i in index.items():
        if i in seen:
            continue
        stack, members = [key], []
        seen.add(i)
        while stack:
            k = stack.pop()
            members.append(index[k])
            kx, ky, kz = k
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    for ddz in (-1, 0, 1):
                        nk = (kx + ddx, ky + ddy, kz + ddz)
                        j = index.get(nk)
                        if j is not None and j not in seen:
                            seen.add(j)
                            stack.append(nk)
        if len(members) >= MIN_POCKET_POINTS:
            clusters.append(members)

    if not clusters:
        raise ToolError('Enclosed points were found but none formed a cavity of '
                        'at least %d grid points, so there is no pocket worth '
                        'reporting.' % MIN_POCKET_POINTS)

    out = []
    for members in clusters:
        pts = [buried[i][0] for i in members]
        burial = sum(buried[i][1] for i in members) / len(members)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        cz = sum(p[2] for p in pts) / len(pts)
        sx = max(p[0] for p in pts) - min(p[0] for p in pts)
        sy = max(p[1] for p in pts) - min(p[1] for p in pts)
        sz = max(p[2] for p in pts) - min(p[2] for p in pts)
        lining = sorted({
            '%s%s%s' % (a[3], a[4], (':' + a[5]) if a[5] else '')
            for a in atoms
            if any((a[0] - p[0]) ** 2 + (a[1] - p[1]) ** 2 + (a[2] - p[2]) ** 2 < 25
                   for p in pts[:400])
        })
        out.append({
            'centre': {'x': round(cx, 2), 'y': round(cy, 2), 'z': round(cz, 2)},
            'size': {'x': round(max(sx + 6, 16), 1), 'y': round(max(sy + 6, 16), 1),
                     'z': round(max(sz + 6, 16), 1)},
            'volume': round(len(pts) * step ** 3, 1),
            'points': len(pts),
            'burial': round(burial, 3),
            'residues': lining[:40],
            'residue_n': len(lining),
        })
    # Volume times enclosure: a big open groove and a tiny deep hole both score
    # lower than a real druggable pocket.
    out.sort(key=lambda p: -(p['volume'] * p['burial']))
    for i, p in enumerate(out):
        p['rank'] = i + 1
    return {
        'pockets': out[:int(top)],
        'found': len(out),
        'atoms': len(atoms),
        'spacing': step,
        'method': 'Grid buriedness: grid points outside the protein that are '
                  'enclosed in at least %d%% of 14 sampled directions, clustered '
                  'by adjacency and ranked by volume times enclosure.'
                  % int(MIN_BURIAL * 100),
        'not_fpocket': 'This is not fpocket and does not compute alpha spheres. '
                       'It is a geometric estimate meant to place a docking box, '
                       'and it should be checked against the known site when one '
                       'exists.',
    }


# ── Interaction fingerprint ─────────────────────────────────────────────────

IFP_TYPES = ('hbond_donor', 'hbond_acceptor', 'hydrophobic', 'aromatic',
             'cation', 'anion')


def interaction_fingerprint(contacts, residues=None):
    """A per-residue interaction bit string from a contact list.

    Takes the contacts the docking service already computes, rather than
    adding ProLIF and MDAnalysis to a service that is at its memory ceiling.
    The brief named ProLIF and said the dependency was already in the repo; it
    is not in requirements-render.txt, and adding it is a deploy-time decision
    rather than a code one.
    """
    if not isinstance(contacts, (list, tuple)):
        raise ToolError('Give the contact list from a docking run.')
    per_res = defaultdict(lambda: dict.fromkeys(IFP_TYPES, 0))
    for c in contacts:
        if not isinstance(c, dict):
            continue
        res = c.get('residue') or c.get('resname') or ''
        if not res:
            continue
        kind = str(c.get('type') or c.get('kind') or '').lower()
        bucket = None
        if 'donor' in kind:
            bucket = 'hbond_donor'
        elif 'accept' in kind:
            bucket = 'hbond_acceptor'
        elif 'hbond' in kind or 'hydrogen' in kind:
            bucket = 'hbond_acceptor'
        elif 'pi' in kind or 'aromatic' in kind or 'stack' in kind:
            bucket = 'aromatic'
        elif 'salt' in kind or 'ionic' in kind or 'cation' in kind:
            bucket = 'cation'
        elif 'anion' in kind:
            bucket = 'anion'
        elif 'hydroph' in kind or 'vdw' in kind or 'contact' in kind:
            bucket = 'hydrophobic'
        if bucket:
            per_res[res][bucket] = 1

    order = list(residues) if residues else sorted(per_res)
    bits, rows = [], []
    for res in order:
        vals = per_res.get(res, dict.fromkeys(IFP_TYPES, 0))
        bits.extend(vals[t] for t in IFP_TYPES)
        rows.append({'residue': res, **vals,
                     'total': sum(vals[t] for t in IFP_TYPES)})
    return {
        'residues': rows,
        'bits': ''.join(str(b) for b in bits),
        'length': len(bits),
        'types': list(IFP_TYPES),
        'interacting_residues': sum(1 for r in rows if r['total']),
        'method': 'Per-residue bits over %s, derived from the docking '
                  'service\'s own contact analysis.' % ', '.join(IFP_TYPES),
        'not_prolif': 'This is derived from geometric contacts, not ProLIF. '
                      'ProLIF and MDAnalysis are not dependencies of this '
                      'service and adding them needs a deploy decision.',
    }


def _residue_names(contacts):
    """Every residue named in a contact list, in first-seen order."""
    seen = []
    for c in contacts or ():
        if not isinstance(c, dict):
            continue
        res = c.get('residue') or c.get('resname') or ''
        if res and res not in seen:
            seen.append(res)
    return seen


def compare_poses(first, second):
    """Two contact lists compared over the union of their residues.

    Comparing two fingerprints built independently almost always refuses:
    each is ordered over only the residues its own pose happened to touch, so
    the two bit strings cover different residue sets and usually different
    lengths. Building both over the union of the two residue lists is what
    makes the comparison mean anything, and it is why this takes contact
    lists instead of two finished fingerprints.

    `compare_fingerprints` below still takes bit strings, for the case where
    both were already built over a known shared residue order.
    """
    if not isinstance(first, (list, tuple)) or not isinstance(second, (list, tuple)):
        raise ToolError('Give two contact lists, one per pose.')
    if not first or not second:
        raise ToolError('Both poses need at least one contact. Comparing a '
                        'pose against nothing would score zero and mean '
                        'nothing.')
    order = _residue_names(first)
    for res in _residue_names(second):
        if res not in order:
            order.append(res)
    if not order:
        raise ToolError('Neither contact list names a residue.')
    fp_a = interaction_fingerprint(first, residues=order)
    fp_b = interaction_fingerprint(second, residues=order)
    cmp_ = compare_fingerprints(fp_a, fp_b)
    touched_a = {r['residue'] for r in fp_a['residues'] if r['total']}
    touched_b = {r['residue'] for r in fp_b['residues'] if r['total']}
    return {
        **cmp_,
        'residue_order': order,
        'first': fp_a,
        'second': fp_b,
        'shared_residues': [r for r in order if r in touched_a and r in touched_b],
        'residues_only_first': [r for r in order if r in touched_a and r not in touched_b],
        'residues_only_second': [r for r in order if r in touched_b and r not in touched_a],
        'method': 'Both fingerprints built over the union of the two residue '
                  'lists (%d residues, %d bits), then compared bit by bit.'
                  % (len(order), fp_a['length']),
        'basis': 'Tanimoto over per-residue interaction bits. A high value '
                 'means the two poses touch the same residues in the same '
                 'ways. It does not say which pose is right.',
    }


def compare_fingerprints(a, b):
    """Tanimoto between two interaction fingerprints.

    This is what makes the tool worth having: predicted contacts against
    observed ones, or one pose against another.
    """
    sa = str((a or {}).get('bits') or a or '')
    sb = str((b or {}).get('bits') or b or '')
    if not sa or not sb:
        raise ToolError('Give two interaction fingerprints to compare.')
    if len(sa) != len(sb):
        raise ToolError('Those fingerprints cover different residue sets (%d '
                        'bits against %d), so they cannot be compared directly.'
                        % (len(sa), len(sb)))
    both = sum(1 for x, y in zip(sa, sb) if x == '1' and y == '1')
    either = sum(1 for x, y in zip(sa, sb) if x == '1' or y == '1')
    return {
        'shared': both,
        'either': either,
        'tanimoto': round(both / either, 4) if either else None,
        'only_a': sum(1 for x, y in zip(sa, sb) if x == '1' and y == '0'),
        'only_b': sum(1 for x, y in zip(sa, sb) if x == '0' and y == '1'),
        'note': 'Tanimoto is None when neither fingerprint has a single bit '
                'set, because there is nothing to compare.',
    }
