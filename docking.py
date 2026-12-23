"""Protein–ligand docking with AutoDock Vina.

Pipeline:
  receptor PDB  ──clean──▶ protein atoms ──Open Babel (+polar H, -xr)──▶ receptor.pdbqt
  ligand SMILES ──RDKit ETKDG + MMFF94──▶ 3D mol ──Open Babel──▶ ligand.pdbqt
  vina --receptor --ligand --center --size --exhaustiveness ──▶ poses.pdbqt
  poses ──Open Babel──▶ SDF  +  contact / H-bond analysis against the receptor

Jobs are handed to a fixed worker pool (DOCK_CONCURRENCY threads, each running
Vina on VINA_CPU cores) through a FIFO queue, and the client polls for progress
and queue position.
"""
import collections
import hashlib
import itertools
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

import numpy as np
from rdkit import Chem

from chem_tools import embed_3d, mol_from_smiles, ChemError

VINA_BIN = os.environ.get('VINA_BIN') or shutil.which('vina')
VINA_VERSION = None
if VINA_BIN:
    try:
        VINA_VERSION = subprocess.run([VINA_BIN, '--version'], capture_output=True, text=True, timeout=20).stdout.strip()[:80] or None
    except Exception:
        VINA_VERSION = None

# ── The second engine ────────────────────────────────────────────────────────
# smina is a Vina fork with its own scoring function and the same command-line
# interface, which is the whole reason consensus docking is cheap to build
# here: the receptor and ligand are prepared once and handed to both binaries
# unchanged, so the only difference between the two runs is the engine. A
# comparison where the inputs also differed would measure the preparation.
#
# Discovered the same way Vina is, and optional in the same way fpocket is on
# the API image: if the binary is absent the consensus route refuses with an
# explanation instead of quietly docking once and calling it a consensus.
SMINA_BIN = os.environ.get('SMINA_BIN') or shutil.which('smina')
SMINA_VERSION = None
if SMINA_BIN:
    try:
        out = subprocess.run([SMINA_BIN, '--version'], capture_output=True,
                             text=True, timeout=20)
        SMINA_VERSION = (out.stdout or out.stderr).strip().splitlines()[0][:80] or None
    except Exception:
        SMINA_VERSION = None
# Open Babel is imported only when there is a Vina binary to use it with.
# DOCKING_AVAILABLE has always required both, so when Vina is absent the import
# cannot change the outcome -- it just costs ~76 MB resident. That is the
# situation on the API host, where docking is mirrored for local development
# but actually runs on a separate machine, and where the service sits against
# a 512 MB tier. On the docking host Vina is present and this behaves exactly
# as before.
OPENBABEL_AVAILABLE = False
pybel = ob = None
if VINA_VERSION:
    try:
        from openbabel import pybel, openbabel as ob
        ob.obErrorLog.SetOutputLevel(0)
        OPENBABEL_AVAILABLE = True
    except Exception:  # pragma: no cover
        OPENBABEL_AVAILABLE = False

DOCKING_AVAILABLE = bool(OPENBABEL_AVAILABLE and VINA_VERSION)
CONSENSUS_AVAILABLE = bool(DOCKING_AVAILABLE and SMINA_VERSION)

# How far apart two top poses may sit and still count as agreement. These are
# the redocking bands from redock.py, deliberately: 2 Å is the convention for
# "reproduced the pose" in the docking literature and reusing it keeps one
# number meaning one thing across this codebase.
#
# Be careful what agreement means. Two engines agreeing says they made the
# same mistake or the same correct call, and nothing about which. It is
# evidence that the pose is not an artefact of one scoring function. It is not
# evidence that the pose is right. The payload says so and the page repeats it.
#
# Measured on this deployment, 2026-12-23, exhaustiveness 8, Vina 1.2.7
# against smina/Vinardo:
#
#   ligand and target                    verdict     apart    vina   vinardo
#   benzamidine into trypsin (3PTB)      agree      0.363 A  -6.07   -5.61
#   erlotinib into EGFR (1M17)           agree      0.414 A  -7.29   -7.85
#   imatinib into EGFR (1M17)            disagree   4.179 A  -9.25   -9.48
#
# The third row is the case worth building this for. Imatinib is not the drug
# for that site, and it scores better than erlotinib on both functions: -9.25
# against -7.29. A single score would rank it first. The two engines put it in
# different places 4.2 A apart, which is the signal that the score is not
# describing a pose either function is confident about. That is the whole
# argument for the feature, and the bands are not merely always-green.
CONSENSUS_AGREE_A = 2.0
CONSENSUS_MARGINAL_A = 3.0

# The scoring function the second engine uses. Vinardo, not smina's default,
# and this is the single most important line in the feature.
#
# smina's default scoring function IS Vina's. Running it with defaults
# compares two implementations of one function, which is close to a tautology:
# the first live run of this feature put the two top poses 0.031 A apart with
# a score gap of 0.00 kcal/mol. That reads as a resounding agreement and means
# almost nothing. Vinardo is separately parameterised against a different
# training set, so a pose both functions like is a genuinely independent
# result. Where the build has no Vinardo the code falls back to the default
# and labels the comparison as not independent.
SMINA_SCORING = os.environ.get('SMINA_SCORING', 'vinardo') or None

# ── Queue priority ───────────────────────────────────────────────────────────
# Lower runs first. The queue has always been a priority queue, but nothing
# read a subscriber's plan, so `docking_queue: priority` on the Researcher and
# Lab tiers sat in pricing.UNBUILT: the row was struck through on the pricing
# page because a paying user queued exactly like a free one.
#
# Three bands, and the gap between them is deliberate rather than 0/1/2 so a
# band can be inserted later without renumbering saved behaviour.
#
# A priority seat is not a reserved core. Everything already running keeps
# running: this decides who is next off the queue, not who gets interrupted.
# On a two-core box with an empty queue it changes nothing at all, which is the
# honest thing to say about it and is what the pricing page now says.
PRIORITY_PAID = 0
PRIORITY_FREE = 10
PRIORITY_VALIDATION = 20     # redocking checks yield to everybody's real work

MAX_BOX = 40.0
MAX_RECEPTOR_ATOMS = 40000
JOB_TTL = 3 * 3600

# ── Throughput knobs ─────────────────────────────────────────────────────────
# Tuned for a dedicated-core host. On a 4-core box the default (2 jobs x 2 cores)
# keeps every core busy while one job's single-threaded prep (Open Babel, ETKDG)
# overlaps with another job's Vina search.
DOCK_CONCURRENCY = max(1, int(os.environ.get('DOCK_CONCURRENCY', '2')))
VINA_CPU = os.environ.get('VINA_CPU', '2')
# Nice level for the Vina child. The old value of 19 existed only because Vina
# would starve gunicorn's health checks on a 0.1-vCPU free instance; on dedicated
# cores it just makes docking slower for no benefit.
DOCK_NICE = int(os.environ.get('DOCK_NICE', '0'))
VINA_TIMEOUT = int(os.environ.get('VINA_TIMEOUT', '900'))
# Per-caller fairness, in two layers.
#
# A single IP bucket is wrong for the audience: a whole class on one university
# NAT shares one address, so a per-IP cap of a few jobs locks out twenty people
# who are each behind it legitimately. But the IP is the only thing a client
# cannot forge, so it still has to be the backstop.
#
# Layer 1 — the caller: the account id if known, otherwise a random id the
#   browser keeps in local storage. Tight limits, because this tracks one person
#   at one desk. A determined abuser can rotate the id, which is what layer 2
#   is for.
# Layer 2 — the IP: much higher limits, sized so a whole lab fits under it while
#   a single machine hammering the queue still does not.
MAX_JOBS_PER_USER = max(1, int(os.environ.get('MAX_JOBS_PER_USER', '3')))
MAX_JOBS_PER_CLIENT = max(1, int(os.environ.get('MAX_JOBS_PER_CLIENT', '2')))
MAX_JOBS_PER_IP = max(1, int(os.environ.get('MAX_JOBS_PER_IP', '8')))
# Rolling-window cap, so sequential submissions are limited too, not just
# concurrent ones.
RATE_WINDOW_SEC = max(60, int(os.environ.get('RATE_WINDOW_SEC', '3600')))
MAX_JOBS_PER_WINDOW_USER = max(1, int(os.environ.get('MAX_JOBS_PER_WINDOW_USER', '100')))
MAX_JOBS_PER_WINDOW_CLIENT = max(1, int(os.environ.get('MAX_JOBS_PER_WINDOW_CLIENT', '40')))
MAX_JOBS_PER_WINDOW_IP = max(1, int(os.environ.get('MAX_JOBS_PER_WINDOW_IP', '400')))
MAX_QUEUE = max(1, int(os.environ.get('MAX_QUEUE', '60')))
RECEPTOR_CACHE_SIZE = max(0, int(os.environ.get('RECEPTOR_CACHE_SIZE', '24')))

# identity ─▶ deque of recent submission timestamps, for the rolling window.
_recent = {}
_recent_lock = threading.Lock()

_jobs = {}
_jobs_lock = threading.Lock()
# Priority queue, not FIFO: a redocking-validation run must never make somebody
# wait for their own docking. Entries are (priority, sequence, job_id, spec) —
# lower priority first, and the sequence number keeps it FIFO within a priority.
_queue = queue.PriorityQueue()
_seq = itertools.count()
_workers_started = False
_workers_lock = threading.Lock()
# clean-PDB sha1 ─▶ receptor pdbqt. Receptor prep is deterministic and costs
# several seconds, and users dock many ligands against the same target.
_rec_cache = collections.OrderedDict()
_rec_cache_lock = threading.Lock()


def _ensure_workers():
    """Start the worker pool on first submit (not at import — gunicorn may preload)."""
    global _workers_started
    with _workers_lock:
        if _workers_started:
            return
        for i in range(DOCK_CONCURRENCY):
            threading.Thread(target=_worker, name=f'dock-worker-{i}', daemon=True).start()
        _workers_started = True


def _worker():
    while True:
        _priority, _seq, job_id, spec = _queue.get()
        try:
            if spec.get('ligands'):
                _run_screen(job_id, spec)
            else:
                _run_job(job_id, spec)
        except Exception:  # pragma: no cover - _run_job handles its own errors
            pass
        finally:
            _queue.task_done()


def _cached_receptor_pdbqt(clean_pdb):
    if not RECEPTOR_CACHE_SIZE:
        return receptor_to_pdbqt(clean_pdb), False
    key = hashlib.sha1(clean_pdb.encode()).hexdigest()
    with _rec_cache_lock:
        if key in _rec_cache:
            _rec_cache.move_to_end(key)
            return _rec_cache[key], True
    pdbqt = receptor_to_pdbqt(clean_pdb)
    with _rec_cache_lock:
        _rec_cache[key] = pdbqt
        _rec_cache.move_to_end(key)
        while len(_rec_cache) > RECEPTOR_CACHE_SIZE:
            _rec_cache.popitem(last=False)
    return pdbqt, False

AA = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE',
      'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'HID', 'HIE', 'HIP', 'CYX', 'MSE', 'SEC', 'PYL'}
METALS = {'ZN', 'MG', 'MN', 'CA', 'FE', 'NI', 'CO', 'CU'}


class DockingError(ValueError):
    pass


# ── Receptor ─────────────────────────────────────────────────────────────────

def clean_receptor(pdb_text, chains=None, keep_metals=True):
    """Keep protein atoms (first model, first altloc) of the selected chains."""
    chains = set(c for c in (chains or []) if c)
    out = []
    seen_model = False
    n = 0
    for line in pdb_text.splitlines():
        rec = line[:6]
        if rec.startswith('MODEL'):
            if seen_model:
                break
            seen_model = True
            continue
        if rec.startswith('ENDMDL'):
            break
        if rec not in ('ATOM  ', 'HETATM'):
            continue
        resn = line[17:20].strip()
        chain = line[21:22]
        if chains and chain not in chains:
            continue
        is_protein = rec == 'ATOM  ' or resn in AA
        is_metal = keep_metals and rec == 'HETATM' and resn in METALS
        if not (is_protein or is_metal):
            continue
        alt = line[16:17]
        if alt not in (' ', 'A'):
            continue
        element = line[76:78].strip() if len(line) >= 78 else ''
        if element == 'H' or (not element and line[12:16].strip().startswith('H')):
            continue  # hydrogens are re-added consistently below
        line = line[:16] + ' ' + line[17:]
        out.append(line)
        n += 1
    if n == 0:
        raise DockingError('No protein atoms found in the receptor (check the chain selection)')
    if n > MAX_RECEPTOR_ATOMS:
        raise DockingError(f'Receptor too large ({n} atoms). Select fewer chains.')
    return '\n'.join(out) + '\nEND\n'


def receptor_to_pdbqt(clean_pdb):
    mol = pybel.readstring('pdb', clean_pdb)
    mol.OBMol.AddHydrogens(True, True, 7.4)  # polar only, protonation at pH 7.4
    text = mol.write('pdbqt', opt={'r': None, 'c': None, 'n': None})
    lines = [l for l in text.splitlines() if l.startswith(('ATOM', 'HETATM', 'TER'))]
    if not lines:
        raise DockingError('Receptor preparation failed')
    return '\n'.join(lines) + '\n'


AD_TYPES = {'A': 'C', 'NA': 'N', 'NS': 'N', 'OA': 'O', 'OS': 'O', 'SA': 'S', 'HD': 'H', 'HS': 'H'}


def parse_pdb_atoms(pdb_text, pdbqt=False):
    atoms = []
    for line in pdb_text.splitlines():
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        name = line[12:16].strip()
        if pdbqt:
            t = line[77:79].strip()
            el = AD_TYPES.get(t, t)
        else:
            el = line[76:78].strip() if len(line) >= 78 else ''
        el = el or re.sub(r'[^A-Za-z]', '', name)[:1]
        atoms.append({'name': name, 'resn': line[17:20].strip(), 'chain': line[21:22].strip(),
                      'resi': line[22:26].strip(), 'el': el.upper(), 'xyz': (x, y, z)})
    return atoms


# ── Ligand ───────────────────────────────────────────────────────────────────

def ligand_to_pdbqt(smiles=None, molblock=None):
    if molblock:
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        if mol is None:
            raise DockingError('Could not read the ligand structure')
        if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            mol = embed_3d(Chem.RemoveHs(mol))
        elif not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            mol = Chem.AddHs(mol, addCoords=True)
        canonical = Chem.MolToSmiles(Chem.RemoveHs(mol))
    else:
        try:
            base = mol_from_smiles(smiles)
        except ChemError as e:
            raise DockingError(str(e))
        if base.GetNumHeavyAtoms() > 120:
            raise DockingError('Ligand too large for docking (max 120 heavy atoms)')
        mol = embed_3d(base)
        canonical = Chem.MolToSmiles(base)
    obmol = pybel.readstring('mol', Chem.MolToMolBlock(mol))
    text = obmol.write('pdbqt')
    if 'ROOT' not in text:
        raise DockingError('Ligand preparation failed')
    return text, canonical, mol.GetNumHeavyAtoms()


# ── Results ──────────────────────────────────────────────────────────────────

def split_models(pdbqt):
    models, cur = [], []
    for line in pdbqt.splitlines():
        if line.startswith('MODEL'):
            cur = []
        elif line.startswith('ENDMDL'):
            models.append('\n'.join(cur) + '\n')
        else:
            cur.append(line)
    return models


def pose_to_sdf(model_pdbqt):
    try:
        mol = pybel.readstring('pdbqt', model_pdbqt)
        return mol.write('sdf')
    except Exception:
        return None


def analyze_contacts(pose_pdbqt, receptor_atoms, rec_xyz):
    lig = [a for a in parse_pdb_atoms(pose_pdbqt, pdbqt=True) if a['el'] != 'H']
    if not lig:
        return {'residues': [], 'hbonds': [], 'hydrophobic': 0}
    lig_xyz = np.array([a['xyz'] for a in lig])
    d = np.linalg.norm(rec_xyz[:, None, :] - lig_xyz[None, :, :], axis=2)
    close_rec, close_lig = np.where(d <= 4.0)
    residues = {}
    hbonds = []
    hydrophobic = 0
    for ri, li in zip(close_rec, close_lig):
        ra, la = receptor_atoms[ri], lig[li]
        key = f"{ra['resn']} {ra['chain']}{ra['resi']}"
        dist = float(d[ri, li])
        residues[key] = min(residues.get(key, 99.0), dist)
        if ra['el'] in ('N', 'O') and la['el'] in ('N', 'O') and dist <= 3.5:
            hbonds.append({'residue': key, 'protein_atom': ra['name'], 'ligand_atom': la['name'],
                           'distance': round(dist, 2), 'p': ra['xyz'], 'l': la['xyz']})
        elif ra['el'] == 'C' and la['el'] == 'C' and dist <= 4.0:
            hydrophobic += 1
    res_list = sorted(({'residue': k, 'min_distance': round(v, 2)} for k, v in residues.items()),
                      key=lambda r: r['min_distance'])
    return {'residues': res_list, 'hbonds': hbonds, 'hydrophobic': hydrophobic}


# ── Jobs ─────────────────────────────────────────────────────────────────────

def _update(job_id, **kw):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            job.update(kw)


def rss_mb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return round(int(line.split()[1]) / 1024)
    except Exception:
        return None


def _log(job_id, msg):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            job['log'].append(f"[{time.strftime('%H:%M:%S')}] {msg}")


def _cleanup_jobs():
    now = time.time()
    with _jobs_lock:
        for jid in [j for j, v in _jobs.items() if now - v['created'] > JOB_TTL]:
            del _jobs[jid]


def client_ip(request):
    """The caller's IP, read from the proxy header.

    Caddy *appends* the real peer address to any X-Forwarded-For the client
    sent, so the last entry is the one the proxy added and the only one a
    client cannot forge. Taking the first entry would let anyone bypass the
    rate limit by sending their own header.
    """
    xff = request.headers.get('X-Forwarded-For', '')
    if xff:
        parts = [p.strip() for p in xff.split(',') if p.strip()]
        if parts:
            return parts[-1]
    return request.remote_addr or 'unknown'


_CLIENT_ID_RE = re.compile(r'^[A-Za-z0-9_-]{8,64}$')


def client_id(request):
    """A per-browser id the client supplies, used only to subdivide an IP.

    This is not a security boundary — anyone can rotate it — which is exactly
    why the IP backstop exists. Its job is to stop twenty people behind one
    campus NAT from sharing one bucket.
    """
    cid = (request.headers.get('X-SmileBERTa-Client') or '').strip()
    return cid if _CLIENT_ID_RE.match(cid) else None


def _buckets(user_id, ip, cid):
    """The (identity, concurrent limit, window limit) pairs a job must satisfy.

    Checked in order, narrowest first, so the message a user sees is about
    their own usage rather than the shared backstop whenever possible.
    """
    out = []
    if user_id is not None:
        out.append((('u', user_id), MAX_JOBS_PER_USER, MAX_JOBS_PER_WINDOW_USER))
    elif cid:
        out.append((('c', cid), MAX_JOBS_PER_CLIENT, MAX_JOBS_PER_WINDOW_CLIENT))
    # The IP backstop always applies, including to signed-in callers.
    out.append((('ip', ip or 'unknown'), MAX_JOBS_PER_IP, MAX_JOBS_PER_WINDOW_IP))
    return out


def _check_window(ident, limit, weight=1.0):
    """Rolling-window rate limit. Raises DockingError when the caller is over it.

    Each entry carries a weight so some jobs can cost less than a full slot:
    redocking validations are short, reproducible and worth encouraging, so they
    count at half weight.
    """
    now = time.time()
    cutoff = now - RATE_WINDOW_SEC
    with _recent_lock:
        # Drop identities that have gone quiet, so this cannot grow without bound.
        for key in [k for k, v in _recent.items() if not v or v[-1][0] < cutoff]:
            if key != ident:
                del _recent[key]
        hits = _recent.setdefault(ident, collections.deque())
        while hits and hits[0][0] < cutoff:
            hits.popleft()
        if sum(w for _ts, w in hits) + weight > limit:
            wait = int((hits[0][0] + RATE_WINDOW_SEC - now) / 60) + 1
            raise DockingError(
                f'Rate limit reached: {limit} docking jobs per '
                f'{RATE_WINDOW_SEC // 60} minutes. Try again in about {wait} minute'
                f'{"s" if wait != 1 else ""}.')
        hits.append((now, weight))


def _release_window(ident):
    """Undo the slot taken by _check_window when the job never gets queued."""
    with _recent_lock:
        hits = _recent.get(ident)
        if hits:
            hits.pop()


def submit(params, user_id=None, ip=None, cid=None, validation=None, priority=0,
           rate_weight=1.0, consensus=False, max_ligands=1):
    """Queue a docking job and return its id.

    `validation` is set only by redock.py, never from a request body: it carries
    the crystal pose a redocking run is scored against. `priority` 1 puts the job
    behind every ordinary dock, and `rate_weight` is what it costs the caller's
    hourly allowance.

    `consensus` runs smina over the same prepared inputs after Vina and reports
    how far apart the two top poses sit. It is a parameter rather than its own
    job kind because everything up to the search is identical, and preparing
    the receptor twice would be both slower and less comparable.
    """
    if not DOCKING_AVAILABLE:
        raise DockingError('Docking engine is not installed on this server')
    if consensus and not CONSENSUS_AVAILABLE:
        raise DockingError(
            'The second docking engine (smina) is not installed on this server, '
            'so a consensus cannot be run. An ordinary docking run still works.')
    receptor = params.get('receptor_pdb') or ''
    if len(receptor) < 100:
        raise DockingError('Receptor PDB is required')

    # A screen is a list of ligands into one site: one job, one queue slot,
    # one receptor preparation. Submitting them as separate jobs would be
    # slower (receptor prep repeated per ligand) and would let one caller's
    # screen fill the queue ahead of everybody else's single docks.
    ligands = params.get('ligands')
    if ligands is not None:
        if not isinstance(ligands, (list, tuple)):
            raise DockingError('`ligands` must be a list of SMILES')
        ligands = [str(s).strip() for s in ligands if str(s or '').strip()]
        if not ligands:
            raise DockingError('Give at least one ligand to screen')
        if len(ligands) > max_ligands:
            raise DockingError(
                'This plan allows %d ligand%s in one screen and you sent %d.'
                % (max_ligands, '' if max_ligands == 1 else 's', len(ligands)))
    elif not (params.get('ligand_smiles') or params.get('ligand_molblock')):
        raise DockingError('Ligand SMILES is required')
    try:
        center = [float(v) for v in params['center']]
        size = [float(v) for v in params['size']]
        assert len(center) == 3 and len(size) == 3
    except Exception:
        raise DockingError('Box center and size must be three numbers each')
    if any(s <= 4 or s > MAX_BOX for s in size):
        raise DockingError(f'Box edges must be between 4 and {MAX_BOX:g} Å')
    exh = max(1, min(int(params.get('exhaustiveness', 8)), 32))
    modes = max(1, min(int(params.get('num_modes', 9)), 20))
    _cleanup_jobs()
    buckets = _buckets(user_id, ip, cid)
    # Rolling window first: it is the cheap check and the one that stops a
    # script submitting thousands of jobs back to back. Every bucket must pass;
    # charged slots are refunded if a later check refuses the job.
    charged = []
    try:
        for ident, _max_active, max_window in buckets:
            _check_window(ident, max_window, rate_weight)
            charged.append(ident)
    except DockingError:
        for ident in charged:
            _release_window(ident)
        raise

    # The job is attributed to the narrowest bucket, which is the one that
    # should see it as "yours" when counting concurrent jobs.
    own = buckets[0][0]
    job_id = uuid.uuid4().hex[:12]
    active = ('queued', 'preparing', 'running')
    try:
        with _jobs_lock:
            pending = [j for j in _jobs.values() if j['status'] in active]
            if len(pending) >= MAX_QUEUE:
                raise DockingError('The docking queue is full right now — please try again in a few minutes')
            for ident, max_active, _mw in buckets:
                mine = sum(1 for j in pending if ident in j.get('idents', ()))
                if mine >= max_active:
                    shared = ident[0] == 'ip' and len(buckets) > 1
                    raise DockingError(
                        f'{"This network already has" if shared else "You already have"} {mine} '
                        f'docking job{"s" if mine != 1 else ""} running or queued '
                        f'(limit {max_active}). Wait for one to finish.')
            ahead = len(pending)
            _jobs[job_id] = {'id': job_id, 'user_id': user_id, 'ident': own,
                             'idents': tuple(b[0] for b in buckets), 'status': 'queued',
                             'progress': 0,
                             'message': f'Waiting in queue (position {ahead})' if ahead else 'Starting',
                             'log': [], 'created': time.time(), 'result': None, 'error': None}
    except DockingError:
        # Do not charge the caller a rate-limit slot for a job we refused.
        for ident in charged:
            _release_window(ident)
        raise
    _ensure_workers()
    _queue.put((priority, next(_seq), job_id,
                {'receptor_pdb': receptor, 'chains': params.get('chains'),
                 'smiles': params.get('ligand_smiles'), 'molblock': params.get('ligand_molblock'),
                 'center': center, 'size': size, 'exhaustiveness': exh, 'num_modes': modes,
                 'validation': validation, 'consensus': bool(consensus),
                 'ligands': ligands}))
    return job_id


def queue_stats():
    with _jobs_lock:
        running = sum(1 for j in _jobs.values() if j['status'] in ('preparing', 'running'))
        queued = sum(1 for j in _jobs.values() if j['status'] == 'queued')
    return {'running': running, 'queued': queued, 'concurrency': DOCK_CONCURRENCY,
            'vina_cpu': VINA_CPU, 'receptors_cached': len(_rec_cache)}


def engines():
    """Which docking engines this host actually has.

    Served so a page can hide or explain the consensus option instead of
    offering it and failing, which is how the pocket finder reports fpocket.
    """
    return {
        'vina': {'available': bool(VINA_VERSION), 'version': VINA_VERSION},
        'smina': {'available': bool(SMINA_VERSION), 'version': SMINA_VERSION,
                  'citation': 'Koes, D. R.; Baumgartner, M. P.; Camacho, C. J. '
                              'Lessons Learned in Empirical Scoring with smina '
                              'from the CSAR 2011 Benchmarking Exercise. '
                              'J. Chem. Inf. Model. 2013, 53, 1893-1904.'},
        'consensus': {'available': CONSENSUS_AVAILABLE,
                      'message': (None if CONSENSUS_AVAILABLE else
                                  'smina is not installed on this docking host, '
                                  'so only AutoDock Vina is available.')},
    }


def get_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return None
        # 'ident' holds the account id or the client IP — never send it to a
        # caller, who may not be the person who submitted the job.
        out = {k: v for k, v in job.items() if k not in ('user_id', 'ident', 'idents')}
        out['log'] = list(job['log'])
        out['elapsed'] = round(time.time() - job['created'], 1)
        if job['status'] == 'queued':
            ahead = sum(1 for j in _jobs.values()
                        if j['status'] == 'queued' and j['created'] < job['created'])
            out['queue_position'] = ahead + 1
            out['message'] = f'Waiting in queue (position {ahead + 1})' if ahead else 'Starting shortly'
        return out


VINA_MEM_MB = int(os.environ.get('VINA_MEM_MB', '1200'))


def _limit_child():
    """Optional nice level + a hard address-space cap so Vina can never take the container down."""
    if DOCK_NICE:
        os.nice(DOCK_NICE)
    try:
        import resource
        cap = VINA_MEM_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except Exception:
        pass


def _run_screen(job_id, spec):
    """Dock a list of ligands into one site and rank them (Phase 7.11).

    One job, not N jobs. The receptor is cleaned and converted to PDBQT once
    and every ligand reuses it, which is most of the saving: receptor prep is
    the slow serial part and is why submitting a hundred separate docks would
    be both slower and a denial of service against the queue. It also keeps
    one caller's screen in one queue slot, so a screen cannot starve everybody
    else's single docks the way a hundred queued jobs would.

    A ligand that fails is recorded with its reason and the screen continues.
    Twenty good results and five explained failures is a useful answer; the
    whole run dying on one unparseable SMILES is not.

    The ranking is by Vina affinity and nothing else. Scores from one scoring
    function in one pocket are comparable to each other, which is exactly the
    case a screen is, and that is the only comparison this makes. It does not
    predict activity and the payload says so.
    """
    receptor_pdb, chains = spec['receptor_pdb'], spec['chains']
    center, size = spec['center'], spec['size']
    exh, modes = spec['exhaustiveness'], 1      # one pose per ligand: only the best matters
    ligands = spec['ligands']
    workdir = tempfile.mkdtemp(prefix='screen_')
    try:
        import sys
        if 'models' in sys.modules:
            try:
                sys.modules['models'].unload_all()
            except Exception:
                pass
        _update(job_id, status='preparing', progress=1, message='Preparing receptor')
        clean = clean_receptor(receptor_pdb, chains)
        rec_atoms = parse_pdb_atoms(clean)
        rec_pdbqt, cached = _cached_receptor_pdbqt(clean)
        rec_xyz = np.array([a['xyz'] for a in rec_atoms])
        rec_path = os.path.join(workdir, 'receptor.pdbqt')
        with open(rec_path, 'w') as f:
            f.write(rec_pdbqt)
        _log(job_id, 'Receptor prepared once for %d ligands%s'
                     % (len(ligands), ' (reused from cache)' if cached else ''))

        hits, failures = [], []
        started = time.time()
        for i, smiles in enumerate(ligands):
            pct = 3 + int(94 * i / max(1, len(ligands)))
            _update(job_id, status='running', progress=pct,
                    message='Docking %d of %d' % (i + 1, len(ligands)))
            try:
                lig_pdbqt, canonical, heavy = ligand_to_pdbqt(smiles=smiles)
                lig_path = os.path.join(workdir, 'lig_%d.pdbqt' % i)
                out_path = os.path.join(workdir, 'out_%d.pdbqt' % i)
                with open(lig_path, 'w') as f:
                    f.write(lig_pdbqt)
                cmd = [VINA_BIN, '--receptor', rec_path, '--ligand', lig_path,
                       '--center_x', f'{center[0]:.3f}', '--center_y', f'{center[1]:.3f}',
                       '--center_z', f'{center[2]:.3f}',
                       '--size_x', f'{size[0]:.2f}', '--size_y', f'{size[1]:.2f}',
                       '--size_z', f'{size[2]:.2f}',
                       '--exhaustiveness', str(exh), '--num_modes', str(modes),
                       '--cpu', str(VINA_CPU), '--seed', '42', '--out', out_path]
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=VINA_TIMEOUT, preexec_fn=_limit_child)
                if proc.returncode != 0 or not os.path.exists(out_path):
                    raise DockingError('Vina failed on this ligand')
                with open(out_path) as f:
                    models = split_models(f.read())
                m = re.search(r'REMARK VINA RESULT:\s+(-?\d+\.\d+)', models[0]) if models else None
                if not m:
                    raise DockingError('no pose produced')
                pose = models[0]
                hits.append({
                    'rank': 0,                      # filled in after sorting
                    'smiles': canonical,
                    'input_smiles': smiles,
                    'affinity': float(m.group(1)),
                    'heavy_atoms': heavy,
                    # Ligand efficiency, which is the number a medicinal chemist
                    # actually ranks on: affinity divided by heavy atoms. Without
                    # it a screen just finds the biggest molecule, because Vina's
                    # score grows with size.
                    'ligand_efficiency': round(float(m.group(1)) / heavy, 3) if heavy else None,
                    'sdf': pose_to_sdf(pose),
                    'interactions': analyze_contacts(pose, rec_atoms, rec_xyz),
                })
            except (DockingError, ChemError) as e:
                failures.append({'smiles': smiles, 'reason': str(e)[:160]})
                _log(job_id, 'Skipped %s: %s' % (smiles[:40], str(e)[:80]))
            except Exception as e:                       # pragma: no cover
                failures.append({'smiles': smiles, 'reason': str(e)[:160]})

        if not hits:
            raise DockingError('No ligand in this set could be docked. '
                               + (failures[0]['reason'] if failures else ''))
        hits.sort(key=lambda h: h['affinity'])
        for n, h in enumerate(hits, start=1):
            h['rank'] = n
        _log(job_id, 'Screen done: %d docked, %d skipped, best %.2f kcal/mol (%.0fs)'
                     % (len(hits), len(failures), hits[0]['affinity'],
                        time.time() - started))
        _update(job_id, status='done', progress=100, message='Complete', result={
            'screen': True,
            'center': center, 'size': size, 'exhaustiveness': exh,
            'receptor_pdb': clean,
            'docked': len(hits), 'skipped': len(failures),
            'hits': hits, 'failures': failures,
            'elapsed_seconds': round(time.time() - started),
            'basis': ('Ranked by AutoDock Vina affinity in one pocket with one '
                      'receptor preparation, which is the one comparison these '
                      'scores support. Ligand efficiency, the affinity divided '
                      'by heavy atom count, is shown beside it because the two '
                      'mislead in opposite directions: Vina scores grow with '
                      'molecular size, so affinity alone favours the biggest '
                      'molecule in the set, while efficiency favours the '
                      'smallest and will happily rank ethanol first. Read both '
                      'columns, and compare molecules of similar size to each '
                      'other.'),
            'caveat': ('A docking score is not a prediction of activity. This '
                       'orders a set for which compounds to look at first, and '
                       'a hit list from it still has to be tested. One pose '
                       'per ligand was kept, so nothing here says whether the '
                       'pose is the right one: redock a few of the top hits '
                       'before trusting the order.'),
        })
    except (DockingError, ChemError) as e:
        _log(job_id, 'Error: ' + str(e))
        _update(job_id, status='error', error=str(e), message='Failed')
    except Exception as e:                                 # pragma: no cover
        _log(job_id, 'Unexpected error: ' + str(e))
        _update(job_id, status='error', error='Unexpected error: ' + str(e),
                message='Failed')
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


_SMINA_SCORE_RE = re.compile(
    r'REMARK\s+(?:minimizedAffinity|CNNaffinity|VINA RESULT:)\s+(-?\d+\.?\d*)')


def _parse_smina_poses(pdbqt_text):
    """Scored poses out of a smina output file.

    smina writes `REMARK minimizedAffinity <kcal/mol>` where Vina writes
    `REMARK VINA RESULT: <affinity> <rmsd_lb> <rmsd_ub>`. Some builds emit the
    Vina form instead, so both are accepted. A model with no score line at all
    is skipped rather than defaulted to zero, because a zero affinity would
    sort to the top of a comparison and look like a perfect result.
    """
    poses = []
    for i, model in enumerate(split_models(pdbqt_text)):
        m = _SMINA_SCORE_RE.search(model)
        if not m:
            continue
        poses.append({'mode': i + 1, 'affinity': float(m.group(1)),
                      'pdbqt': model, 'sdf': pose_to_sdf(model)})
    return poses


def _pose_rmsd(sdf_a, sdf_b):
    """Heavy-atom RMSD between two poses of the same ligand, as docked.

    `CalcRMS`, never `GetBestRMS`. GetBestRMS superposes the two molecules
    before measuring, which answers "are these the same shape" when the
    question here is "are these in the same place in the pocket". The same
    rule is written down in redock.py and for the same reason; superposing
    would turn two poses in opposite ends of the site into a perfect match.

    Returns None rather than a number when it cannot be measured, so a
    failure can never be read as agreement.
    """
    try:
        from rdkit.Chem import rdMolAlign
        a = Chem.MolFromMolBlock(sdf_a, sanitize=False, removeHs=True)
        b = Chem.MolFromMolBlock(sdf_b, sanitize=False, removeHs=True)
        if a is None or b is None:
            return None
        if a.GetNumAtoms() != b.GetNumAtoms():
            return None
        return round(float(rdMolAlign.CalcRMS(a, b)), 3)
    except Exception:
        return None


def _consensus_verdict(rmsd):
    if rmsd is None:
        return 'not measured', ('The two poses could not be compared, so this '
                                'run says nothing either way.')
    if rmsd <= CONSENSUS_AGREE_A:
        return 'agree', ('Both engines put the ligand in the same place, within '
                         '%.1f A. That means the pose does not depend on one '
                         'scoring function. It does not mean the pose is right.'
                         % CONSENSUS_AGREE_A)
    if rmsd <= CONSENSUS_MARGINAL_A:
        return 'partial', ('The two top poses overlap but differ in detail. '
                           'Compare the contacts before trusting either.')
    return 'disagree', ('The engines put the ligand in different places. At '
                        'least one of them is wrong, and the scores alone will '
                        'not tell you which. Treat this result as unresolved.')


def _run_smina(job_id, workdir, rec_path, lig_path, center, size, exh, modes,
               scoring=None):
    """Dock again with smina, over the inputs Vina has already been given.

    `scoring` matters more than anything else here. smina's default scoring
    function *is* Vina's, so running it with defaults compares two
    implementations of one function rather than two opinions: the first live
    run of this feature put the two top poses 0.031 A apart with a score gap
    of 0.00, which looks like a triumph and is very nearly a tautology.

    The default is therefore Vinardo, a re-parameterised function published
    separately, which makes the second opinion actually independent. If the
    build does not have it the caller falls back to smina's default and the
    payload says which function ran, because a consensus between two copies of
    one function has to be labelled as that.
    """
    out_path = os.path.join(workdir, 'smina_%s.pdbqt' % (scoring or 'default'))
    cmd = [SMINA_BIN, '--receptor', rec_path, '--ligand', lig_path,
           '--center_x', f'{center[0]:.3f}', '--center_y', f'{center[1]:.3f}',
           '--center_z', f'{center[2]:.3f}',
           '--size_x', f'{size[0]:.2f}', '--size_y', f'{size[1]:.2f}',
           '--size_z', f'{size[2]:.2f}',
           '--exhaustiveness', str(exh), '--num_modes', str(modes),
           '--energy_range', '4', '--cpu', str(VINA_CPU), '--seed', '42',
           '--quiet', '--out', out_path]
    if scoring:
        cmd += ['--scoring', scoring]
    start = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=VINA_TIMEOUT, preexec_fn=_limit_child)
    if proc.returncode != 0 or not os.path.exists(out_path):
        tail = (proc.stdout or '') + (proc.stderr or '')
        lines = [l for l in tail.strip().splitlines() if l.strip()]
        raise DockingError('smina failed: %s'
                           % (' | '.join(lines[-3:])[:220]
                              or 'exit code %s' % proc.returncode))
    with open(out_path) as f:
        poses = _parse_smina_poses(f.read())
    if not poses:
        raise DockingError('smina produced no scored poses')
    _log(job_id, 'smina (%s): %d poses, best %.2f kcal/mol (%.0fs)'
                 % (scoring or 'default scoring', len(poses),
                    poses[0]['affinity'], time.time() - start))
    return poses


def _run_second_engine(job_id, workdir, rec_path, lig_path, center, size,
                       exh, modes):
    """smina with an independent scoring function, falling back if absent.

    Returns (poses, scoring_name, independent). `independent` is False when
    the run used smina's default, which is Vina's own function: the result is
    then a check of one function's implementation, not a second opinion, and
    every surface that shows it has to say so.
    """
    for scoring in (SMINA_SCORING, None):
        try:
            poses = _run_smina(job_id, workdir, rec_path, lig_path, center,
                               size, exh, modes, scoring=scoring)
            return poses, (scoring or 'vina (smina default)'), bool(scoring)
        except DockingError as e:
            if scoring is None:
                raise
            _log(job_id, 'smina has no "%s" scoring function here (%s); '
                         'falling back to its default, which is Vina\'s own'
                         % (scoring, str(e)[:120]))
    raise DockingError('smina produced no result')


def _run_job(job_id, spec):
    receptor_pdb, chains = spec['receptor_pdb'], spec['chains']
    smiles, molblock = spec['smiles'], spec['molblock']
    center, size = spec['center'], spec['size']
    exh, modes = spec['exhaustiveness'], spec['num_modes']
    workdir = tempfile.mkdtemp(prefix='dock_')
    try:
        # If this runs inside the ML API, free the transformer models first.
        import sys
        if 'models' in sys.modules:
            try:
                sys.modules['models'].unload_all()
            except Exception:
                pass
        _update(job_id, status='preparing', progress=2, message='Preparing receptor')
        clean = clean_receptor(receptor_pdb, chains)
        rec_atoms = parse_pdb_atoms(clean)
        _log(job_id, f'Receptor cleaned: {len(rec_atoms)} heavy atoms kept')
        rec_pdbqt, cached = _cached_receptor_pdbqt(clean)
        _log(job_id, 'Receptor reused from cache (same structure and chains)' if cached else
                     'Polar hydrogens added at pH 7.4, AutoDock atom types assigned')

        _update(job_id, progress=6, message='Preparing ligand')
        lig_pdbqt, canonical, heavy = ligand_to_pdbqt(smiles, molblock)
        torsions = len(re.findall(r'^BRANCH', lig_pdbqt, re.M))
        _log(job_id, f'Ligand embedded (ETKDG + MMFF94): {heavy} heavy atoms, {torsions} rotatable torsions')

        rec_path = os.path.join(workdir, 'receptor.pdbqt')
        lig_path = os.path.join(workdir, 'ligand.pdbqt')
        out_path = os.path.join(workdir, 'out.pdbqt')
        with open(rec_path, 'w') as f:
            f.write(rec_pdbqt)
        with open(lig_path, 'w') as f:
            f.write(lig_pdbqt)

        cmd = [VINA_BIN, '--receptor', rec_path, '--ligand', lig_path,
               '--center_x', f'{center[0]:.3f}', '--center_y', f'{center[1]:.3f}', '--center_z', f'{center[2]:.3f}',
               '--size_x', f'{size[0]:.2f}', '--size_y', f'{size[1]:.2f}', '--size_z', f'{size[2]:.2f}',
               '--exhaustiveness', str(exh), '--num_modes', str(modes), '--energy_range', '4',
               '--cpu', str(VINA_CPU), '--seed', '42', '--out', out_path]
        _update(job_id, status='running', progress=10, message='Vina: computing grid maps & Monte-Carlo search')
        _log(job_id, f'Search box center ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}) '
                     f'size {size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} Å, exhaustiveness {exh}')
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                preexec_fn=_limit_child)
        stars = 0
        tail = []
        start = time.time()
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            tail.append(ch)
            if ch == '*':
                stars += 1
                _update(job_id, progress=min(97, 10 + int(stars / 51 * 87)))
            if time.time() - start > VINA_TIMEOUT:
                proc.kill()
                raise DockingError('Docking timed out — try a smaller box or lower exhaustiveness')
        proc.wait()
        output = ''.join(tail)
        if proc.returncode != 0 or not os.path.exists(out_path):
            lines = [l for l in output.strip().splitlines() if l.strip()]
            msg = ' | '.join(lines[-3:]) if lines else f'Vina failed (exit code {proc.returncode})'
            if proc.returncode < 0 or 'bad_alloc' in output or 'memory' in output.lower():
                msg = f'Vina ran out of memory (limit {VINA_MEM_MB} MB). Try a smaller box. [{msg[:160]}]'
            raise DockingError(msg[:300])

        with open(out_path) as f:
            poses_pdbqt = f.read()
        rec_xyz = np.array([a['xyz'] for a in rec_atoms])
        poses = []
        for i, model in enumerate(split_models(poses_pdbqt)):
            m = re.search(r'REMARK VINA RESULT:\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)', model)
            if not m:
                continue
            poses.append({'mode': i + 1, 'affinity': float(m.group(1)),
                          'rmsd_lb': float(m.group(2)), 'rmsd_ub': float(m.group(3)),
                          'pdbqt': model, 'sdf': pose_to_sdf(model),
                          'interactions': analyze_contacts(model, rec_atoms, rec_xyz)})
        if not poses:
            raise DockingError('Vina produced no poses')
        _log(job_id, f'Done: {len(poses)} poses, best affinity {poses[0]["affinity"]:.2f} kcal/mol '
                     f'({time.time() - start:.0f}s)')
        result = {'ligand_smiles': canonical, 'center': center, 'size': size,
                  'exhaustiveness': exh, 'poses': poses, 'receptor_pdb': clean}

        if spec.get('consensus'):
            # The second engine, over the receptor and ligand files Vina has
            # just used. Nothing is re-prepared: if the two runs differed in
            # protonation or conformer the comparison would be measuring the
            # preparation rather than the scoring functions.
            _update(job_id, status='running', progress=97,
                    message='smina: second scoring function')
            try:
                s_poses, scoring, independent = _run_second_engine(
                    job_id, workdir, rec_path, lig_path, center, size, exh, modes)
                rmsd = _pose_rmsd(poses[0]['sdf'], s_poses[0]['sdf'])
                verdict, why = _consensus_verdict(rmsd)
                if not independent:
                    why = ('This host has only smina\'s default scoring '
                           'function, which is Vina\'s own, so the two runs '
                           'used the same function. Treat this as a check that '
                           'the search is reproducible, not as a second '
                           'opinion. ') + why
                s_top = s_poses[0]
                s_top['interactions'] = analyze_contacts(s_top['pdbqt'], rec_atoms, rec_xyz)
                result['consensus'] = {
                    'available': True,
                    'independent': independent,
                    'second_scoring': scoring,
                    'engines': [
                        {'name': 'AutoDock Vina', 'version': VINA_VERSION,
                         'scoring': 'vina', 'best_affinity': poses[0]['affinity'],
                         'poses': len(poses)},
                        {'name': 'smina', 'version': SMINA_VERSION,
                         'scoring': scoring, 'best_affinity': s_top['affinity'],
                         'poses': len(s_poses)},
                    ],
                    'top_pose_rmsd': rmsd,
                    'verdict': verdict,
                    'why': why,
                    # Only when both runs used the same scoring function.
                    # Vina kcal/mol and Vinardo kcal/mol are different scales,
                    # and subtracting them would invite exactly the comparison
                    # the caveat above tells people not to make.
                    'affinity_gap': (None if independent else
                                     round(abs(poses[0]['affinity']
                                               - s_top['affinity']), 2)),
                    'smina_top_pose': {'affinity': s_top['affinity'],
                                       'sdf': s_top['sdf'],
                                       'interactions': s_top['interactions']},
                    'bands': {'agree_angstrom': CONSENSUS_AGREE_A,
                              'marginal_angstrom': CONSENSUS_MARGINAL_A},
                    'basis': ('Both engines were given the same receptor PDBQT, '
                              'the same ligand conformer and the same box, so '
                              'the only difference is the scoring function: '
                              'Vina\'s against %s. RMSD is symmetry-corrected '
                              'heavy-atom CalcRMS between the two top poses, '
                              'measured where they sit in the pocket with no '
                              'superposition first. The bands are the '
                              'redocking convention and are not separately '
                              'validated for comparing engines.' % scoring),
                    'caveat': ('Agreement means the pose does not depend on one '
                               'scoring function. It is not evidence the pose '
                               'is correct: two engines can be wrong together, '
                               'and smina is a fork of Vina, so they share '
                               'assumptions as well as code. Affinities from '
                               'two different scoring functions are on '
                               'different scales and should not be subtracted '
                               'to judge which pose is better.'),
                }
                _log(job_id, 'Consensus: top poses %s A apart -> %s'
                             % (rmsd if rmsd is not None else '?', verdict))
            except (DockingError, ChemError) as e:
                # The Vina result is good and is returned. Only the second
                # opinion is missing, and saying which is the honest answer.
                result['consensus'] = {'available': False, 'error': str(e)[:240],
                                       'note': 'The AutoDock Vina result above '
                                               'is unaffected.'}
                _log(job_id, 'Consensus unavailable: %s' % str(e)[:160])
        if spec.get('validation'):
            # A redocking run: measure every pose against the crystal pose it was
            # supposed to reproduce. Imported here so docking.py keeps working on
            # a host that has no redock.py.
            import redock
            result['validation'] = redock.score(spec['validation']['crystal_sdf'], poses)
            v = result['validation']
            _log(job_id, f"Validation: top-pose RMSD {v['top_pose']['rmsd']} Å → {v['verdict']}"
                         if v.get('top_pose') else f"Validation could not be scored: {v.get('error')}")
        _update(job_id, status='done', progress=100, message='Complete', result=result)
    except (DockingError, ChemError) as e:
        _log(job_id, 'Error: ' + str(e))
        _update(job_id, status='error', error=str(e), message='Failed')
    except Exception as e:  # pragma: no cover
        _log(job_id, 'Unexpected error: ' + str(e))
        _update(job_id, status='error', error='Unexpected error: ' + str(e), message='Failed')
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
