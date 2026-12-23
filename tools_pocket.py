"""Binding-site detection with fpocket.

Why this module exists at all
-----------------------------
`tools_chem.find_pockets` is a geometric burial-count pocket finder written
here. It was validated against two structures whose true site is known from
the crystal ligand, with the ligand stripped first:

    burial    3PTB (BEN)    1M17 (AQ4)
    0.55      11.7 A        11.2 A
    0.70       6.5 A        10.0 A
    0.80      no pocket      2.6 A

No threshold worked on both, and 6 to 11 A from the true centre is too far to
place a docking box: it would send a run into the wrong part of the protein
while looking like it had succeeded. It was therefore never registered as a
tool, and that decision stands.

fpocket is the real answer. It is the standard alpha-sphere method
(Le Guilloux, Schmidtke & Tuffery, BMC Bioinformatics 2009, 10:168), it is
what the field actually uses, and it is a C program with no Python
dependencies.

It is better than the geometric finder and it is not a solved problem.
Measured against the deployed service, ligands stripped first, distance from
the top-ranked pocket's centre to the crystal ligand's centroid:

    PDB    ligand   top pocket   box covers       best pocket
    3PTB   BEN       12.10 A     3 of 9 atoms     #2, at 0.40 A
    1M17   AQ4        6.33 A    23 of 29 atoms    #1, at 6.33 A
    1XKK   FMM        2.42 A    40 of 40 atoms    #1, at 2.42 A

Read that carefully, because it is the useful part. **The top-ranked pocket's
box fully contained the true ligand in one case out of three.** On 3PTB the
right cavity was found essentially exactly, and ranked second: druggability
put a different site first, and a run that took pocket #1 without looking
would have docked into the wrong part of trypsin while appearing to succeed.

So the tool returns the lining residues for every pocket, and the ranked list
rather than a single answer. Checking the residues against what you expect is
not optional advice here; it is what the measurements say is required.

It is not on PyPI and not in the Debian archive, so it is built from source in
the Dockerfile as a separate stage and only the binary is copied into the
runtime image. The build tools therefore do not ship.

Degrading honestly
------------------
If the binary is absent -- a local checkout, or an image built before this
module landed -- `available()` is False and the route says so plainly rather
than falling back to the geometric finder. Quietly substituting a method that
was measured at 6 to 11 A for one that works would be the worst of both
worlds: the caller would believe they had fpocket's answer.
"""

import os
import re
import shutil
import subprocess
import tempfile

FPOCKET_BIN = os.environ.get('FPOCKET_BIN') or shutil.which('fpocket')
FPOCKET_VERSION = None
if FPOCKET_BIN:
    try:
        # fpocket has no --version; it prints usage and exits non-zero with no
        # arguments, and the banner carries the version.
        proc = subprocess.run([FPOCKET_BIN], capture_output=True, text=True,
                              timeout=20)
        blob = (proc.stdout or '') + (proc.stderr or '')
        match = re.search(r'fpocket\s*([0-9][0-9.]*)', blob, re.I)
        FPOCKET_VERSION = match.group(1) if match else 'present'
    except Exception:
        FPOCKET_VERSION = 'present'

# A run on a large complex is seconds, but a pathological input should not be
# able to hold the single gunicorn worker.
TIMEOUT = 90

# Upper bound on input size. A PDB entry is rarely over 5 MB and the API has
# no headroom for more.
MAX_PDB_BYTES = 8 * 1024 * 1024


class ToolError(Exception):
    """A problem the caller can fix, reported as 400 rather than 500."""


def available():
    """Whether pocket detection can run in this process."""
    return bool(FPOCKET_BIN)


def status():
    return {
        'available': available(),
        'version': FPOCKET_VERSION,
        'method': 'fpocket (alpha spheres)',
        'citation': ('Le Guilloux, Schmidtke & Tuffery, BMC Bioinformatics '
                     '2009, 10:168'),
        'message': (None if available() else
                    'fpocket is not installed in this image, so pocket '
                    'detection is unavailable. It is deliberately not falling '
                    'back to the geometric finder in tools_chem, which was '
                    'measured at 6 to 11 angstrom from the true site and is '
                    'not fit to place a docking box.'),
    }


def find_pockets(pdb_text, top=6, min_spheres=15):
    """Rank the candidate binding sites in a structure.

    Returns, per pocket, the centre to put a docking box on, the druggability
    score, the volume and the residues that line it.

    Reading the numbers
    -------------------
    - **Druggability score**, 0 to 1, is fpocket's own logistic model fitted to
      a training set of known druggable and non-druggable sites. Above about
      0.5 is worth docking into; below about 0.2 usually is not. It is a
      statement about the *shape and chemistry* of the cavity, not about
      whether the protein matters in disease -- the `disease-targets` tool is
      for that question.
    - **Score** is the internal ranking score. It correlates with druggability
      but is not calibrated, so it ranks and does not quantify.
    - A high-scoring pocket in a crystal structure can be a crystallisation
      artefact, a lattice contact, or the site where a cryoprotectant sat. The
      lining residues are returned so that is checkable.

    The largest pocket is not always the real one. An enzyme's active site is
    frequently second or third by volume, behind a surface groove. Where a
    structure has a bound ligand, comparing a pocket centre to that ligand is
    still the only trustworthy check, which is what the validation table in
    this module's docstring did.
    """
    if not available():
        raise ToolError(status()['message'])
    if not pdb_text or not str(pdb_text).strip():
        raise ToolError('Give me a PDB structure: paste the text, or fetch one '
                        'with the structure tools first.')
    text = str(pdb_text)
    if len(text.encode('utf-8', 'ignore')) > MAX_PDB_BYTES:
        raise ToolError('That structure is larger than %d MB, which this '
                        'service will not load.' % (MAX_PDB_BYTES // 1024 // 1024))
    if 'ATOM' not in text and 'HETATM' not in text:
        raise ToolError('That does not look like a PDB file: it has no ATOM or '
                        'HETATM records.')

    top = max(1, min(int(top or 6), 20))

    # fpocket writes its output beside the input file, so the input is copied
    # into a scratch directory that is removed afterwards.
    with tempfile.TemporaryDirectory(prefix='fpocket-') as work:
        pdb_path = os.path.join(work, 'input.pdb')
        with open(pdb_path, 'w', encoding='utf-8') as fh:
            fh.write(text)
        try:
            proc = subprocess.run([FPOCKET_BIN, '-f', pdb_path],
                                  capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise ToolError('fpocket did not finish within %d seconds on this '
                            'structure.' % TIMEOUT) from exc
        except Exception as exc:
            raise ToolError('fpocket could not be run: %s' % exc) from exc

        out_dir = os.path.join(work, 'input_out')
        info_path = os.path.join(out_dir, 'input_info.txt')
        if not os.path.isfile(info_path):
            detail = (proc.stderr or proc.stdout or '').strip()[:300]
            raise ToolError('fpocket produced no output for this structure.%s'
                            % (' It said: %s' % detail if detail else ''))

        pockets = _parse_info(open(info_path, encoding='utf-8',
                                   errors='replace').read())
        # Residue lining comes from the per-pocket PDB files, which fpocket
        # writes only for the pockets it kept.
        for pocket in pockets:
            atoms_path = os.path.join(out_dir, 'pockets',
                                      'pocket%d_atm.pdb' % pocket['rank'])
            if os.path.isfile(atoms_path):
                body = open(atoms_path, encoding='utf-8', errors='replace').read()
                pocket.update(_centre_and_residues(body))

    kept = [p for p in pockets if (p.get('alpha_spheres') or 0) >= min_spheres]
    # fpocket's own ordering is by its internal score; druggability is the
    # number a chemist acts on, so the list is re-sorted by it and the original
    # rank is preserved so the two can be compared.
    kept.sort(key=lambda p: -(p.get('druggability') or 0))

    return {
        'pockets': kept[:top],
        'found': len(kept),
        'reported': min(len(kept), top),
        'filtered_out': len(pockets) - len(kept),
        'min_alpha_spheres': min_spheres,
        'method': 'fpocket %s (alpha spheres)' % (FPOCKET_VERSION or ''),
        'citation': ('Le Guilloux, Schmidtke & Tuffery, BMC Bioinformatics '
                     '2009, 10:168'),
        'sorted_by': 'druggability score, descending',
        'basis': ('Druggability is fpocket\'s logistic model over cavity shape '
                  'and chemistry, not a statement about the target\'s relevance '
                  'to disease. Measured on three structures with the ligand '
                  'stripped (3PTB, 1M17, 1XKK), the top-ranked pocket\'s box '
                  'fully contained the real ligand in one case of three: on '
                  '3PTB the correct cavity was found to within 0.4 angstrom '
                  'but ranked second. Check the lining residues against what '
                  'you expect before trusting the first row, and consider the '
                  'top few rather than the top one.'),
    }


def _parse_info(text):
    """Parse fpocket's `_info.txt` into one dict per pocket.

    The format is a `Pocket N :` header followed by `key : value` lines. It is
    whitespace-formatted rather than tabular, so the keys are matched loosely
    on their distinctive words rather than on exact strings, which have
    changed between fpocket releases.
    """
    pockets = []
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        head = re.match(r'^Pocket\s+(\d+)\s*:', line, re.I)
        if head:
            current = {'rank': int(head.group(1))}
            pockets.append(current)
            continue
        if current is None or ':' not in line:
            continue
        key, _, value = line.partition(':')
        key = key.strip().lower()
        try:
            number = float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
        # Matched against the exact field names fpocket writes, checked
        # against the reference output in its own test suite. Loose `in`
        # matching was wrong twice over: "Volume score" also contains
        # "volume", so it overwrote the real "Volume" with a 3.9 where the
        # true figure was 1455.5; and "Apolar alpha sphere proportion"
        # contains "polar", so polar and apolar collided and the apolar
        # figure was never recorded at all.
        field = key.rstrip(' \t')
        if field == 'druggability score':
            current['druggability'] = round(number, 3)
        elif field == 'score':
            current['score'] = round(number, 3)
        elif field == 'volume':
            current['volume_a3'] = round(number, 1)
        elif field == 'volume score':
            current['volume_score'] = round(number, 3)
        elif field == 'number of alpha spheres':
            current['alpha_spheres'] = int(number)
        elif field == 'mean alpha sphere radius':
            current['mean_sphere_radius'] = round(number, 2)
        elif field == 'apolar alpha sphere proportion':
            current['apolar_sphere_fraction'] = round(number, 3)
        elif field == 'proportion of polar atoms':
            current['polar_atom_fraction'] = round(number, 3)
        elif field == 'hydrophobicity score':
            current['hydrophobicity_score'] = round(number, 2)
        elif field == 'polarity score':
            current['polarity_score'] = round(number, 2)
        elif field == 'charge score':
            current['charge_score'] = round(number, 2)
        elif field == 'total sasa':
            current['sasa_a2'] = round(number, 1)
        elif field == 'flexibility':
            current['flexibility'] = round(number, 3)
    return pockets


def _centre_and_residues(pdb_body):
    """The centroid of a pocket's atoms, and the residues lining it.

    The centroid is what a docking box is centred on, so it is computed from
    the pocket's own atom records rather than from anything fpocket reports,
    which keeps it in the same frame as the input coordinates.
    """
    xs, ys, zs = [], [], []
    residues = []
    seen = set()
    for line in pdb_body.splitlines():
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        try:
            xs.append(float(line[30:38]))
            ys.append(float(line[38:46]))
            zs.append(float(line[46:54]))
        except ValueError:
            continue
        name = line[17:20].strip()
        chain = line[21:22].strip()
        number = line[22:26].strip()
        key = (chain, number)
        if key not in seen and name:
            seen.add(key)
            residues.append({'residue': name, 'chain': chain or None,
                             'number': _int_or_none(number)})
    if not xs:
        return {}
    return {
        'center': {'x': round(sum(xs) / len(xs), 2),
                   'y': round(sum(ys) / len(ys), 2),
                   'z': round(sum(zs) / len(zs), 2)},
        # A cube that covers the pocket with a little margin, which is what the
        # docking box wants. Clamped to a sane floor so a tiny pocket does not
        # produce a box too small to dock into.
        'suggested_box': {
            'size_x': max(round(max(xs) - min(xs) + 8, 1), 16.0),
            'size_y': max(round(max(ys) - min(ys) + 8, 1), 16.0),
            'size_z': max(round(max(zs) - min(zs) + 8, 1), 16.0),
        },
        'lining_residues': residues[:40],
        'residue_count': len(residues),
        'atom_count': len(xs),
    }


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
