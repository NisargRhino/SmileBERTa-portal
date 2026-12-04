# SmileBERTa

Open computational drug-discovery tools, running in the browser. Nine tools
across machine learning, physics-based docking and interactive 3D chemistry,
plus a research agent that drives them from plain language.

**Live:** https://smileberta-web.onrender.com

```
Pharmacophore Predictor · Drug Classification · Fragment Linking · Molecule Builder
Docking · Structure Studio · ADMET Profiler · Model Hub · Fragment Prediction
```

---

## The pharmacophore models

The newest and most substantial part of this repository. Two models, both
published under MIT, both served by the site.

| | |
| --- | --- |
| **Forward** | A molecule in; for every heavy atom, which of 12 protein interactions it makes |
| **Reverse** | A binding pocket in; a ranking over 453 BRICS fragments, with no ligand and no pose |

- 🤗 [`NisargRhino/pharmacophore-geometric`](https://huggingface.co/NisargRhino/pharmacophore-geometric)
- 🤗 [`NisargRhino/pharmacophore-pocket2fragments`](https://huggingface.co/NisargRhino/pharmacophore-pocket2fragments)

**Labels are measurements, not predictions.** Every label is read off a solved
crystal structure — a salt bridge is a charged ligand atom within 5.0 Å of an
oppositely charged protein atom — rather than taken from a docking score. The
corpus is 48,150 protein–ligand complexes from the PDB (X-ray, ≤ 2.5 Å),
covering 8,121 proteins and 25,042 ligands, with 1,195,427 labelled heavy
atoms.

**Held-out results**, with ligands grouped by Bemis–Murcko scaffold and
proteins by UniProt accession:

| Regime | Macro AUC | Pocket gain | Rule baseline |
| --- | --- | --- | --- |
| Unseen protein | 0.9912 | +0.0264 | 0.7615 |
| Unseen ligand | 0.9887 | +0.0363 | 0.7722 |
| Both unseen | 0.9815 | +0.0470 | 0.8155 |

Per molecule on unseen proteins: **82.3%** of truly interacting atoms
recovered, at least half found for **95%** of ligands.

**Read the rule baseline column before the first one.** Interactions here are
*defined* geometrically, and the model is given per-atom distances, so it has
much of what that definition consumes. Hand-coded rules reproducing the
definitions, with no parameters fitted, already reach 0.7615. Judge the model
against that, not against chance. Separately, roughly 30% of ligand atoms make
a contact, so predicting "nothing" everywhere scores 68% per-atom accuracy
while finding nothing at all.

Full numbers, including the regimes where these models fail, are in
[`PAPER.md`](PAPER.md) and `corpus/v1/results/`.

---

## Running it locally

```bash
# Backend, port 5001
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-render.txt
python app.py                 # docking needs a `vina` binary on PATH (or VINA_BIN)

# Frontend, no build step
python3 serve_frontend.py     # http://localhost:8080
```

`frontend/assets/js/core.js` points at `localhost:5001` when served from
localhost and at the deployed API otherwise. Override with
`localStorage.sb_api`.

To serve the pharmacophore models without a local corpus, set:

```bash
export SB_PHARMACOPHORE_HF=NisargRhino/pharmacophore-geometric
export SB_REVERSE_HF=NisargRhino/pharmacophore-pocket2fragments
```

### Tests

```bash
python3 tests/test_pharmacophore.py      # 40 tests, no network
python3 tests/test_redock.py             # 37 tests, no network, no Vina
python3 tests/test_evaluation.py         # 29 tests

REDOCK_INTEGRATION=1 python3 tests/test_redock.py   # + real PDB fetches and docking
```

---

## Layout

| Path | What it is |
| --- | --- |
| `app.py` | All API routes: auth, workspace, ML, docking, ADMET, pharmacophore, agent |
| `bert.py` | The research agent and its eight tools |
| `pharmacophore/` | Corpus build, models, evaluation, figures, paper generation |
| `frontend/` | Vanilla HTML/JS, no build step; one script per page |
| `evaluation/` | Scaffold-split benchmark for the two RoBERTa models |
| `corpus/v1/splits`, `corpus/v1/results` | Released splits and every committed result |
| `tests/` | Unit tests |
| `docking.py`, `redock.py`, `dock_service.py` | Vina docking and redocking validation |
| `paper-latex/` | Journal submission package, generated from the results files |

### Rebuilding the pharmacophore corpus

```bash
python3 -m pharmacophore.build        # fetches from the PDB; long-running
python3 -m pharmacophore.splits       # scaffold and protein grouped splits
python3 -m pharmacophore.train_geometric
python3 -m pharmacophore.figures --paper
```

`corpus/v1/records/` is gitignored — 191 MB — so the corpus is reproducible
from this pipeline rather than distributed. The splits, the results and the
exact values behind every figure are committed.

---

## Architecture

Three deployed services:

- **`smileberta-api`** — Flask + PyTorch, Docker, Render free tier (512 MB)
- **`smileberta-web`** — the static site
- **A separate VPS for docking** — Vina is CPU-bound and pushed the API past
  its memory limit. It does **not** auto-deploy; see `deploy/README.md`.

The API runs close to its memory ceiling. torch and transformers are imported
lazily, model weights are fetched from Hugging Face rather than baked into the
image, and the transformer cache is released before memory-heavy requests.
Being on a free tier, the API sleeps when idle, so the first request after a
quiet period can take up to a minute.

---

## Honest status

Things this repository does not claim:

- **The fragment prediction model is weak and still live.** Its own
  scaffold-split benchmark ([`BENCHMARK.md`](BENCHMARK.md)) shows 0.045 of its
  outputs are genuine substructures of the input molecule, and a constant
  baseline answering "benzene" beats it. It remains on the site, unretrained.
  The pharmacophore work is the response to that finding.
- **Reverse retrieval does not generalise to novel targets.** Where the protein
  *and* the chemistry are both unseen, it beats a frequency prior by 0.0008 —
  indistinguishable from it.
- **Nothing has been prospectively validated.** All results are retrospective
  on held-out crystal structures.
- **ADMET endpoints that need a trained model** (CYP, hERG, Ames, LD50) are
  reported as unavailable rather than estimated.
- The accompanying paper is written but **not submitted**.

---

## Licence

The trained model weights are released under the **MIT licence** on Hugging
Face. A licence for this repository has not yet been added; until one is, the
code here carries no grant of rights. If you want to use it, open an issue.

## Citation

A manuscript describing the pharmacophore models is in [`PAPER.md`](PAPER.md).
Citation details will be added on publication.
