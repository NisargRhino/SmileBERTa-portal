# Changes since 21 November 2026

Covers commits from 21 Nov 2026 to 3 Dec 2026 (96 commits). Every number here
is read from a committed results file, a published model card, or a live
endpoint, and the source is named. Where something is unmeasured or unfinished
it says so.

---

## 1. The pharmacophore prediction model

This is the main new thing. It is two separate models solving two directions of
one problem. Both are live on the site and published publicly.

### What it predicts

**Forward direction — drug in, binding atoms out.** Given a molecule, it
returns for each heavy atom a probability for each of 12 interaction types:
Hydrophobic, HBDonor, HBAcceptor, Cationic, Anionic, PiStacking, PiCation,
CationPi, XBDonor, XBAcceptor, MetalDonor, MetalAcceptor.

Because the task is to label the atoms of the molecule supplied, a predicted
pharmacophore is a substructure of the input by construction. The model cannot
return atoms that were not given to it.

Two modes, and the difference is material:

- **With a pose** (a PDB entry in which that molecule is bound): the answer is
  specific to that binding site.
- **Without a pose**: the answer is "which atoms of this molecule tend to
  interact", not "which atoms bind this protein". A weaker and different claim.
  The API response states which one it returned.

**Reverse direction — protein pocket in, ranked fragments out.** Given a
binding site, it ranks a fixed vocabulary of BRICS fragments by how likely they
are to be found bound there. It uses residue composition and size only — no
ligand and no pose — so it is usable before a candidate molecule exists. It
retrieves from a fixed vocabulary; it does not generate new molecules, and
fragments outside the vocabulary can never be returned.

### Architecture and size

**Not a fine-tune of anything.** Trained from scratch; there is no pretrained
base model.

Forward model (`GeometricPocketAtomModel`):
- 4-layer transformer encoder, hidden 192, 6 heads, feed-forward 768
- Per-atom cross-attention over the 16 nearest pocket atoms, distances
  expanded on a radial basis
- Atom feature dimension 26, neighbour feature dimension 19, 12 outputs
- **1,977,612 parameters**, 7.9 MB checkpoint

Rotation and translation invariance comes from using distances only, never raw
coordinates.

Reverse model: a 2-layer MLP (hidden 256) from a 21-dimensional pocket
descriptor to a 453-fragment vocabulary. 770 KB checkpoint.

### Training data

- **Source:** Protein Data Bank, X-ray structures at 2.5 Å or better
- **Size:** 48,150 protein–ligand complexes, 8,121 distinct proteins, 25,042
  distinct ligands, **1,195,427 labelled ligand heavy atoms**
- **Production checkpoint fitted on 33,144 complexes** (train + validation of
  the unseen-protein split)

**How the labels were generated — this is the central design choice.** Labels
are *measured from crystal geometry*, not predicted. Detection is ProLIF's
SMARTS patterns and geometric cutoffs, plus geometric detectors for salt
bridges and π-stacking. A salt bridge is a charged ligand atom within 5.0 Å of
an oppositely charged protein atom; these are observations of a solved complex,
not scores from a model.

This replaces the previous approach of training on docking scores. At fragment
scale a docking score is dominated by heavy-atom count and its error is wider
than the range being ranked.

### Train/test split — **scaffold and protein grouped, not random**

Three held-out regimes, seed 20261126, 80/10/10:

| Regime | Grouping |
|---|---|
| `unseen_ligand` | Bemis–Murcko scaffold (13,321 scaffold groups) |
| `unseen_protein` | UniProt accession (8,121 protein groups) |
| `both_unseen` | both |

Leakage was verified rather than assumed. 36,827 ligand-site groups across the
three regimes.

### Measured results on held-out data

**Forward model, macro AUC** (`corpus/v1/results/model_geometric.json`):

| Regime | With pocket | Without pocket | Pocket gain | Test complexes |
|---|---|---|---|---|
| `unseen_protein` | 0.9912 | 0.9648 | **+0.0264** | 3,683 |
| `unseen_ligand` | 0.9887 | 0.9524 | +0.0363 | 3,683 |
| `both_unseen` | 0.9815 | 0.9345 | +0.0470 | 170 |

The "without pocket" column is the same architecture with the pocket masked —
identical parameter count, depth and schedule — so the difference is the
conditioning, not capacity.

**Per-molecule accuracy on unseen proteins**, scored one held-out ligand at a
time over 3,683 ligands (`corpus/v1/results/pharmacophore_accuracy.json`):

| Metric | Value |
|---|---|
| Truly interacting atoms recovered (top-k) | **82.31%** |
| Ligands with at least half the atoms found | **95.0%** |
| Mean Jaccard overlap of predicted vs true atom set | 0.6245 |
| Exact set match, atom for atom | **8.77%** |
| Mean per-atom accuracy | 82.01% |
| **Per-atom accuracy for predicting "nothing" everywhere** | **68.05%** |

That last row matters. About 30% of ligand atoms make a contact, so a model
that predicts no interaction anywhere scores 68% per-atom accuracy while
finding nothing. Top-k also floors at the base rate (~0.3), not at zero.

**Reverse model, recall@10** (`corpus/v1/results/reverse.json`):

| Regime | Frequency prior | Learned | Margin earned | Vocabulary |
|---|---|---|---|---|
| `unseen_ligand` | 0.3518 | 0.4710 | +0.1769 | 403 |
| `unseen_protein` | 0.3842 | 0.4284 | **+0.0442** | 410 |
| `both_unseen` | 0.3901 | 0.3909 | **+0.0008** | 333 |

### Baselines tested

**Zero-parameter rule baseline.** Hand-coded rules reproducing the label
definitions, with nothing fitted: **0.7615** macro AUC on held-out proteins
(0.7722 / 0.8155 on the other regimes). The model's 0.9912 should be read
against 0.7615, not against 0.5. Given a pose, this task is largely determined
by geometry.

**Frequency prior** (predicts each interaction type at its corpus rate,
ignoring the molecule entirely): 0.9048 on held-out proteins.

**Random forest on per-atom descriptors**: ligand-only 0.9483, with pocket
composition 0.9490 — a gain of **+0.0007**, which the pipeline itself labels
`ignores_the_pocket`. Pocket composition delivered as a pooled descriptor is
close to inert; the same information delivered per atom is not. That contrast
is the main scientific finding.

**Shuffled-pocket control**: giving the model another complex's pocket collapses
performance by 0.095–0.173, confirming it is reading the pocket it was given.

### Known failure modes and limitations

- **A pose is required for a site-specific answer.** Without one the model falls
  back to a ligand-only claim.
- **Reverse retrieval fails on genuinely novel targets.** On `both_unseen` it
  beats the frequency prior by 0.0008 — indistinguishable. It transfers to new
  members of represented protein families, not to novel ones.
- **The pocket gain is modest.** +0.0264 on held-out proteins. It clears the
  0.02 margin and the shuffled control behaves correctly, but it is a quarter
  of what an earlier buggy run reported (see §7).
- **Pockets are defined by a bound ligand** (residues within 6.5 Å), so apo
  structures need a pocket finder first and that distribution shift is
  untested.
- **Proteins grouped by UniProt accession, not sequence identity.** The
  held-out-protein split is easier than clustering at 30% identity would be.
  This is stated in the paper's limitations and is the most likely reviewer
  objection.
- **No prospective validation.** Every number is retrospective on held-out
  crystal structures. Nothing has been synthesised or assayed.
- **`both_unseen` has only 170 test complexes.** Treat it as indicative.
- Acyclic ligands and cofactors are excluded from training.
- **No comparison against published methods with numbers.** No competing method
  was re-run on this split. The paper argues why a numeric cross-paper
  comparison would be misleading rather than presenting one.

---

## 2. What happened to the fragment prediction model

**Still in the product, unchanged, not retrained, not deprecated.** It is the
`/fragmentation` tool and still runs the original RoBERTa model.

What changed is that it now has an honest benchmark (`BENCHMARK.md`, committed
26 Nov), and the numbers are bad:

- **0.045** of predicted fragments are genuine substructures of the molecule
  they came from
- **0.409** of raw outputs parse as valid SMILES at all; the repair path fires
  on the rest and returns a fragment of a different molecule
- **A constant baseline that always answers "benzene" beats it** — 0.500 exact
  match and 0.955 substructure rate
- Sixteen times more training data (20,000 pairs vs 1,223) changed nothing:
  validity, exact match and substructure rate all stayed at 0.000

The diagnosis was that the labels, not the architecture, were the problem — a
fragment chosen by docking score is not a measurement. The pharmacophore model
is the response to that finding.

**Status to be honest about in a pitch:** the fragment prediction tool is still
on the site and still returns results that the project's own benchmark shows
are worse than a trivial baseline. It was moved to last position in the tool
list on 28 Nov. It has not been removed or labelled as deprecated in the UI.

---

## 3. The AI agent (Bert)

Shipped 21 Nov, the start of this window.

**What it does end to end:** takes a plain-language request, plans multi-step
work, calls the platform's own Python functions in order, and reports back.
Tool calls stream to the browser live with arguments and results.

**Tools it can call — 8:**

| Tool | What it does |
|---|---|
| `analyze_molecule` | RDKit properties from a SMILES string |
| `predict_fragment` | The fragment model (see §2 for its accuracy) |
| `classify_drug` | Therapeutic class prediction |
| `link_fragments` | Amine/ester bridge linking with Lipinski and QED filters |
| `admet_profile` | RDKit-derived ADMET |
| `dock` | AutoDock Vina docking |
| `inspect_structure` | Reads a PDB entry |
| `search_papers` | Europe PMC literature search |

**Configuration:** `claude-opus-5-5` by default, max 24 tool calls per turn,
max 4 docking jobs per turn, **5 free turns per user per day** (reduced from 20
on 3 Dec). Users may supply their own API key.

**What it cannot do:**
- **It cannot call the pharmacophore model.** The two new models are not wired
  into the agent. This is the most obvious gap.
- No memory across sessions beyond the browser's sessionStorage.
- No prompt caching, so the ~2,100-token fixed prefix is resent on every call
  in the loop. A two-tool turn costs roughly 6¢.
- It is not in the tool list on the site by design — it is the way to drive the
  other tools, not a tenth tool.

---

## 4. Tools currently live

Nine, in the order they appear on the site:

1. **Pharmacophore Predictor** — per-atom protein interactions for a molecule, and pocket-to-fragment retrieval. New in this window.
2. **Drug Classification** — therapeutic class from structure, RoBERTa model.
3. **Fragment Linking** — joins two fragments through amine or ester bridges, filtered by Lipinski and QED.
4. **Molecule Builder** — 3D builder with MMFF94/UFF optimisation and ETKDG conformer search.
5. **Docking** — AutoDock Vina against any PDB target, with redocking validation.
6. **Structure Studio** — chain isolation, surfaces, secondary-structure colouring, measurement.
7. **ADMET Profiler** — absorption, ESOL solubility, BOILED-Egg, seven drug-likeness filters, PAINS/Brenk alerts. Endpoints needing a trained model (CYP, hERG, Ames, LD50) are reported as unavailable rather than estimated.
8. **Model Hub** — browse Hugging Face models, generate a Colab notebook wired to your CSV.
9. **Fragment Prediction** — the original model; see §2.

Plus **Bert** (the agent), the **Learn** section (6 guides, one new), a
**Benchmark** page, and **Workspace** with accounts.

---

## 5. Infrastructure

**Hosting:** three services.
- `smileberta-api` — Docker, Flask, on Render's **free tier (512 MB)**
- `smileberta-web` — static site on Render
- A separate VPS for docking (Vina is CPU-bound and pushed the API past its
  memory limit). **It does not auto-deploy**; pushing to GitHub ships the API
  and site only.

**Cold start — unresolved.** The free tier sleeps after inactivity. First
request can take ~15–50 seconds. Measured warm response times on 3 Dec:

| Endpoint | Warm |
|---|---|
| `/health` | 0.23s |
| `/pharmacophore/status` | 0.41s |
| `/pharmacophore/accuracy` | 0.13s |
| Pose prediction, cached entry | **0.86s** |
| Pose prediction, uncached entry | 1.57s |

A pocket cache added 3 Dec cut repeat requests by ~44%. **The cold start is not
fixed and cannot be fixed from inside the container** — it needs an external
uptime pinger or a paid tier. A loading spinner was added so users are told
what is happening, which is mitigation, not a fix.

**Memory:** the API idles near 400 MB of 512. Three separate out-of-memory
kills happened during this window (see §7). Mitigations: torch and transformers
imports deferred (~129 MB), `SKIP_MODEL_WARMUP=1` so the classifier is not
resident at boot, models fetched from Hugging Face rather than baked into the
image, and the UniProt mapping table (394 MB) no longer loaded when serving.

**Accounts and database:** Postgres (Neon) in production, accounts with
registration/login, workspace items, a fragment library. Docking is rate-limited
to 2 concurrent jobs and 40 per hour.

**Analytics:** none that I can see. There is no analytics integration in the
codebase.

**Usage numbers: I cannot report any.** The admin statistics route requires
authentication I do not have, and I did not query the production database. The
only public figures available are Hugging Face download counts: **23** for the
forward model and **18** for the reverse model as of 3 Dec — these include my
own verification downloads and are not user demand.

---

## 6. Open source vs closed

**Public:**
- **GitHub repo** `NisargRhino/SmileBERTa-portal` — public. Contains all
  training code, evaluation code, figure generation, the paper generator, and
  the web application.
- **Model weights**, both under MIT:
  - `huggingface.co/NisargRhino/pharmacophore-geometric`
  - `huggingface.co/NisargRhino/pharmacophore-pocket2fragments`
- **Data splits and results** — committed (`corpus/v1/splits/`,
  `corpus/v1/results/`), including the SHA-256 digests and the exact values
  behind every figure.

**Not published:**
- **The corpus itself.** 191 MB of records, 70 MB of geometry sidecar and the
  atom-order mapping are gitignored. Only the splits and results are in the
  repo. The corpus is reproducible from the committed pipeline against the PDB,
  but it is not distributed. **The paper's data-availability section currently
  points at the repository and carries a placeholder for an archived DOI that
  has not been minted.**
- **The two RoBERTa models** (fragment prediction, drug classification) are on
  Hugging Face and baked into the API image, but are not covered by anything in
  this window.

**Licence gap — needs fixing.** The repository is public but has **no LICENSE
file**. The paper's Code Availability section states MIT, and Journal of
Cheminformatics requires an OSI-approved licence for the code. The model cards
say MIT. The repository itself currently says nothing, so legally it is "all
rights reserved". This is a one-file fix and should be done before anyone is
pointed at the repo.

**Commercial note:** the paper declares that the authors operate SmileBERTa as
a web platform, and leaves the specifics of any financial interest as a
placeholder for the authors to complete. Everything needed to reproduce the
paper works without an account.

---

## 7. Other material changes

**A data bug invalidated an earlier set of results, and the corrected numbers
are substantially smaller.** Atom descriptors were being paired with the wrong
atoms' labels for 99% of complexes (47,665 of 48,150): the corpus indexed
labels in PDB chemical-component order while features were built in canonical
SMILES order, and the guard compared array lengths, which match either way.
This handicapped the ligand-only controls and inflated every reported pocket
gain. After re-deriving the mapping and retraining:

| | Reported before | Corrected |
|---|---|---|
| Geometric model, unseen_protein | +0.1105 | **+0.0264** |
| Random forest, unseen_protein | +0.0262 | **+0.0007** |

Anyone quoting figures from before 28 Nov is quoting invalidated numbers.

**Three production outages**, all caused during this window and all resolved:
two out-of-memory kills of the API (one from loading a 394 MB UniProt mapping
table inside a web request) and a period where the pharmacophore page was
broken because the front-end called the API helper with the wrong signature.
The API was down for roughly a minute on each occasion.

**A paper was written.** A Journal of Cheminformatics submission covering both
directions: manuscript generated from the committed results files so the text
cannot drift from the numbers, 9 figures, 16 references all verified against
Crossref and arXiv, conformed to the journal's published requirements (350-word
abstract, required Declarations order, Scientific Contribution statement, line
numbering, Basic Springer reference style). **Not submitted.** Still needs
author names, affiliations, funding statement, competing-interests specifics,
author contributions, and an archived DOI.

**Redocking validation** was added to the docking tool (26 Nov): it redocks a
structure's own co-crystallised ligand and reports symmetry-corrected RMSD
against the crystal pose, with verdict bands at 2 Å and 3 Å.

**An honest benchmark page** (`/benchmark`) now publishes scaffold-split numbers
for both original models, including the result that the fragment model loses to
a constant baseline.

**Site changes on 3 Dec:** the Learn page was rendering zero guides because of a
missing key — fixed, and a pharmacophore guide added. The pricing page said
"All eight tools" when there are nine; both the count and the list are now
derived from the tool registry. Bert's free turns cut from 20 to 5.

---

## Summary for a pitch deck

The defensible claims:

- A **48,150-complex corpus** of per-atom protein–ligand interaction labels
  read from crystal geometry, with 1,195,427 labelled atoms, released with
  grouped splits and verified leakage.
- A model that recovers **82.3% of truly interacting atoms** on proteins it has
  never seen, with **95%** of molecules at least half right.
- Both models **public under MIT**, live on the site, reproducible.
- An evaluation protocol where **ablations are build gates** — the pipeline
  refuses to ship a checkpoint whose own measurements contradict its claim.

What should not be claimed:

- Not that pocket conditioning gives a large gain. It is +0.0264.
- Not that the reverse model generalises to novel targets. It does not.
- Not that anything has been prospectively validated. Nothing has.
- Not that the paper is published or submitted.
- Not that there is measurable user traction. There is no analytics and no
  usage data available.
