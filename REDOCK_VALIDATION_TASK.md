# Task: Redocking Validation ("Validate this setup")

## Context

Repo: `SmileBERTa-portal`. Stack: Flask + Python 3.11 API (`smileberta-api`), static
vanilla JS frontend (`smileberta-web`), dedicated docking host running AutoDock Vina
1.2.7 with Open Babel, RDKit server-side and RDKit.js + 3Dmol.js in the browser.
Existing docking flow: `POST /dock` queues a job, `GET /dock/<id>` polls status, results
render as a pose table with kcal/mol and RMSD lower/upper bounds.

## What we are building and why

Every docking tool asks the user to trust its output. None of them tell the user how much
to trust it for the specific target in front of them.

Redocking is the standard way to answer that: take a protein structure that was solved
with a ligand bound, remove the ligand, dock it back, and measure how close the predicted
pose is to the experimentally observed one. If the pipeline cannot reproduce a pose we
already know the answer to, nothing else it says about that pocket is trustworthy.

This ships as a one-click button on `/docking`: **Validate this setup**.

This is a trust feature, not a scoring feature. Every design decision below should favour
being honest over looking good.

## User-facing behaviour

1. User fetches a receptor by PDB ID on `/docking`.
2. If the structure contains a suitable co-crystallised ligand, a **Validate this setup**
   button appears near the search-box controls, with one line of explanation:
   "Dock the ligand that came with this structure back into its own pocket and measure how
   close we get to the experimental pose."
3. Clicking it runs a redocking job and shows a result card:
   - the RMSD of the top-scored pose against the crystal pose, in Å, to one decimal
   - a verdict band (below)
   - the best RMSD across all returned poses, labelled clearly as "best of N", not as the
     headline number
   - the Vina score of the top pose
   - the ligand's PDB chemical component ID and name
   - a 3D overlay: crystal pose and docked pose in the same viewer, different colours,
     with a toggle
4. The result is cached, so a second user validating the same PDB ID with the same
   settings gets an instant answer.

### Verdict bands

| Top-pose RMSD | Verdict | Copy |
| --- | --- | --- |
| ≤ 2.0 Å | Reliable | "The pipeline reproduced the known binding pose. Results for this pocket are worth taking seriously." |
| 2.0–3.0 Å | Marginal | "The pipeline got the right region but not the right pose. Treat scores here as rough ranking only." |
| > 3.0 Å | Unreliable | "The pipeline did not reproduce the known pose. Do not trust docking results for this pocket without changing the setup." |

2.0 Å is the conventional success threshold in the redocking literature. Do not soften
these thresholds or the copy. A tool that says "unreliable" when it is unreliable is the
entire point of the feature.

## Algorithm

### 1. Find the co-crystallised ligand

Parse HETATM records from the fetched PDB.

Exclude, by residue name, at minimum:
`HOH, DOD, SO4, PO4, GOL, EDO, PEG, PG4, MES, TRS, ACT, ACY, DMS, IMD, FMT, CIT, TLA,
MPD, BME, NAG, MAN, BMA, FUC, GAL, CL, BR, IOD, NA, K, MG, CA, ZN, MN, FE, CU, NI, CD, HG`

Then keep candidates with **≥ 8 heavy atoms**. If several remain, pick the one with the
most heavy atoms. If none remain, hide the button and show: "This structure has no
co-crystallised ligand, so the setup cannot be validated automatically."

Record the chosen ligand's residue name, chain and residue number. If the same chemical
component appears in several chains, use the first and note it.

### 2. Build the box from the crystal ligand

Centre = centroid of the ligand's heavy atoms. Size = the ligand's bounding box plus 8 Å
padding on each axis, clamped to a minimum of 18 Å and a maximum of 26 Å per side, which
matches the guidance already on the page.

Do not reuse whatever box the user had drawn. Validation must test the pipeline, not the
user's box, and it must be reproducible across users.

### 3. Prepare receptor and ligand

Receptor: strip the chosen ligand, strip waters, then run the existing receptor
preparation path (Open Babel, polar hydrogens at pH 7.4, AutoDock atom types). Keep
metals and cofactors that are not the chosen ligand.

Ligand: **regenerate the 3D conformer rather than docking the crystal coordinates.**
Take the ligand's connectivity, get a SMILES, then build a fresh conformer with ETKDG and
minimise with MMFF94, exactly as the normal docking path does.

This step is the one most likely to be gotten wrong, and getting it wrong invalidates the
whole feature. If you hand Vina the crystal coordinates as the starting point, the search
often barely moves and you get an impressively low RMSD that means nothing. Starting from
an independently generated conformer is what makes this a real test.

If a SMILES cannot be derived from the ligand's connectivity, fail honestly: "Could not
rebuild this ligand from the structure, so validation is not available here."

### 4. Dock

Use the user's current exhaustiveness and pose count so the validation describes the
settings they are actually using. Record both in the result and show them on the card.

### 5. Score it

Compute **symmetry-corrected, heavy-atom-only RMSD, without superposition**, between each
returned pose and the original crystal coordinates.

In RDKit use `rdMolAlign.CalcRMS(probe, ref)`, **not** `GetBestRMS`. `GetBestRMS` aligns
the two molecules before measuring, which is correct for comparing shapes and wrong here:
we want to know whether the pose landed in the right place in the pocket, so the
coordinate frames must stay fixed.

Symmetry correction matters — a flipped phenyl ring is chemically identical and should not
be counted as error. `CalcRMS` handles substructure symmetry automatically.

Strip hydrogens from both before measuring.

## API

```
POST /dock/validate
  { "pdb_id": "3PTB", "exhaustiveness": 4, "num_poses": 9 }
  -> { "job_id": "..." }   (reuses the existing docking queue)

GET /dock/validate/<job_id>
  -> {
       "status": "queued" | "running" | "done" | "error",
       "ligand": { "comp_id": "BEN", "name": "benzamidine", "chain": "A", "heavy_atoms": 9 },
       "box": { "center": [x,y,z], "size": [sx,sy,sz] },
       "settings": { "exhaustiveness": 4, "num_poses": 9 },
       "top_pose": { "rmsd": 0.8, "score": -6.1 },
       "best_pose": { "rmsd": 0.6, "score": -6.0, "rank": 3 },
       "verdict": "reliable" | "marginal" | "unreliable",
       "crystal_sdf": "...",
       "docked_sdf": "...",
       "cached": false
     }
```

Cache key: `pdb_id + comp_id + exhaustiveness + num_poses + vina_version`. Store in
Postgres. Cached results return immediately with `"cached": true` and the date computed.

Validation jobs go in the same queue as user docking jobs but at lower priority, so a
validation run never delays someone's real work. They count against rate limits at half
weight, since they are short and we want people running them.

## Frontend

- Button and explanatory line as described, in the existing design system. No new CSS
  framework, no build step.
- Result card below the search-box panel. Verdict band uses the existing semantic colours
  (the green/amber/red already used for Lipinski pass/fail).
- 3D overlay in the existing 3Dmol.js viewer: crystal pose in one colour, docked top pose
  in another, legend, and a toggle to show or hide each. Reuse the viewer instance; do not
  spawn a second one.
- A "What does this mean?" link to `/learn-docking`, anchored to the redocking section.
- Loading state reuses the existing docking progress component.

## Also do

Add a short section to `/learn-docking` explaining redocking validation: what it is, why
2 Å is the conventional threshold, what a failure tells you to change (box too large,
wrong protonation, exhaustiveness too low, or a pocket that genuinely needs flexible
receptor methods), and that passing validation does not guarantee accuracy for a
*different* ligand in the same pocket.

Precompute and cache validation for the structures already offered as examples on the
docking page (HIV-1 protease, SARS-CoV-2 Mpro, EGFR, acetylcholinesterase, trypsin), so a
first-time visitor sees a real result instantly.

## Tests

- `3PTB` (trypsin + benzamidine) should validate as reliable. This is the canonical easy
  redocking case and your own docs already cite it.
- `1HSG` (HIV-1 protease + indinavir) should validate, and is a good larger-ligand check.
- A structure whose only HETATMs are waters and ions: button must not appear.
- A structure with a covalently bound ligand: should either be excluded or clearly flagged,
  since redocking a covalent ligand with a non-covalent protocol is not meaningful.
- Unit test for the RMSD function using a known pose pair, including one symmetric
  molecule (benzene ring flip must give ~0, not a large value).
- Verify that the regenerated conformer genuinely differs from the crystal conformer before
  docking, so the test is real. Assert RMSD between the input conformer and crystal pose is
  greater than 1 Å at the start.

## Do not

- Do not add retry-until-it-passes logic, or quietly pick the box that gives the best RMSD.
  The number must mean something.
- Do not report only the best-of-N RMSD as the headline. Top-pose RMSD is the honest
  number because it is what a user would actually act on.
- Do not hide failures. An "unreliable" verdict is a successful run of this feature.
- Do not add any other tool, endpoint or page while doing this.
