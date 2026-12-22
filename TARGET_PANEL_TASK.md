# Task: Target Panel Screening — "What does my molecule hit?"

> **Run this after `REDOCK_VALIDATION_TASK.md` is merged.** This feature depends on the
> co-crystal ligand detection and box derivation built there.

## Context

Repo: `SmileBERTa-portal`. Flask + Python 3.11 API, vanilla JS frontend, dedicated 2-core
docking host with AutoDock Vina 1.2.7 and Open Babel, RDKit server-side, 3Dmol.js and
RDKit.js in the browser, Neon Postgres. A drug-sized docking run takes about 35 s.

## What we are building

Every docking tool answers: *I have a target, does this molecule bind it?*

This runs it backwards: *I have a molecule, what does it bind?*

The user pastes one compound. We dock it against a curated panel of validated human
protein targets and return a ranked list of what it may hit — off-targets, side-effect
liabilities, mechanism hypotheses, repurposing leads.

This becomes the platform's headline feature, so correctness matters more than speed.

## The thing that will break this if done naively

**Vina scores are not comparable across different proteins.** A large, hydrophobic pocket
produces better scores than a small polar one for essentially any ligand. And larger
ligands score better than smaller ones everywhere.

If you rank raw kcal/mol across the panel, the same handful of greasy targets will top the
list for every molecule submitted, and any chemist will spot it in one look.

**Every score must be normalised against a per-target background before ranking.** This is
specified in §3 and is the core of the feature, not a refinement to add later.

---

## 1. The panel

### Selection criteria

A structure qualifies for the panel only if all hold:

- X-ray, resolution ≤ 2.5 Å
- Contains a drug-like co-crystallised ligand (≥ 12 heavy atoms, non-covalent)
- Human protein, or a well-established pathogen target
- Passes redocking validation at **≤ 2.0 Å** with default settings
- The target is pharmacologically meaningful — a known drug target, a known anti-target,
  or a common off-target

### Building it

Do not hand-curate boxes. Build the panel programmatically:

1. Start from a seed list of candidate PDB IDs (below).
2. For each: fetch from RCSB, run the existing co-crystal ligand detection, derive the box,
   run redocking validation.
3. **Admit only those that validate at ≤ 2.0 Å.** Log every rejection with its reason.
4. Store the validated box, the ligand component ID, and the redock RMSD in the panel table.

Expect roughly a third of candidates to be rejected. That is the system working. Each
surviving panel entry carries its own validation number, which is displayed to users — no
other screening tool can say that about its panel.

### Seed candidates

**Verify every one of these against RCSB before use; some will be wrong or unsuitable, and
the validation step above is what catches them.** Aim for 30–50 that survive.

Kinases: EGFR, ABL, CDK2, p38 MAPK, VEGFR2, SRC, AURKA
Proteases: HIV-1 protease, thrombin, trypsin, factor Xa, SARS-CoV-2 Mpro, BACE1
GPCRs: β2-adrenergic, dopamine D2, D3, histamine H1, adenosine A2A, 5-HT2A, μ-opioid
Nuclear receptors: estrogen α, androgen, glucocorticoid, PPARγ, vitamin D
Enzymes: acetylcholinesterase, COX-1, COX-2, carbonic anhydrase II, DHFR, HMG-CoA
reductase, MAO-A, MAO-B, PDE5, neuraminidase, aromatase, xanthine oxidase
Anti-targets: hERG, CYP3A4, CYP2D6, P-glycoprotein

The anti-targets matter most for the product story, since they are exactly the endpoints
the ADMET Profiler currently returns as `unavailable`. **But they are also the hardest to
dock well.** If hERG or the CYPs fail validation, leave them out and say so rather than
lowering the threshold. A docking-based hERG prediction that has not been validated is
worse than no prediction, and shipping one would contradict everything else on the site.

### Panel table

```sql
panel_targets(
  id, pdb_id, uniprot_id, gene_symbol, protein_name, target_class,
  ligand_comp_id, box_center_xyz, box_size_xyz,
  redock_rmsd, redock_date, vina_version,
  bg_slope, bg_intercept, bg_residual_sd, bg_n_decoys, bg_date,
  tier,            -- 'free' or 'full'
  enabled, notes
)
```

---

## 2. Running a scan

```
POST /panel/scan
  { "smiles": "...", "tier": "free" | "full", "exhaustiveness": 4 }
  -> { "scan_id": "..." , "n_targets": 12 }

GET /panel/scan/<scan_id>
  -> { "status", "completed": 7, "total": 12, "results": [...] }
```

Prepare the ligand once (ETKDG + MMFF94), reuse that conformer for every target so
differences come from the protein and not from conformer luck.

Fan out one Vina job per target into the existing queue at **lower priority than
interactive docking**, so a scan never delays someone's single run. Stream partial results
as each target finishes — a progress bar that fills with real hits is the demo.

Runtime: 12 targets ≈ 7 min, 50 targets ≈ 30 min. Free tier runs the 12-target subset;
full panel is a Lab-plan feature. Signed-out users get 6 targets.

Email the user when a full scan finishes, since nobody watches a 30-minute bar.

---

## 3. Normalisation — the important part

### Building the background, once per target

For each panel target, dock a fixed set of **200 diverse drug-like decoys** (sample from
ZINC or ChEMBL; same set for every target so targets are mutually comparable).

Larger ligands score better regardless of real affinity, so do not just take a mean. Fit a
linear regression of top-pose score against heavy-atom count across the 200 decoys:

```
score ≈ bg_slope × heavy_atoms + bg_intercept
```

Store the slope, the intercept, and the standard deviation of the residuals.

This is a one-time cost of 200 × 35 s ≈ 2 hours per target, so about 3 days of background
compute for a 50-target panel. Run it overnight, in batches, and cache forever. Recompute
only if the box or the Vina version changes.

### Scoring a new molecule

```
expected  = bg_slope × heavy_atoms(L) + bg_intercept
residual  = score_L − expected
z         = residual / bg_residual_sd
percentile = Φ(z)        # lower (more negative) z = better than typical
```

**Rank the results by z, never by raw kcal/mol.**

Display: `98th percentile for this target (z = −2.1)` as the headline, with the raw score
shown underneath in smaller type for people who want it.

Flag `z ≤ −2.0` as a hit. Everything above that is shown but not called a hit.

---

## 4. Results UI

New page `/panel`, linked from the docking page and the workspace.

**Ranked table:** gene symbol, protein name, target class, percentile, z, raw score, redock
RMSD for that panel entry, and a hit badge. Sorted by z. Downloadable as CSV.

**Per-result actions:** open the pose in Structure Studio, view the interaction map, dock it
manually with custom settings, open the target's UniProt page.

**A summary line** that a non-specialist can read: *"Of 50 targets screened, 3 scored in the
top 2% — COX-1, COX-2 and carbonic anhydrase II."*

**Examples that run instantly,** precomputed and cached: aspirin, imatinib, caffeine,
ibuprofen, donepezil. A first-time visitor should see a real, correct result before doing
any work. These are also the demo.

### Required caveat, shown above the results, not hidden in a tooltip

> Docking scores are not binding affinities. This screen is a hypothesis generator: it
> suggests which proteins are worth testing, and it cannot tell you what your compound
> actually binds in a cell. Targets absent from the panel cannot be ruled out. Each panel
> entry shows the RMSD at which our pipeline reproduced its known binding pose — treat
> entries with higher RMSD with more caution.

---

## 5. Self-validation suite

Build a test that scans known drugs and asserts their real targets appear in the top
results. Start with:

| Drug | Target that must rank in the top 10% |
| --- | --- |
| aspirin, ibuprofen, celecoxib | COX-1 and/or COX-2 |
| imatinib | ABL |
| erlotinib, gefitinib | EGFR |
| donepezil | acetylcholinesterase |
| methotrexate | DHFR |
| atorvastatin | HMG-CoA reductase |
| sildenafil | PDE5 |
| oseltamivir | neuraminidase |

Report this as **panel recall** — the fraction of known drug–target pairs the panel
recovers — and **publish the number on the page.** If it is 60%, say 60%. A screening tool
that states its own recall is unusual and is the whole brand.

Run it in CI. If recall drops after a panel change, fail the build.

---

## 6. Do not

- Do not rank by raw score, even temporarily.
- Do not include a target that failed redocking validation.
- Do not describe results as predicted binding, affinity, or activity. They are ranked
  hypotheses.
- Do not call a scan "complete coverage" of anything. The panel is 50 proteins out of
  roughly 20,000.
- Do not add the repurposing direction (one target against a drug library) in this task.
  Same engine, separate build, after this ships.
