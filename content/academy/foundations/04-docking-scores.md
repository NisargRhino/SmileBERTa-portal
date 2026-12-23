---
title: What a docking score does and does not tell you
summary: Why −9.2 kcal/mol is not a prediction of affinity, and what docking is actually good at.
minutes: 12
tool: docking
---

Docking takes a molecule and a protein pocket, tries many positions and
orientations, and reports the ones it likes best with a number attached. That
number is the most over-read quantity in the field.

## What the number is

A docking score is the output of a **scoring function**: a fast, approximate
sum of terms for steric fit, hydrogen bonding, hydrophobic contact and a
penalty for the ligand's lost flexibility. AutoDock Vina reports it in
kcal/mol, which makes it look like a binding free energy.

It is not one. It is a ranking heuristic calibrated so that the numbers land
in a familiar range. Published correlations between docking score and measured
affinity are typically around **R² = 0.4 or worse** across diverse compounds,
which means the score explains less than half the variation in what you
actually care about.

## What docking is good at

Used for what it can do, docking is genuinely useful:

- **Pose prediction.** Given that a molecule binds, where does it sit? Docking
  gets this right, within 2 Å, for a substantial fraction of cases. This is
  the strongest claim it can make.
- **Enrichment.** Over a large library, actives tend to score better than
  decoys. Not reliably per compound, but as a filter that puts more real
  binders near the top of a list than chance would.
- **Triage.** Ruling out molecules that physically cannot fit.

## What it is not good at

- **Predicting affinity.** A score of −9.2 does not mean nanomolar.
- **Comparing different molecules precisely.** A 0.3 kcal/mol gap between two
  compounds is noise.
- **Comparing across targets.** Scores are not transferable between pockets.
  A −10 in a large greasy pocket and a −10 in a small polar one say different
  things, and larger molecules score better almost automatically because more
  atoms means more favourable terms.

That last point deserves emphasis. Docking scores correlate with molecular
size. If you rank a diverse library purely by score, you will largely rank it
by molecular weight.

## Exhaustiveness

Vina's `exhaustiveness` setting controls how hard the search tries. The search
is stochastic, so two runs of the same input can give different answers. Low
exhaustiveness on a flexible ligand may simply fail to find the right pose,
and you will not be told; you will get a worse score and no warning.

A practical rule: if a result matters, run it more than once and see whether
the top pose is stable.

## Redocking validation

The honest way to find out whether docking works **for your system** is to
test it on a case where you already know the answer.

Take a crystal structure that contains a bound ligand. Remove the ligand,
generate a fresh conformer from its chemical definition, and dock it back into
the pocket. Then measure the RMSD between your predicted pose and the
crystallographic one.

- **≤ 2 Å**: reliable for this system.
- **2–3 Å**: marginal, roughly the right region, details wrong.
- **> 3 Å**: unreliable. Do not trust poses from this setup.

Two things make this a real test rather than a ritual. First, the starting
conformer must be generated independently, not taken from the crystal
coordinates, or you are measuring whether the pose stayed where you put it.
Second, an "unreliable" verdict is a successful experiment. It told you
something true. Retrying until it passes converts a measurement into a
decoration.

## Check

```questions
[
  {
    "q": "A compound docks at −9.2 kcal/mol. What can you conclude about its affinity?",
    "options": ["Very little: the correlation is weak", "It does not bind the target at all", "It binds at roughly nanomolar affinity", "Its dissociation constant is 9.2 nM"],
    "answer": 0,
    "why": "Reported correlations are around R² = 0.4 or worse across diverse compounds. The score is a ranking heuristic presented in energy units."
  },
  {
    "q": "What is docking most reliable at?",
    "options": ["Predicting selectivity across a family", "Predicting where a known binder sits", "Predicting binding free energy", "Predicting how long a complex lasts"],
    "answer": 1,
    "why": "Pose prediction is the strongest claim docking can make. Affinity, selectivity and kinetics are all much weaker."
  },
  {
    "q": "Why is ranking a diverse library by raw docking score misleading?",
    "options": ["Scores are reported in the wrong units", "Scores are always reported as negative", "Scores correlate strongly with molecular size", "Larger molecules always score worse"],
    "answer": 2,
    "why": "More atoms means more favourable contact terms. Size-normalised measures such as ligand efficiency exist for this reason."
  },
  {
    "q": "In a redocking validation, why must the starting conformer be generated independently rather than taken from the crystal?",
    "options": ["Vina refuses to read crystal coordinates", "Generated conformers dock much faster", "Crystal coordinates are usually wrong", "Otherwise you test only whether it stayed put"],
    "answer": 3,
    "why": "Starting from the answer is not a test: you would be measuring whether the pose drifted, not whether the method can find it from scratch. An independently embedded conformer is what makes the RMSD meaningful, which is why the result records how far the start differed."
  },
  {
    "q": "A redocking run returns 4.1 Å RMSD. What is the right response?",
    "options": ["Record it: the setup is unreliable here", "Report the pose without the caveat", "Conclude the crystal structure is wrong", "Rerun with new settings until it passes"],
    "answer": 0,
    "why": "An unreliable verdict is a real result. Retrying until it passes turns a measurement into a decoration."
  }
]
```
