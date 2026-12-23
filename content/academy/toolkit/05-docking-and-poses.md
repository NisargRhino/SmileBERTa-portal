---
title: Docking, and reading what comes back
summary: Running a dock, validating the setup before trusting it, and comparing poses by what they touch rather than by score.
minutes: 12
tool: docking
---

Docking is the most used and most over-trusted calculation in the field. Two
tools run it; a third tells you whether it worked.

## Running it

**Docking** prepares receptor and ligand, runs AutoDock Vina in a box you
define, and reports poses with scores, contacts and hydrogen bonds.

The score is in kcal/mol and looks like a binding free energy. It is not one.
Scoring functions are fitted approximations and their correlation with
measured affinity is weak. The practical consequence: **a difference of 0.3
kcal/mol between two poses means nothing**, and ranking a hundred compounds by
score gives you a list whose top is enriched in binders, not a list in order
of affinity.

Exhaustiveness controls how hard the search tries. Too low and you get a bad
pose because the search missed the good one, which is a different failure from
a bad pose because the scoring is wrong. Raising it costs time and does not
fix the second problem.

The box matters more than most parameters. Too small and the right pose cannot
fit; too large and the search wastes effort and finds spurious surface sites.
Pocket Finder gives you a centre and a box; a crystal ligand gives you a
better one.

## Finding out whether to trust it

**Redocking validation** takes a structure with a co-crystallised ligand,
rebuilds that ligand from scratch, docks it back into its own site, and
measures how far the result is from where crystallography says it sits.

The crystal coordinates are never used as the starting point. An independently
embedded conformer is what makes the test real.

The bands are fixed: **at or under 2 angstrom RMSD is reliable, under 3 is
marginal, above that is unreliable**. They are not softened, and there is no
retry-until-it-passes logic. An "unreliable" verdict is a successful run of
the test; it tells you this setup cannot reproduce a known answer, so its
predictions about unknown ones should not be trusted.

Run this before a campaign, not after a disappointing result.

## Comparing poses

**Interaction Fingerprint** turns a pose into the set of residue contacts it
makes and compares two poses residue by residue.

This exists because the score hides the thing you most need to see. Two poses
can land within a tenth of a kcal/mol of each other and occupy different parts
of the pocket, pointing in opposite directions, touching entirely different
residues. One may reproduce the contacts a known inhibitor makes and the other
may not. The score says they are equivalent. They are not.

If you know which residues a reference compound engages, agreement with those
contacts is better evidence than a slightly better score.

## Check

```questions
[
  {
    "q": "Two poses score 0.3 kcal/mol apart. What does that difference tell you?",
    "options": ["The better-scoring pose binds more tightly", "Essentially nothing, given scoring error", "The poses differ by roughly one hydrogen bond", "The search has not yet converged"],
    "answer": 1,
    "why": "Scoring functions are fitted approximations whose error is considerably larger than 0.3 kcal/mol. Differences that small are inside the noise."
  },
  {
    "q": "A redocking run returns 3.4 angstrom RMSD. What is the right response?",
    "options": ["Re-run with higher exhaustiveness until it passes", "Accept it, since under 5 angstrom is conventional", "Treat this setup's predictions as untrustworthy", "Use the crystal pose as the starting conformer"],
    "answer": 2,
    "why": "Above 3 angstrom is the unreliable band. The test has done its job: this setup cannot reproduce a known answer, so it should not be trusted on unknown ones. Retrying until it passes destroys the test."
  },
  {
    "q": "Why does redocking embed a fresh conformer instead of using the crystal coordinates?",
    "options": ["Crystal coordinates lack hydrogen atoms", "Starting from the answer would not test anything", "Vina cannot accept experimental geometry", "It ensures the ligand is correctly protonated"],
    "answer": 1,
    "why": "If the search begins at the crystal pose it only has to avoid moving. Starting from an independently generated conformer is what makes recovering the pose evidence of anything."
  },
  {
    "q": "What does an interaction fingerprint reveal that a score cannot?",
    "options": ["The strain energy of the bound conformer", "Which residues the pose actually touches", "The predicted dissociation constant", "How many conformers were searched"],
    "answer": 1,
    "why": "Two poses with nearly identical scores can sit in different sub-pockets touching different residues. Comparing contacts against a known inhibitor's is stronger evidence than a marginally better score."
  },
  {
    "q": "What is the effect of a docking box that is too large?",
    "options": ["Vina refuses to run beyond a size limit", "The receptor must be re-protonated", "Memory use grows beyond the service limit", "Search effort is diluted across the box"],
    "answer": 3,
    "why": "A big box spreads the same search effort over more space, so the real site is sampled less thoroughly, and spurious shallow surface pockets start producing competitive-looking scores."
  }
]
```
