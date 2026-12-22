---
title: Failure modes, and validating before you trust
summary: The dozen ways docking quietly goes wrong, and the one experiment that tells you whether yours is working.
minutes: 13
tool: docking
---

Docking rarely fails loudly. It fails by returning a confident, well-formatted,
entirely wrong answer. This unit lists the ways, and the check that catches
most of them.

## The common failures

**The box is wrong.** Covered in unit two. Still the most common.

**The wrong protonation state.** A pocket histidine assigned the wrong
tautomer flips a donor into an acceptor and can reverse your ranking.

**A missing cofactor.** Docking into a kinase without its magnesium, or a
metalloenzyme without its zinc, gives a pocket that accepts the wrong things.

**A structure in the wrong conformation.** Many proteins have open and closed
forms, and kinases have active and inactive ones. Docking a type-II inhibitor
into an active-conformation kinase will not work, because the pocket it needs
is not there.

**An apo structure.** Pockets collapse without a ligand. A site that is open in
the holo form can be closed in the apo one, and docking will dutifully report
that nothing fits.

**Insufficient sampling.** Covered in unit three.

**Scoring an undockable molecule.** Very large, very flexible, or very polar
compounds are outside what the scoring function was fitted to.

**Comparing across targets.** Scores are not transferable between pockets.

**Ranking by raw score.** Docking scores correlate with molecular size, so a
raw ranking is partly a ranking by molecular weight. Ligand efficiency, the
score divided by heavy-atom count, is the usual correction.

**Trusting a single run.** The search is stochastic.

**Believing the kcal/mol.** The units are real; the calibration is not.

## The check that catches most of this

**Redocking validation.** Take a structure with a known bound ligand. Remove
the ligand, rebuild it independently from its chemical-component definition,
dock it back, and measure the symmetry-corrected heavy-atom RMSD against the
crystal pose.

The bands:

| RMSD | Verdict |
| --- | --- |
| ≤ 2 Å | Reliable for this system |
| 2–3 Å | Marginal: right region, wrong details |
| > 3 Å | Unreliable: do not trust poses from this setup |

This tests your whole pipeline at once: the receptor preparation, the
protonation, the box, the sampling, the scoring function, on **your** target
rather than on an average over a benchmark set.

Two rules make it meaningful rather than decorative.

**The starting conformer must be independent.** If you dock the crystal
coordinates back in, you are measuring whether the pose stayed put, which it
will. This platform records a `start_rmsd` for exactly this reason: it shows
how far the independently generated conformer was from the crystal pose before
docking began.

**An unreliable verdict is a successful run.** It told you something true
about your system. There is no retry-until-it-passes loop here, deliberately.
A validation you repeat until it agrees with you has stopped being a
validation.

## Consensus as a second opinion

Different scoring functions get different things wrong. Running two engines on
the same input and comparing their top poses gives you something a single run
cannot: a measure of agreement.

When two independently developed scoring functions place a ligand in the same
pose, that is meaningfully more evidence than one of them saying so loudly.
When they disagree, you have learned that the answer is not well determined,
which is exactly the thing a single confident number hides.

## Check

```questions
[
  {
    "q": "What is the characteristic way docking fails?",
    "options": ["It crashes", "It returns an error code", "It returns a confident, well-formatted, entirely wrong answer", "It runs forever"],
    "answer": 2,
    "why": "Almost every failure mode in this unit produces normal-looking output. That is what makes validation necessary rather than optional."
  },
  {
    "q": "Why can docking an apo structure give misleadingly poor results?",
    "options": ["Apo structures have no atoms", "Pockets can collapse without a bound ligand, so the site may be closed in the apo form", "Apo structures are always low resolution", "Vina cannot read apo structures"],
    "answer": 1,
    "why": "Induced fit works both ways. A site open in the holo form may simply not exist in the apo one."
  },
  {
    "q": "Why is ligand efficiency often used instead of the raw docking score?",
    "options": ["It is faster to compute", "Raw scores correlate with molecular size, so dividing by heavy-atom count corrects for ranking by molecular weight", "It converts the score to nanomolar", "It removes the need for sampling"],
    "answer": 1,
    "why": "More atoms means more favourable contact terms. Without the correction, a diverse library ranks largely by size."
  },
  {
    "q": "Your redocking validation returns 3.4 Å. What is the correct action?",
    "options": ["Rerun with a different seed until it passes", "Record the unreliable verdict and do not trust poses from this setup", "Report the poses with a caveat in the discussion", "Reduce the box size until the RMSD improves"],
    "answer": 1,
    "why": "Above 3 Å the setup is unreliable for this system. Retrying until it agrees with you is not validation."
  },
  {
    "q": "Two independently developed scoring functions place a ligand in the same pose. What does that add?",
    "options": ["Nothing, they are both approximations", "Genuine evidence, because the two make different errors; disagreement would instead tell you the answer is not well determined", "It doubles the predicted affinity", "It proves the compound binds"],
    "answer": 1,
    "why": "Agreement between methods with different failure modes is worth more than one method's confidence. Disagreement is also informative, which is the point."
  },
  {
    "kind": "practical",
    "q": "Dock benzamidine (SMILES: NC(=N)c1ccccc1) into 3PTB and report the top pose's score in kcal/mol, as a negative number to one decimal place.",
    "answer": -6.0,
    "tolerance": 1.5,
    "unit": "kcal/mol",
    "tool": "docking",
    "why": "Benzamidine in trypsin is a small, rigid, charge-driven binder and typically scores in the −5 to −7 range. The exact value depends on your settings, which is part of the lesson: this is a ranking heuristic, not a measurement."
  }
]
```
