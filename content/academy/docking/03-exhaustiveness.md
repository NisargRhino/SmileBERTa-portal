---
title: Exhaustiveness, sampling and what it costs
summary: Why two runs of the same input disagree, how much search is enough, and how to tell when sampling failed.
minutes: 10
---

Vina's search is **stochastic**. It starts from random positions, perturbs
them, keeps what improves, and repeats. Run it twice with different seeds and
you get different answers.

That is not a defect. The search space is far too large to enumerate: a ligand
with eight rotatable bonds in a 24 Å box has more conformations and placements
than any exhaustive method could visit. Sampling is the only option.

## What exhaustiveness controls

`exhaustiveness` sets how many independent search runs are performed. The
default is 8. Doubling it roughly doubles the runtime and improves the odds
that the best pose found is the best pose that exists.

Rough guidance:

| Setting | Use |
| --- | --- |
| 8 | Default. Fine for rigid, small ligands and for first-pass triage. |
| 16–32 | A result you intend to report or act on. |
| 64+ | Flexible ligands, many rotatable bonds, or when runs disagree. |

Returns diminish. Going from 8 to 32 usually matters; going from 32 to 128
usually does not.

## How to tell sampling failed

Sampling failure does not announce itself, but it leaves traces.

**Run it more than once.** Three runs with different seeds. If the top pose is
the same each time, sampling converged. If the top pose moves around the
pocket, it has not, and no single run of it is trustworthy.

**Look at the score spread.** If the top pose is well separated from the
second, the search found something distinct. If the top ten scores sit within
0.2 kcal/mol of each other, the ranking is noise and the ordering means
nothing.

**Count rotatable bonds.** Above about ten, treat the default exhaustiveness as
insufficient by default.

## What it costs

Docking is CPU-bound and parallelises well across cores. The time scales
roughly with exhaustiveness, with the number of rotatable bonds, and with box
volume.

This matters commercially as well as scientifically. On this platform
exhaustiveness is tier-gated for that reason: the free tier allows 8, and
higher settings cost real CPU time that somebody pays for. A virtual screen of
ten thousand compounds at exhaustiveness 32 is a serious amount of compute, not
a button.

## A note on comparing runs

Never compare a score from an exhaustiveness-8 run against one from an
exhaustiveness-32 run. The second had more chances to find a better pose, so
its score is better partly for that reason alone. Hold the settings fixed
across everything you intend to compare.

## Check

```questions
[
  {
    "q": "You run the same ligand and receptor twice and get different top poses. What does that mean?",
    "options": ["The stochastic search has not converged", "The receptor input file is corrupt", "The software build must be broken", "This cannot happen with fixed inputs"],
    "answer": 0,
    "why": "Vina's search starts from random positions. Disagreement between seeds means sampling has not converged."
  },
  {
    "q": "The top ten poses all score within 0.2 kcal/mol of each other. What should you conclude about the ranking?",
    "options": ["The ligand is conformationally rigid", "The compound binds unusually tightly", "The search box was set too large", "The ordering is within noise"],
    "answer": 3,
    "why": "A spread that small is noise. A meaningful top pose is well separated from the runner-up."
  },
  {
    "q": "Why must you not compare a score from exhaustiveness 8 against one from exhaustiveness 32?",
    "options": ["Vina explicitly forbids the comparison", "The longer search had more chances to succeed", "The two runs report different units", "Exhaustiveness 32 uses another scoring function"],
    "answer": 1,
    "why": "Hold settings fixed across anything you intend to compare, or you are partly ranking by how hard you searched. Part of the difference is search effort rather than chemistry, so hold the settings fixed across anything you intend to compare."
  },
  {
    "q": "Your ligand has fourteen rotatable bonds. What is the sensible default assumption?",
    "options": ["Exhaustiveness 8 will be perfectly adequate", "A ligand that flexible cannot be docked", "Rotatable bond count does not affect sampling", "Exhaustiveness 8 is probably insufficient"],
    "answer": 3,
    "why": "Above roughly ten rotatable bonds the conformational space is large enough that the default search is likely to miss the best pose. The result needs repeat runs to check whether the search converged at all."
  }
]
```
