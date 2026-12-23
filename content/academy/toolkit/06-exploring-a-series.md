---
title: Exploring a series
summary: Scaffolds, matched pairs, tautomers and 3D overlay. The tools for a set of molecules rather than one.
minutes: 12
tool: matched-pairs
---

Once there is a series rather than a compound, the useful questions change.
Not "is this good" but "what is this series made of, what did each change do,
and what else could sit here".

## What the set is made of

**Scaffold Analysis** strips every molecule to its Bemis-Murcko framework and
reports which ring systems repeat, which appear once, and which differ only by
a heteroatom.

On a screening set this says what you actually bought: twenty scaffolds
represented a thousand times, or a thousand singletons. On a project series it
shows whether you have explored chemical space or decorated one core for two
years.

## What each change did

**Matched Molecular Pairs** finds molecules sharing a core and differing by a
single substituent, and reports what that one change moved: weight, logP,
polar surface area, hydrogen bonding.

This is the closest thing medicinal chemistry has to a controlled experiment.
Everything else is held constant and one thing varies, so the property change
is attributable.

The limit here is stated plainly by the tool: this platform has no measured
activity data, so it reports **property** changes, not activity changes. A
matched pair analysis over a set with potencies attached is a far more
powerful thing, and that is not what this is.

## Which form you are docking

**Tautomer Explorer** enumerates the forms a molecule can take and shows the
donors and acceptors each presents.

Tautomers are the same compound on paper and different molecules to a docking
program. 2-hydroxypyridine and 2-pyridone offer opposite hydrogen-bonding
patterns to the same pocket, and the form a chemist draws is often not the one
that predominates. A docking result is only as good as the tautomer handed to
it, and this is a common silent error.

The canonical form the tool marks is a scoring heuristic, not a measurement of
what predominates in water, which depends on pH.

## Finding something that looks nothing alike

**Shape Overlay** aligns two molecules in 3D on MMFF94 atom types rather than
on a shared substructure, so it works on compounds with no common scaffold.

That is the scaffold-hopping question. A fingerprint says two compounds are
unrelated; an overlay asks whether they could still present the same shape to
the same pocket. Finding a new scaffold with the same shape is how a project
escapes a patent, a toxicity liability or a metabolic problem tied to its
current core.

The caveats are real: one conformer of each is a lower bound on the best
overlay, the score is unitless and grows with molecular size so it only ranks
against a shared reference, and shape agreement is not a binding prediction.

## Check

```questions
[
  {
    "q": "Why is a matched molecular pair close to a controlled experiment?",
    "options": ["Pairs are always tested in the same assay", "Only one substituent differs between them", "Both compounds share a synthetic route", "The pair is drawn from the same patent"],
    "answer": 1,
    "why": "Everything except one substituent is held constant, so a difference in properties can be attributed to that change rather than to many simultaneous differences."
  },
  {
    "q": "What does this platform's matched pairs tool report, and why?",
    "options": ["Activity changes, from ChEMBL potencies", "Property changes, as it holds no activity data", "Synthetic accessibility changes only", "Both property and predicted activity changes"],
    "answer": 1,
    "why": "The reference set here carries structures, not measured potencies. Reporting an activity delta would require data the platform does not have, so it reports what it can compute."
  },
  {
    "q": "Why does the tautomer handed to a docking run matter?",
    "options": ["Tautomers have different molecular weights", "Vina rejects molecules with mobile protons", "Different tautomers present different donors", "Only the canonical tautomer can be embedded"],
    "answer": 2,
    "why": "2-hydroxypyridine offers a donor where 2-pyridone offers an acceptor. To the scoring function these are different molecules in the same pocket, and the drawn form is often not the predominant one."
  },
  {
    "q": "Why can the Shape Overlay score not be compared across different references?",
    "options": ["It is unitless and grows with molecular size", "It depends on the random seed used", "Each run normalises to its own maximum", "The alignment is not deterministic"],
    "answer": 0,
    "why": "A larger molecule accumulates a higher score simply by having more atoms to match. Scores therefore rank candidates against one shared reference and mean nothing across different ones."
  },
  {
    "q": "A scaffold analysis of a two-year series finds one framework and many singletons elsewhere. What does that suggest?",
    "options": ["The set was purchased from several suppliers", "Scaffold detection has failed on this series", "The compounds are unusually drug-like", "The project has decorated a single core"],
    "answer": 3,
    "why": "One dominant framework across a long series means the work has been substituent exploration rather than scaffold exploration, which is exactly when shape overlay and scaffold hopping become worth trying."
  }
]
```
