---
title: Using the filters without being used by them
summary: Where to apply a filter in a real workflow, what rule-based and model-based predictions each cost you, and how to read a panel that says "unavailable".
minutes: 10
tool: admet
---

The filters from the previous units are cheap and shallow. This unit is about
where they belong in a workflow and how to avoid the two opposite mistakes.

## The two mistakes

**Over-filtering.** Applying every rule as a hard gate removes most of your
library, including the interesting parts. Novel chemotypes look unusual, and
every one of these measures penalises unusual. A series that would have worked
is gone before anyone looks at it.

**Under-filtering.** Ignoring the rules entirely means spending months on a
series that was never going to be orally available, and finding out at the
pharmacokinetics stage.

The shape of the answer is almost always: **filter softly and early, rank
rather than reject, and look at what you are throwing away.**

## Where each thing belongs

**Early, on a large virtual library.** Use hard structural filters only for
genuinely disqualifying things: reactive groups you will never want, obviously
unmakeable compounds, molecules far outside the size range. Keep the property
filters as a ranking, not a gate.

**On screening hits.** This is where PAINS earns its place. A hit matching a
PAINS substructure needs confirmation by an orthogonal assay before anyone
invests in it.

**On a lead series.** Now the properties matter in detail, and you are
optimising within a series rather than filtering across one. Track logP and
TPSA as you add groups, because potency gained by adding lipophilicity is
usually borrowed against solubility and promiscuity.

**Never as a final answer.** Everything here is computed from a 2D structure.

## Rule, regression, or model

It is worth knowing which kind of number you are looking at, because they fail
differently.

**A rule** such as Lipinski is a threshold drawn from a historical dataset. It
has no error bar, it does not degrade gracefully, and a compound at 501 Da is
not meaningfully different from one at 499.

**A regression** such as ESOL is fitted to measured data and has a known error
band. It gives a real estimate and will be wrong by a predictable amount.

**A trained model** such as a CYP or hERG classifier can be much better than
either, and depends entirely on what it was trained on and how it was
validated. The questions from the Foundations course apply: what was the split,
what is the baseline, what does it fail at.

## Reading "unavailable"

This platform's ADMET page reports some endpoints as **unavailable** rather
than estimating them. Those are the ones that need a trained model it does not
have: CYP inhibition, hERG, Ames mutagenicity, LD50.

Treat that as the page working correctly. Every number it does give you cites
the published method behind it. An endpoint reported as unavailable is an
instruction to go and find a real prediction or a real measurement, and a
fabricated number in that slot would have quietly removed the instruction.

When you use a tool that does fill those slots, the question to ask is not
whether the number looks reasonable. It is what the model was trained on, how
it was split, and what it scores against a trivial baseline.

## Check

```questions
[
  {
    "q": "What is the main risk of applying every drug-likeness rule as a hard gate on a virtual library?",
    "options": ["Novel chemotypes look unusual to every measure", "It is computationally expensive to run", "The rules will crash the screening software", "Nothing: hard gates are good practice"],
    "answer": 0,
    "why": "These measures penalise novelty and badness identically. Rank rather than reject, and look at what you are discarding. You discard the interesting chemistry before anyone looks at it."
  },
  {
    "q": "At which stage does PAINS filtering earn its place most clearly?",
    "options": ["On a lead series during optimisation", "On screening hits, where they are triaged", "On the final nominated clinical candidate", "On the prepared receptor structure"],
    "answer": 1,
    "why": "PAINS predicts assay interference, so it is most useful exactly where assay hits are being triaged. A match there means confirm with an orthogonal assay before investing."
  },
  {
    "q": "How does a rule like Lipinski differ from a regression like ESOL?",
    "options": ["They are two names for the same thing", "ESOL has no grounding in measured data", "A threshold has no error bar; a fit does", "The rule is the more accurate of the two"],
    "answer": 2,
    "why": "Knowing which kind of number you have tells you how it will fail. A threshold does not degrade gracefully; a regression does. The regression is fitted to measured data and is wrong by a predictable amount; the threshold came from a historical set and carries no error bar."
  },
  {
    "q": "During lead optimisation you gain potency by adding a lipophilic group. What is the likely cost?",
    "options": ["The compound becomes impossible to make", "Nothing: potency is a free improvement", "The molecular weight goes down sharply", "Solubility and promiscuity, as it is borrowed"],
    "answer": 3,
    "why": "This is why ligand efficiency and lipophilic efficiency are tracked rather than raw potency."
  },
  {
    "q": "An ADMET page reports hERG as 'unavailable'. How should you read that?",
    "options": ["The tool is working exactly as intended", "The page has failed to load properly", "That the compound does not bind hERG", "That hERG is not worth worrying about"],
    "answer": 0,
    "why": "A plausible number in that slot would quietly remove the prompt to go and get a real answer. The blank is an instruction to go and find a real prediction."
  }
]
```
