---
title: Drug-likeness and what the filters miss
summary: Lipinski, Veber, QED and PAINS, what each was derived from, and why a failed rule is a question rather than a verdict.
minutes: 10
tool: admet
tool_input: CC(C)Cc1ccc(cc1)C(C)C(=O)O
---

A molecule that binds the target is not yet a drug. It also has to get into the
body, reach the target, survive long enough, and not poison anything on the
way. Drug-likeness filters are cheap, structure-only guesses at whether that is
plausible.

They are guesses. Treat a failed rule as a reason to look closer.

## Lipinski's Rule of Five

Derived in 1997 from compounds that had reached phase II, as a description of
**orally absorbed** drugs. A compound is flagged if two or more of these hold:

- Molecular weight > 500 Da
- cLogP > 5
- Hydrogen bond donors > 5
- Hydrogen bond acceptors > 10

Three things are routinely forgotten about it. It is about **oral absorption**,
so it says nothing about an injected drug. It is **descriptive**, drawn from
what happened to succeed, not a mechanism. And it allows one violation; it was
never a four-part checklist.

Plenty of important drugs break it. Most antibiotics, many antifungals, and
essentially every kinase inhibitor approved in the last decade sits near or
beyond the edge.

## Veber's rules

Added two shape terms that Lipinski missed:

- Rotatable bonds ≤ 10
- Polar surface area ≤ 140 Å²

Rotatable bonds matter because a floppy molecule pays a larger entropic price
on binding and tends to cross membranes less well.

## QED

**Quantitative Estimate of Drug-likeness** rolls eight properties into a single
number between 0 and 1, weighted by how marketed drugs are distributed. It is
more useful than a pass/fail rule because it degrades gracefully: 0.8 is very
drug-like, 0.3 is not, and nothing falls off a cliff at an arbitrary threshold.

It inherits the same bias. QED measures resemblance to **existing oral
drugs**. A genuinely novel chemotype can score low for being unusual rather
than for being bad.

## PAINS

**Pan-Assay Interference Compounds** are substructures that show up as hits
again and again across unrelated screens. They are not promiscuous binders;
they interfere with the *assay*: absorbing light at the readout wavelength,
generating peroxide, aggregating and sequestering protein, reacting covalently
with anything nearby.

A PAINS match is a strong reason to distrust a screening hit. It is **not** a
reason to discard a compound whose activity has been confirmed by an
orthogonal method. Several marketed drugs contain PAINS substructures.

Brenk and NIH alerts are advisory lists of groups medicinal chemists prefer to
avoid in a lead series, which is a weaker claim than PAINS makes.

## Synthetic accessibility

SA_Score estimates how hard a molecule is to make, from 1 (easy) to 10 (hard),
based on how common its fragments are in known chemistry. A generative model
will happily propose something that scores 9, and nobody will ever make it.

## What all of this misses

None of these filters say anything about:

- whether the compound actually binds the target
- metabolic stability
- active transport, which moves many drugs across membranes against the rules
- toxicity from a metabolite rather than the parent compound
- the dose you would need

A molecule can pass every filter listed here and be useless or dangerous. The
filters remove obvious problems cheaply. That is their whole job.

## Check

```questions
[
  {
    "q": "Lipinski's Rule of Five was derived to describe what?",
    "options": ["Injected protein biologics", "Drugs given by any route", "Orally absorbed drugs", "Compounds known to be toxic"],
    "answer": 2,
    "why": "It describes oral absorption. It says nothing useful about an injected drug."
  },
  {
    "q": "How many Lipinski criteria must a compound violate before it is flagged?",
    "options": ["Two", "Three", "One", "All four"],
    "answer": 0,
    "why": "Two or more. It was never a four-part checklist, and one violation is explicitly allowed."
  },
  {
    "q": "A screening hit matches a PAINS substructure. What does that suggest?",
    "options": ["The compound cannot be synthesised", "The compound is likely to be toxic", "The compound binds many proteins", "The hit may be an assay artefact"],
    "answer": 3,
    "why": "PAINS interfere with the assay itself, by absorbing at the readout wavelength, aggregating, generating peroxide or reacting. That is a reason to confirm with an orthogonal method, not a reason to discard the compound outright, and it is not the same thing as toxicity."
  },
  {
    "q": "Why can a genuinely novel chemotype score poorly on QED?",
    "options": ["QED measures resemblance to marketed drugs", "QED needs 3D coordinates to be computed", "QED only works on very small molecules", "QED is initialised with random weights"],
    "answer": 0,
    "why": "QED is weighted by how marketed drugs are distributed. Novelty and badness look similar to it."
  },
  {
    "q": "Which of these do drug-likeness filters say nothing about?",
    "options": ["Molecular weight", "Polar surface area", "Hydrogen bond donor count", "Whether it binds the target"],
    "answer": 3,
    "why": "Every filter here is computed from structure alone. None of them know anything about the target."
  }
]
```
