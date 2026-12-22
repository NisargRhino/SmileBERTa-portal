---
title: What a drug target is
summary: Why most drugs work by sticking to one protein, and why that protein is usually an enzyme or a receptor.
minutes: 9
---

A drug is a small molecule that changes what your body is doing. Almost always
it does that by **binding to one particular protein** and interfering with that
protein's job. That protein is the **target**.

## Why proteins

Your cells run on proteins. They catalyse reactions, carry signals across
membranes, copy DNA, pump ions. When a disease is driven by one of those jobs
being done too much, too little, or at the wrong time, the protein doing the
job is a place to intervene.

Two kinds of target come up constantly:

- **Enzymes**, which speed up a chemical reaction. Block the enzyme and the
  reaction slows. Aspirin blocks cyclooxygenase, so less of the prostaglandin
  that causes inflammation gets made.
- **Receptors**, which sit in a membrane and pass a signal inward when the
  right molecule lands on them. A drug can either mimic that molecule
  (an **agonist**) or sit in the way without triggering anything
  (an **antagonist**).

## The binding site

A protein is a long chain of amino acids folded into a specific shape. That
folding leaves pockets and grooves on the surface. One of those, the
**binding site** or **active site**, is where the protein's natural partner
binds.

A drug works by fitting into that pocket well enough to stay there a useful
fraction of the time. "Fitting" means more than shape. The molecule has to make
favourable chemical contacts with the residues lining the pocket: hydrogen
bonds, charge pairings, flat aromatic rings stacking against each other, oily
surfaces meeting oily surfaces.

This is the central idea of the whole field. Almost everything downstream is
an attempt to predict, measure or improve how well a given molecule sits in a
given pocket.

## Why this is hard

A pocket is not a rigid hole. The protein moves. Water sits in the pocket
before the drug arrives and has to be displaced, which costs energy. The drug
itself is flexible and has to give up some of its freedom to bind, which also
costs energy. The quantity that actually matters, binding free energy, is a
small difference between several large numbers.

That is why a docking score is an estimate and not a measurement, which is the
subject of unit four.

## Selectivity

Humans have around 20,000 proteins, and many of them resemble each other. The
kinase family alone has over 500 members with similar active sites. A molecule
that binds your intended target and also binds forty others will probably cause
side effects.

So a target is not only something to hit. It is something to hit **and not hit
the neighbours**. Selectivity is usually harder than potency.

## Check

```questions
[
  {
    "q": "A drug that sits in a receptor's binding site without triggering the receptor's signal is called:",
    "options": ["A substrate", "An antagonist", "An enzyme", "An agonist"],
    "answer": 1,
    "why": "An antagonist occupies the site and blocks the natural partner without activating the receptor. An agonist activates it."
  },
  {
    "q": "Which of these is NOT one of the chemical contacts that holds a drug in a binding pocket?",
    "options": ["Hydrogen bonds between polar groups", "Pi-stacking between aromatic rings", "Hydrophobic contact between nonpolar surfaces", "Covalent bonds to the protein backbone"],
    "answer": 3,
    "why": "Most drugs bind non-covalently and come off again. A handful of covalent drugs exist, such as aspirin and many antibiotics, but they are the exception and they target a specific side chain, not the backbone."
  },
  {
    "q": "Why is binding free energy hard to predict accurately?",
    "options": ["It can be measured but never calculated", "Computers cannot represent the decimals", "A small difference between large terms", "Proteins are too large to simulate fully"],
    "answer": 2,
    "why": "Large terms that nearly cancel are the hardest thing to estimate: the cost of displacing ordered water, the entropy the ligand loses when it stops tumbling, and the contacts it gains are each far bigger than the few kcal/mol of difference between them. A few percent of error in each term can swamp the answer."
  },
  {
    "q": "Why does selectivity matter as much as potency?",
    "options": ["Many human proteins resemble each other closely", "Potency cannot be measured in a cell-based assay", "Regulators assess selectivity but ignore potency", "Selective drugs are cheaper to manufacture at scale"],
    "answer": 0,
    "why": "A molecule that fits the target often fits its relatives too, and those off-target hits are what show up as side effects. The kinase family alone has over 500 members with similar active sites, and hitting the neighbours is a common reason a potent compound fails."
  }
]
```
