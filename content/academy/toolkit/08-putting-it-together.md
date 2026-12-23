---
title: Putting it together
summary: A full pass through a project with these tools, in order, and the points where you should stop rather than continue.
minutes: 12
tool: disease-targets
---

A worked path through the toolkit, with the decision points marked. The point
is less the sequence than the places where the right move is to stop.

## 1. Is the target worth it

**Target Validation** for the evidence breakdown. **Clinical Trials** for what
has been tried. **Literature Search** for why previous attempts failed.

*Stop here if*: the association is text mining only, or several trials have
terminated for efficacy reasons and nothing about your approach is different.
This is the cheapest stop available and the one most often skipped.

## 2. What are you aiming at

**Protein Domains** for which region. **Structure Finder** for whether an
experimental structure exists and what is bound in it. **AlphaFold
Structures** only if nothing experimental exists, and then check the local
pLDDT.

*Stop here if*: the only structures are of a different domain from the one
you intend to target.

## 3. Where is the site

**Pocket Finder** for cavities ranked by druggability, with lining residues to
check against what you expect. A crystal ligand beats a predicted pocket
whenever one exists.

*Stop here if*: no cavity scores as druggable and there is no known ligand
site. That is a hard target, and knowing it now is worth a great deal.

## 4. Can you trust your setup

**Redocking validation** before anything else. Dock a known ligand back into
its own site and see whether you recover the pose.

*Stop here if*: the RMSD is above 3 angstrom. Fix the setup or accept that
docking is not going to inform this project. Do not proceed and hope.

## 5. Find and make candidates

**Compound Lookup** to get known actives as structures. **Similarity Search**
and **Shape Overlay** for analogues and for scaffold hops. **Reaction
Enumerator**, **Fragment Linking** and **Bioisostere Finder** to generate what
comes next. **Tautomer Explorer** before docking any of it.

## 6. Filter before you dock

**ADMET Profiler**, **Liability Filters** and **Synthesisability** first.
Docking is the expensive step; a compound that will be thrown out for a PAINS
alert or an SA score of 8 should be thrown out before it is docked, not after.

## 7. Dock, and read the poses properly

**Docking**, then **Interaction Fingerprint** to compare poses by contacts
rather than by score. Agreement with a known inhibitor's contacts is stronger
evidence than a slightly better number.

## 8. Learn from the series

**Scaffold Analysis** for what the set is made of. **Matched Molecular Pairs**
for what each single change moved.

## The habit worth keeping

At each stage ask what result would make you stop. If there is no such result,
the stage is decoration rather than a decision, and the honest move is to skip
it and admit the decision was already made.

## Check

```questions
[
  {
    "q": "Why should ADMET and liability filtering come before docking rather than after?",
    "options": ["Filters require the docked conformer", "Docking is the expensive step in the sequence", "Docking scores depend on predicted solubility", "Filters are more accurate on unbound ligands"],
    "answer": 1,
    "why": "A compound that will be rejected for a PAINS alert or poor synthesisability should be rejected before spending the search time, not after."
  },
  {
    "q": "Redocking gives 3.6 angstrom. What should happen next?",
    "options": ["Raise exhaustiveness and try again", "Fix the setup or stop docking this target", "Proceed, since the ligand may be unusual", "Switch to a predicted structure instead"],
    "answer": 1,
    "why": "The test says this setup cannot reproduce a known answer. Continuing anyway means generating predictions you already have evidence not to trust."
  },
  {
    "q": "Which stop is described as the cheapest available and most often skipped?",
    "options": ["Rejecting a hard target after pocket finding", "Abandoning docking after a failed redock", "Dropping a compound on a PAINS alert", "Abandoning a target with no causal evidence"],
    "answer": 3,
    "why": "Target validation costs one query and can save years. It is skipped because projects usually begin with enthusiasm for a target rather than a question about it."
  },
  {
    "q": "What is the test of whether a stage in this sequence is a real decision?",
    "options": ["Whether it produces a numerical score", "Whether some result would make you stop", "Whether the tool cites a published basis", "Whether it can be automated end to end"],
    "answer": 1,
    "why": "If no possible outcome would change what you do next, the stage is not informing a decision. Running it anyway produces a number that justifies a choice already made."
  },
  {
    "q": "Why run the Tautomer Explorer before docking a generated set?",
    "options": ["Docking programs reject ambiguous structures", "It reduces the number of compounds to dock", "The enumerated form may not be the right one", "Tautomers change the compound's molecular weight"],
    "answer": 2,
    "why": "Enumeration and reaction tools emit whichever tautomer the SMARTS produced, which is frequently not the predominant form. Docking the wrong one presents the wrong hydrogen-bonding pattern to the pocket."
  }
]
```
