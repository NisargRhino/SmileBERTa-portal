---
title: Finding a starting point
summary: The eight search tools, from a drug name to a structure to the evidence that the target is worth the effort.
minutes: 12
tool: compounds
---

A project starts with a name, a disease, or a hunch. None of those is
something a calculation can take as input. The search tools turn them into
something that is.

## From a name to a structure

**Compound Lookup** resolves a drug name, a CAS number or an InChIKey into a
structure via PubChem. Everything else here wants SMILES; a chemist has
"osimertinib". This is the bridge, and it is usually the first thing you touch.

It returns PubChem's own computed properties alongside the structure. Those
are computed, not measured, and they are PubChem's calculations rather than
this platform's, so they will not always agree with the ADMET Profiler's
numbers. Neither is lying; they use different implementations.

## From a disease to a target

**Target Validation** asks the question that belongs before any chemistry:
is there reason to think this protein matters? It splits the evidence by
type, which is the whole point, because an association built from genetics is
a different claim from one built from text mining.

**Target Lookup** goes to ChEMBL for what has actually been measured against
a target: potencies with their assays, and the drugs annotated to it. These
are the only measured affinities anywhere on this platform. Everything else
is computed.

## What is already known

**Literature Search** covers Europe PMC, abstracts and preprints included,
ranked by citations. Citations measure attention, not correctness.

**Clinical Trials** is the counterweight to everything else here. A target
with terminated phase II trials against it has already given you a result,
and no docking score outranks that.

## Chemical space

**Similarity Search** finds compounds in the reference set resembling yours by
Morgan fingerprint Tanimoto similarity. Fingerprint similarity is a
substructure-overlap measure: it is good at finding analogues and blind to
molecules that look different and bind the same way. The Shape Overlay tool is
the answer to that blindness.

**AlphaFold Structures** fetches a predicted structure with its per-residue
pLDDT confidence. Use it when no experimental structure exists, and check the
pLDDT in the region you care about rather than the global score: a model can
be excellent in the core and useless in the loop that forms your pocket.

**Model Hub** browses the transformer models this project publishes and
generates a Colab notebook wired to your own data.

## The order that works

Name to structure. Disease to target. Target to evidence. Evidence to
literature and trials. Only then chemistry. Running it backwards, which is
what happens when a project begins with an interesting molecule, is how teams
end up with a beautifully optimised compound against a target nobody has
validated.

## Check

```questions
[
  {
    "q": "Which tool holds the only measured binding affinities on this platform?",
    "options": ["Similarity Search", "Target Validation", "Target Lookup", "ADMET Profiler"],
    "answer": 2,
    "why": "Target Lookup reads ChEMBL, which extracts measured potencies with their assays from published papers. Everything else on the platform computes its numbers."
  },
  {
    "q": "Why check AlphaFold's per-residue pLDDT rather than the global score?",
    "options": ["Global scores are computed differently per release", "Confidence varies sharply along a single chain", "pLDDT is only defined for individual residues", "The global score excludes side chains entirely"],
    "answer": 1,
    "why": "Confidence varies a great deal along a chain. A high overall score tells you nothing about the specific loop that forms the binding site you intend to dock into."
  },
  {
    "q": "What is fingerprint similarity structurally blind to?",
    "options": ["Molecules that share a substructure", "Differences in molecular weight", "Stereochemistry at a single centre", "Binders that share no substructure"],
    "answer": 3,
    "why": "Tanimoto similarity over Morgan fingerprints measures shared substructure. Two compounds with no common scaffold can still present the same shape to a pocket, and a fingerprint will call them unrelated."
  },
  {
    "q": "Why can PubChem's computed properties differ from the ADMET Profiler's?",
    "options": ["Different implementations of the same descriptors", "PubChem reports measured rather than computed values", "The ADMET Profiler uses a trained neural network", "PubChem rounds all values to one decimal place"],
    "answer": 0,
    "why": "Both are calculated, by different code with different parameterisations. Neither is a measurement, and small disagreements between them are expected rather than a sign that one is broken."
  },
  {
    "q": "A target has three terminated phase II trials. How should that weigh against a strong docking score?",
    "options": ["Equally, since both are single data points", "The docking score, being quantitative, outranks it", "The trials outrank it, being human evidence", "Neither matters without a crystal structure"],
    "answer": 2,
    "why": "Trials are what happened when compounds were given to people. A docking score is a weakly correlated ranking heuristic. They are not comparable kinds of evidence."
  }
]
```
