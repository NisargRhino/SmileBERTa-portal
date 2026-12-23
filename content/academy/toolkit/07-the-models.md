---
title: The models, and what they are worth
summary: The three transformer models on this platform, how they were evaluated honestly, and what the benchmark showed.
minutes: 12
tool: pharmacophore
---

Three tools here are machine learning models rather than calculations. That
makes them a different kind of claim, and the interesting part is how they
were tested.

## Pharmacophore Predictor

For every heavy atom of a molecule, which protein interaction it is predicted
to make: hydrogen bond, salt bridge, pi-stacking, hydrophobic contact.

Two design decisions matter. It is trained on **contacts measured in crystal
structures**, not on docking scores, so it is learning from observation rather
than from another model's output. And it labels atoms of the molecule you
gave it, so the answer is always a real substructure of your input and cannot
hallucinate a group that is not there.

It can be conditioned on a pocket. The ablation comparing pocket-conditioned
against ligand-only is the test of whether it has learned anything about
proteins or only about chemistry, and that comparison is published on the
benchmark page rather than described in prose.

## Drug Classification and Fragment Prediction

**Drug Classification** predicts a therapeutic class from structure.
**Fragment Prediction** proposes a fragment, with invalid outputs corrected to
the nearest valid entry in a vocabulary.

That correction step is worth understanding. A transformer generating SMILES
character by character produces invalid strings reasonably often. Repairing
them to the nearest valid molecule makes the tool usable and means the output
is not purely the model's.

## The benchmark, and why it exists

**Model Hub** and the benchmark page report how these models do, including
where they do badly.

Two findings shaped everything else here.

First, **scaffold splits changed the numbers**. Under a random split,
near-identical analogues of training compounds appear in the test set and
accuracy looks strong. Splitting by scaffold separates the families, and the
numbers fell. The lower numbers are the honest ones.

Second, **a fragment model was beaten by predicting benzene**. The trivial
baseline of always answering with the most common fragment outperformed the
model on some measures. That is not a small embarrassment; it is the single
most useful thing the evaluation produced, because it is invisible unless
somebody computes the baseline.

Both are reported rather than quietly fixed, which is the standard this
project holds itself to. A benchmark that reports only wins is advertising.

## How to use a model here

Treat the output as a hypothesis with a measured error rate, and go and look
up what that error rate is before relying on it. For the pharmacophore model
the per-interaction-type accuracies differ considerably, and the aggregate
hides that.

## Check

```questions
[
  {
    "q": "Why is the pharmacophore model trained on crystal contacts rather than docking scores?",
    "options": ["Crystal data are available in larger volumes", "Docking scores cannot be computed at scale", "It learns from observation, not another model", "Crystal structures include hydrogen positions"],
    "answer": 2,
    "why": "Training on docking output teaches a model to reproduce a scoring function, including its errors. Measured contacts in solved structures are observations of what the molecules actually do."
  },
  {
    "q": "Why did scaffold splitting lower the reported accuracy?",
    "options": ["Scaffold splits use less training data", "Random splits put analogues on both sides", "Scaffold splits exclude the largest compounds", "The evaluation metric changed at the same time"],
    "answer": 1,
    "why": "Molecules come in families. A random split leaves near-identical compounds in both training and test, so part of the score is memorisation. Separating the families gives lower and more honest numbers."
  },
  {
    "q": "A fragment model was outperformed by always predicting benzene. What does this show?",
    "options": ["Benzene is present in most drug molecules", "The trivial baseline must always be computed", "The model needed more training epochs", "The evaluation metric was poorly chosen"],
    "answer": 1,
    "why": "The failure is invisible until someone computes what the naive answer achieves. This is why a trivial baseline belongs in every evaluation, and why it is reported here rather than quietly dropped."
  },
  {
    "q": "Why does the fragment tool repair invalid SMILES to a vocabulary entry?",
    "options": ["The vocabulary improves chemical diversity", "SMILES validation is required by RDKit", "It compresses the model's output space", "Generated SMILES are often invalid"],
    "answer": 3,
    "why": "A transformer writing SMILES one token at a time produces unparseable strings fairly often. Snapping to the nearest valid entry makes the tool usable, at the cost that the output is partly the corrector's."
  },
  {
    "q": "Why does the pharmacophore model label atoms of your own input?",
    "options": ["It is faster than generating a new structure", "The answer is always a real part of your molecule", "Atom indices are required by the depiction code", "It avoids any need for a pocket structure"],
    "answer": 1,
    "why": "Labelling existing atoms means the model cannot invent a functional group that is not in the molecule you supplied. A generative approach could, and that failure would be hard to spot."
  }
]
```
