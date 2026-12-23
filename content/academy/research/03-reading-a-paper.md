---
title: Reading a paper critically
summary: Going at the figures before the abstract, finding the controls, and noticing what a paper does not say.
minutes: 11
---

A paper is an argument, written by people who want it to be accepted. Reading
it well means reconstructing what was actually done, which is not always what
the abstract says was done.

## Read it out of order

The abstract is the authors' summary of their own work and it is the most
optimistic paragraph in the document. Read it last.

Start with the **figures**. The figures are the data. If you can follow the
figures and their captions, you have the result; the text is the
interpretation laid over it. A paper whose figures do not support its abstract
is not rare.

Then read the **methods**, which is where the paper is most honest, because
methods are hard to overstate without lying outright. Then the results. Then
the discussion, sceptically. Then the abstract, and see whether it matches
what you found.

## What to look for

**The control.** What was the comparison? A compound that reduces tumour
growth compared to nothing is a much weaker claim than one compared to the
current standard of care. In computational work the equivalent is the
baseline: a model that beats random is not interesting; a model that beats the
simplest sensible heuristic might be.

**The n.** How many animals, patients, compounds, runs? A difference between
two groups of five mice is a different kind of evidence from a difference
between two groups of five hundred patients. Where the n is not stated
clearly, that is itself information.

**The error bars, and what they mean.** Standard deviation and standard error
are different, and a figure that does not say which is being shown is hiding
the difference. Standard error is always the smaller and more flattering one.

**Whether the test matches the design.** A result that is significant only
after the groups have been re-cut several ways is a different claim from one
that was predicted in advance.

**The selection.** Which compounds, patients or structures made it into the
analysis, and which were excluded, and why? Exclusions decided after seeing
the data are where a great many irreproducible results come from.

## What is not there

Two absences matter more than most of what is present.

**Negative results.** If a paper reports one successful series, ask what
happened to the others. Compounds that were made and did not work are rarely
shown, which makes a series look more successful than it was.

**The failed replicate.** Papers very seldom report "we did this three times
and it worked once". The convention is to show the representative experiment,
and "representative" is doing a lot of work in that sentence.

## In computational papers specifically

Ask how the test set was separated from the training set. If molecules were
split at random, close analogues of the training compounds are in the test
set, and the reported accuracy is inflated. A scaffold split is the honest
version, and it almost always produces worse numbers, which is the point.

Ask whether the baseline is real. The benchmark on this platform exists
because a model here was once beaten by predicting the single most common
answer, and that only became visible when someone bothered to compute the
trivial baseline.

## Check

```questions
[
  {
    "q": "Why read a paper's figures before its abstract?",
    "options": ["Abstracts are usually written by an editor", "Figures are published before the text", "The figures are the data, the abstract is a claim", "Figure captions contain the statistical tests"],
    "answer": 2,
    "why": "The abstract is the authors' most favourable summary of their own work. The figures are what was actually measured, so reading them first lets you form a view before being told one."
  },
  {
    "q": "A figure shows error bars but does not say what they represent. Why does that matter?",
    "options": ["Error bars are meaningless without a p-value", "Standard error looks smaller than standard deviation", "Journals require error bars to be standard deviation", "It means the sample size was too small to report"],
    "answer": 1,
    "why": "Standard error shrinks as the sample grows and is always the more flattering of the two, so an unlabelled error bar hides which is being shown."
  },
  {
    "q": "In a machine learning paper, why does a random train/test split inflate the reported accuracy?",
    "options": ["Random splits use more data for training", "Test sets become too small to be meaningful", "Close analogues end up on both sides of the split", "The random seed is rarely reported"],
    "answer": 2,
    "why": "Molecules in a dataset come in families. A random split puts near-identical compounds in both sets, so the model is partly being tested on what it memorised. A scaffold split separates the families and gives lower, more honest numbers."
  },
  {
    "q": "Why is 'a representative experiment is shown' worth noticing?",
    "options": ["It indicates the figure was reused", "It means the data were simulated", "It usually signals a statistical error", "It hides how many were not representative"],
    "answer": 3,
    "why": "The phrase is standard and usually honest, but it conceals how many repeats were done and how consistent they were. An experiment that worked once in four is also described this way."
  },
  {
    "q": "What makes a control adequate?",
    "options": ["It compares against the realistic alternative", "It uses the same number of samples", "It is run by an independent laboratory", "It was registered before the study began"],
    "answer": 0,
    "why": "Beating nothing is a weak claim. The control has to be whatever you would otherwise have done, which in a clinic is the standard of care and in a model is the simplest sensible baseline."
  }
]
```
