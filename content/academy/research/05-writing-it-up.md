---
title: Writing it up so someone can check it
summary: The structure of a paper, the methods section as the load-bearing part, and what makes a figure readable.
minutes: 11
---

A result that nobody can reproduce from your description is not yet a result.
Writing is not the thing you do after the science; it is the part that makes
the science usable by anyone else.

## The structure, and what each part is for

**Introduction.** What is the question, why does it matter, and what is
already known. It ends with what this paper adds. Three paragraphs is often
enough. The commonest failure is a review of the whole field with the actual
question buried on page two.

**Methods.** What you did, in enough detail to repeat. This is the
load-bearing section and the one most often written carelessly.

**Results.** What you observed, without interpretation. Figures carry the
argument; the text points at them and states what they show.

**Discussion.** What it means, how it fits with other work, and what the
limitations are. A discussion with no limitations paragraph reads as either
careless or evasive.

## Methods, specifically

The test is simple: could a competent stranger, with your paper and no access
to you, get the same answer?

For computational work that means stating the software and its **version**,
the parameters you changed from default, the random seed if the method is
stochastic, where the data came from and on what date, how you split train
from test, and what hardware if runtime matters.

"Docking was performed with AutoDock Vina" fails this test completely. Which
version, what box, what exhaustiveness, how was the receptor protonated, which
tautomer of the ligand was used, how many runs, and what was done with the
results? Each of those changes the answer.

The version number matters more than people expect. Methods change between
releases, and a result produced with one version may not reproduce with the
next.

## Figures

A figure should be readable without the caption, and the caption should make
it readable without the text.

Label the axes, with units. State the n somewhere. Say what the error bars
are. Do not start a bar chart's axis anywhere but zero, because the length of
the bar is the comparison the reader is making. Choose colours that survive
greyscale printing and that someone with colour blindness can still separate.

If a figure needs three paragraphs of explanation, it is doing too much.
Split it.

## Reporting what did not work

A paper that reports only the series that worked is misleading even when
every sentence in it is true. The compounds that were made and did not work
are evidence, and leaving them out makes the hit rate look better than it was.

The same applies to parameters. If a model works at one learning rate and not
at three others, say so. Someone will otherwise spend a week rediscovering it.

This is also the standard this platform holds itself to. The benchmark here
reports the cases where a model is beaten by a trivial baseline, because a
benchmark that only reports wins is advertising.

## Check

```questions
[
  {
    "q": "What is the test of an adequate methods section?",
    "options": ["It cites the original method papers", "A stranger could reproduce the result from it", "It fits within the journal's word limit", "It lists every piece of software used"],
    "answer": 1,
    "why": "Reproducibility by someone with no access to you is the whole purpose. Citations and software lists are means to that end, not the test itself."
  },
  {
    "q": "Why does the version number of a tool belong in the methods?",
    "options": ["Journals require software citations", "Readers need it to buy the right licence", "Methods change between releases", "It establishes priority for the work"],
    "answer": 2,
    "why": "Algorithms and defaults change between versions, so a result produced under one may not reproduce under another. Without the version the reader cannot know which they are reproducing."
  },
  {
    "q": "Why should a bar chart's axis start at zero?",
    "options": ["Negative values cannot otherwise be shown", "Most plotting libraries default to it", "Bar length is the comparison being made", "It keeps the aspect ratio consistent"],
    "answer": 2,
    "why": "The reader compares the bars by length, so a truncated axis exaggerates a difference without stating that it has. Line plots of a trend are a different case."
  },
  {
    "q": "Why report the compounds or conditions that did not work?",
    "options": ["Reviewers require a minimum data volume", "Omitting them overstates the success rate", "Negative results are easier to publish", "It demonstrates thoroughness to the editor"],
    "answer": 1,
    "why": "Showing only the series that worked makes the approach look more productive than it was, and sends the next person down paths you already know are dead."
  },
  {
    "q": "What does a discussion with no limitations paragraph suggest?",
    "options": ["The work was unusually thorough", "The journal removed it in editing", "The result is statistically robust", "The authors have not looked for them"],
    "answer": 3,
    "why": "Every study has limitations. Their absence reads as either not having looked or having decided not to mention them, and neither builds confidence."
  }
]
```
