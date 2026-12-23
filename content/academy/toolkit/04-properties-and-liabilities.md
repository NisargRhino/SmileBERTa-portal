---
title: Properties and liabilities
summary: ADMET, structural alerts and synthesisability. What the cheap filters catch, and the endpoints this platform refuses to guess.
minutes: 12
tool: admet
---

Most compounds that fail do not fail because they stopped binding. They fail
because they could not be absorbed, were cleared too fast, were toxic, or
could not be made. Three tools cover that ground, and the most important thing
about them is what they decline to tell you.

## ADMET Profiler

Absorption, solubility by ESOL, the BOILED-Egg model for gut and brain
penetration, seven drug-likeness filters, and PAINS/Brenk alerts, each citing
a published basis.

What it will not do is predict CYP inhibition, hERG, Ames or LD50. Those need
trained models this project does not have, and they are reported as
**unavailable** rather than estimated.

That refusal is the feature. An invented hERG number looks exactly like a real
one and a chemist will drop a series on it. No number prompts an experiment; a
wrong number ends the question.

## Liability Filters

PAINS, Brenk and NIH alerts, which are three different things and must not be
summed.

**PAINS** means assay interference: compounds that hit in many unrelated
screens through mechanisms like redox cycling or aggregation. A PAINS hit is a
genuine red flag about a screening result.

**Brenk and NIH** are advisory. They flag groups that are often problematic,
and marketed drugs match them routinely. Aspirin matches. The correct reading
of an aspirin-like profile is amber, not red.

Adding the three counts together produces a meaningless number that looks
authoritative, which is the worst combination.

## Synthesisability

Synthetic accessibility and natural-product likeness, both fragment-frequency
statistics against a reference set.

They say how **usual** a molecule looks, not whether a route exists. A low SA
score does not mean anyone has made it; a high one does not mean it is
unmakeable. It means the fragments are unfamiliar, which correlates with
difficulty and is not the same thing.

No route is proposed and no yield predicted, for the same reason the ADMET
tool declines hERG: a plausible-looking wrong route is expensive.

## Reading these together

A compound that binds, passes Lipinski, carries no PAINS alert and scores
below 4 on SA is worth making. One that fails several is worth thinking about
before making. Nothing here says it will work in an animal, and nothing here
is a substitute for the assay.

## Check

```questions
[
  {
    "q": "Why does the ADMET Profiler report hERG as unavailable instead of estimating it?",
    "options": ["The calculation is too slow for a web service", "A chemist will act on an invented number", "hERG data cannot be freely licensed", "Regulators forbid computed cardiotoxicity values"],
    "answer": 1,
    "why": "A fabricated prediction is indistinguishable from a real one in a results table and will be used to kill or advance a series. Reporting nothing prompts an experiment instead."
  },
  {
    "q": "Why must PAINS, Brenk and NIH alert counts never be summed?",
    "options": ["They use incompatible SMARTS dialects", "They cover overlapping chemical space", "PAINS flags interference, the others are advisory", "The three sets were built for different species"],
    "answer": 2,
    "why": "A PAINS match is a real warning about assay interference. Brenk and NIH flag groups that are frequently fine, and marketed drugs match them routinely. A total implies they are the same kind of evidence."
  },
  {
    "q": "Aspirin matches a Brenk alert. What is the correct reading?",
    "options": ["Amber: a known drug matching an advisory filter", "Red: the filter has identified a real liability", "Green: Brenk alerts carry no information at all", "Invalid: aspirin should not be run through filters"],
    "answer": 0,
    "why": "Advisory filters catch groups that are often but not always problematic. A compound matching one deserves a look, not rejection, and the fact that approved drugs match is the reason."
  },
  {
    "q": "What does a synthetic accessibility score of 2 actually tell you?",
    "options": ["A synthetic route to it has been published", "It can be made in two synthetic steps", "Its fragments are common in known compounds", "It will be cheap to purchase commercially"],
    "answer": 2,
    "why": "The score counts how often the molecule's fragments appear in a large reference set, with penalties for ring complexity and stereocentres. It is a familiarity statistic, not knowledge of a route."
  },
  {
    "q": "What do all three of these tools have in common in their design?",
    "options": ["They are trained on the same proprietary dataset", "They return a single combined quality score", "They require a three-dimensional conformer", "Each number cites the basis it rests on"],
    "answer": 3,
    "why": "Every figure these tools produce names its published source, and anything that would need a model the project does not have is reported as unavailable rather than guessed."
  }
]
```
