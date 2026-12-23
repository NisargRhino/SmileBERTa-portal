---
title: How a drug actually happens
summary: The path from a disease to an approved medicine, how long each stage takes, and where the failures are concentrated.
minutes: 11
---

Before any of the computation makes sense, it helps to know where in a very
long process it sits.

A drug begins with a **disease** and a guess about a **target**: some protein
whose behaviour, if changed, would make the disease better. That guess is the
single highest-stakes decision in the whole project, and it is made with the
least information.

## The stages

**Target identification and validation.** Someone proposes that a protein
matters. The evidence might be human genetics, a mouse knockout, expression
data, or a drug that already works through it. This takes a few years and
most of the field's failures trace back here.

**Hit finding.** Find molecules that bind the target at all. Historically
this meant screening hundreds of thousands of compounds physically. Virtual
screening, docking and fragment methods are attempts to narrow that down
before anyone pipettes anything. A hit might bind at micromolar
concentrations, which is weak.

**Hit to lead.** Take the hits that look tractable and make them better:
more potent, more selective, less toxic. This is medicinal chemistry, and it
is where matched pairs, scaffolds and ADMET profiling actually get used. One
to two years.

**Lead optimisation.** Push a promising series to a single compound good
enough to give to a person. Potency is usually the easy part by now;
absorption, half-life and safety are what kill compounds. Two to three years.

**Preclinical.** Safety testing in animals, formulation, scale-up of the
synthesis. One to two years.

**Clinical trials.** Phase I asks whether it is safe in a small number of
healthy volunteers. Phase II asks whether it does anything in a few hundred
patients. Phase III asks whether it does enough, against the current standard
of care, in thousands. Six to eight years.

**Review and approval.** A regulator reads everything. One to two years.

## The arithmetic

Add it up and a new medicine is a ten to fifteen year project. Published
estimates of the cost per approved drug range from several hundred million to
well over two billion dollars, and the spread is mostly a disagreement about
how to count the failures and the cost of capital.

The failures are the important part. Of compounds that enter phase I, roughly
one in ten reaches approval. The attrition is not evenly spread: phase II is
the graveyard, because that is where a compound first has to show it helps
patients rather than merely being safe and hitting its target.

And the most common reason for phase II failure is not chemistry. It is that
**the target was wrong**: the protein was successfully drugged and the
patients did not get better. That is why target validation is worth more
attention than it usually gets, and why this platform has a tool for it.

## Where computation sits

Everything on this site operates in the first third of that picture, between
target validation and lead optimisation. Nothing here predicts whether a
compound will work in a human being, and nothing can.

That is worth saying plainly because the numbers these tools produce look
precise. A docking score is a number with decimal places; it is not a
measurement, and the correlation between docking scores and real binding
affinity is weak enough that the ranking matters far more than the value.

The useful framing: computation is for **deciding what to make and test
next**, when there are more candidate molecules than there is capacity to
make them. It is a way of spending experimental effort more wisely, not a
replacement for it.

## Check

```questions
[
  {
    "q": "At which clinical stage do the largest share of compounds fail?",
    "options": ["Phase II", "Phase I", "Regulatory review", "Phase III"],
    "answer": 0,
    "why": "Phase I mostly tests safety in healthy volunteers and most compounds pass it. Phase II is the first time a compound must show it actually helps patients, and that is where most fail."
  },
  {
    "q": "What is the most common underlying reason a compound fails in phase II?",
    "options": ["It was too expensive to manufacture", "The patent had already expired", "The chosen target was not the right one", "It could not be formulated as a tablet"],
    "answer": 2,
    "why": "Compounds frequently hit their target exactly as designed and patients still do not improve, which means the hypothesis linking that protein to the disease was wrong. This is why target validation deserves more weight than it usually gets."
  },
  {
    "q": "Roughly what fraction of compounds entering phase I eventually reach approval?",
    "options": ["About one in two", "About one in ten", "About one in a hundred", "About nine in ten"],
    "answer": 1,
    "why": "Roughly one in ten, though the figure varies considerably by disease area. Oncology runs worse than average and infectious disease better."
  },
  {
    "q": "What is the honest role of a docking score in this process?",
    "options": ["It measures how tightly a compound binds", "It predicts clinical efficacy in patients", "It replaces the need for physical screening", "It ranks candidates for what to make next"],
    "answer": 3,
    "why": "Docking scores correlate weakly with measured affinity, so the absolute value means little. Their real use is ordering a list of candidates when you can only make a few of them."
  },
  {
    "q": "Which stage typically takes the longest in calendar time?",
    "options": ["Preclinical safety testing", "Lead optimisation", "Clinical trials", "Hit finding"],
    "answer": 2,
    "why": "Phase I through phase III together usually run six to eight years, longer than any other single stage, because each phase needs patients recruited, dosed and followed."
  }
]
```
