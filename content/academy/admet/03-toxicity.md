---
title: Toxicity and structural alerts
summary: hERG, reactive metabolites, PAINS and the difference between an alert and a finding.
minutes: 10
tool: liabilities
tool_input: Oc1ccccc1O
---

Toxicity is the commonest late-stage failure and the hardest thing to predict
from structure. This unit covers what the cheap alerts can and cannot see.

## The liabilities that end programmes

**hERG.** A potassium channel in cardiac muscle. Block it and you prolong the
QT interval, which can cause a fatal arrhythmia. Several drugs have been
withdrawn for this. hERG has a large, greasy, accommodating pocket, so it binds
a wide range of lipophilic basic amines, which is a very common medicinal
chemistry motif. Predicting hERG binding needs a trained model, and this
platform does not have one, so it does not report a number.

**Reactive metabolites.** Some groups are metabolised into electrophiles that
bind protein or DNA covalently. Anilines, nitroaromatics, furans, thiophenes
and hydrazines are the classic examples. The parent is harmless; what the liver
makes is not.

**Idiosyncratic hepatotoxicity.** Rare, unpredictable, immune-mediated liver
injury. It typically appears only in large trials or after approval, and
essentially nothing predicts it from structure.

**Mitochondrial toxicity.** Lipophilic cations accumulate in mitochondria and
interfere with respiration.

## Structural alerts

Alert sets are lists of substructures associated with trouble. Three show up
constantly, and they do not carry equal weight.

**PAINS** identifies compounds that interfere with *assays*: quinones that
redox-cycle, catechols that oxidise, rhodanines that do several things at once,
aggregators that sequester protein. A PAINS match says distrust this screening
hit until an orthogonal method confirms it. It does not say the compound is
toxic.

**Brenk** is a list of groups the authors advise against in a lead series:
reactive groups, metabolic liabilities, things that complicate chemistry. It is
advisory, and marketed drugs match it routinely. Aspirin matches the phenol
ester alert.

**NIH** flags reactive and otherwise undesirable groups from screening-centre
experience.

This is why a single Brenk match should not make a molecule red. Summing the
three lists as if they meant the same thing would flag much of the
pharmacopoeia and teach people to ignore the panel, which is worse than having
no panel.

## Synthetic accessibility

**SA_Score** runs 1 to 10 and estimates how hard a molecule would be to make,
from how common its fragments are in known chemistry. Not toxicity, but it
belongs in the same panel because it is the other way a proposed molecule turns
out to be useless. A generative model will cheerfully suggest something
scoring 9.

## What a red light means

The honest reading of a structural alert panel:

- **Green**: nothing cheap and structural was flagged. This is not a safety
  claim. The expensive and important risks are invisible to it.
- **Amber**: something is outside the usual range, or an advisory alert fired.
  Look at it and decide.
- **Red**: a PAINS match or a poor tractability measure. Strong reason to
  confirm activity by another method before investing.

None of this replaces an assay. It orders your attention cheaply.

## Check

```questions
[
  {
    "q": "Why does hERG bind such a wide range of compounds?",
    "options": ["It has a small, highly specific pocket", "It has a large, greasy, accommodating pocket that suits lipophilic basic amines, a very common medicinal chemistry motif", "It binds only peptides", "It has no binding site"],
    "answer": 1,
    "why": "The promiscuity of the hERG pocket is exactly why it catches so many programmes."
  },
  {
    "q": "A compound contains a nitroaromatic group. What is the concern?",
    "options": ["It cannot be absorbed", "It may be metabolised into a reactive electrophile that binds protein or DNA covalently", "It will not dissolve", "Its molecular weight is too high"],
    "answer": 1,
    "why": "Nitroaromatics, anilines, furans, thiophenes and hydrazines are classic reactive-metabolite risks. The parent can be harmless."
  },
  {
    "q": "Aspirin triggers a Brenk alert. What is the right conclusion?",
    "options": ["Aspirin is unsafe", "Brenk alerts are advisory and marketed drugs match them routinely, so a single advisory match is not a verdict", "The alert set is broken", "Aspirin should be red-flagged"],
    "answer": 1,
    "why": "Treating one advisory match as a red light would flag much of the pharmacopoeia and train people to ignore the panel."
  },
  {
    "q": "A molecule shows green on the structural alert panel. What does that establish about its safety?",
    "options": ["It is safe", "Very little: nothing cheap and structural fired, while the expensive risks such as idiosyncratic hepatotoxicity are invisible to this kind of analysis", "It has passed preclinical toxicology", "It will not bind hERG"],
    "answer": 1,
    "why": "Green means no cheap structural flag. The failures that actually end programmes late are not visible to substructure matching."
  },
  {
    "q": "Why does SA_Score belong on a liabilities panel even though it is not a toxicity measure?",
    "options": ["It predicts hERG binding", "It is the other common way a proposed molecule turns out useless: nobody can make it", "It is required by regulators", "It correlates with logP"],
    "answer": 1,
    "why": "A compound scoring 9 out of 10 for synthetic difficulty is not a candidate, however good its other numbers look."
  }
]
```
