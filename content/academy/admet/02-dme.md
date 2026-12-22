---
title: Distribution, metabolism and excretion
summary: Where a drug goes after absorption, what the liver does to it, and why half-life is not a structural property.
minutes: 11
---

Absorption gets the drug into the blood. Three more processes decide how much
reaches the target and for how long.

## Distribution

Once in circulation, a drug partitions between plasma, tissue and fat.

**Plasma protein binding** matters more than it sounds. Most drugs bind serum
albumin reversibly, and only the **unbound fraction** is free to act. A
compound that is 99% bound has 1% available; one that is 99.9% bound has a
tenth of that. Highly lipophilic compounds tend to bind heavily, which is
another cost of high logP.

**Volume of distribution** describes how widely a drug spreads. A low value
means it stays in plasma; a high value means it is concentrated in tissue.

**Tissue barriers** restrict access. The blood-brain barrier is the strictest
and is why CNS programmes are harder than peripheral ones.

## Metabolism

The liver treats a drug as a foreign chemical and tries to make it easier to
excrete. This happens in two phases.

**Phase I** adds or exposes a reactive group, usually by oxidation. The
**cytochrome P450** family does most of this, with CYP3A4 alone handling
roughly half of marketed drugs.

**Phase II** attaches a large polar group such as glucuronic acid or sulfate,
making the molecule water-soluble enough to be excreted.

Three consequences matter:

**First-pass metabolism.** An oral drug passes through the liver before
reaching the rest of the body. A compound metabolised efficiently can be
largely destroyed before it ever circulates, which is why some drugs cannot be
given orally at all.

**Drug-drug interactions.** If one drug inhibits a CYP enzyme, everything else
cleared by that enzyme accumulates. This is why grapefruit juice, a CYP3A4
inhibitor, carries warnings on many prescriptions.

**Active and toxic metabolites.** Metabolism does not always inactivate.
Codeine is metabolised to morphine, which does the work. Paracetamol is
metabolised to NAPQI, which destroys the liver in overdose. The parent
compound's own properties do not tell you this.

## Excretion

Mostly renal, via urine, with biliary excretion into faeces as the other main
route. Small polar molecules are filtered efficiently; large or highly
protein-bound ones are not.

**Half-life** combines clearance and volume of distribution and is what
determines dosing frequency.

## Why this course does not give you CYP predictions

Predicting CYP inhibition, metabolic stability or half-life requires a model
trained on measured data for those endpoints. Those are real, trainable tasks,
and this platform does not have trained models for them.

So it reports them as **unavailable** rather than estimating them. That is a
deliberate choice. A plausible-looking number with no basis is worse than a
blank, because a blank prompts you to go and find the real answer and a number
does not.

Where a value is given on the ADMET page, it is computed from a published
method with a citation. Where it is not, the page says so.

## Check

```questions
[
  {
    "q": "A drug is 99.5% bound to plasma protein. What follows?",
    "options": ["It is very potent", "Only 0.5% is free to act, so the unbound fraction drives the effect", "It cannot be absorbed", "It will have a short half-life"],
    "answer": 1,
    "why": "Only the unbound fraction is available to the target. Heavy binding is another cost of high lipophilicity."
  },
  {
    "q": "Which enzyme family performs most Phase I drug metabolism?",
    "options": ["Cytochrome P450", "DNA polymerase", "Carbonic anhydrase", "ATP synthase"],
    "answer": 0,
    "why": "CYP enzymes do most Phase I oxidation, with CYP3A4 alone handling roughly half of marketed drugs."
  },
  {
    "q": "Why can a drug with good absorption still fail when given orally?",
    "options": ["Oral drugs are never absorbed", "First-pass metabolism can destroy most of it in the liver before it reaches the circulation", "The stomach has no blood supply", "Oral dosing cannot exceed 1 mg"],
    "answer": 1,
    "why": "Everything absorbed from the gut passes through the liver first. Efficient metabolism there can leave very little circulating."
  },
  {
    "q": "Paracetamol in overdose damages the liver through NAPQI. What general point does this make?",
    "options": ["All metabolites are toxic", "Metabolism does not always inactivate a drug, and the parent compound's properties do not reveal what its metabolites do", "Paracetamol is not metabolised", "Phase II metabolism creates toxins"],
    "answer": 1,
    "why": "Metabolites can be active, as with codeine to morphine, or toxic, as with NAPQI. Structure-only prediction of the parent says nothing about either."
  },
  {
    "q": "Why does this platform report CYP inhibition as unavailable rather than estimating it?",
    "options": ["CYP inhibition does not matter", "Those endpoints need a model trained on measured data, and a plausible number with no basis is worse than a blank because it stops you looking for the real answer", "The calculation is too slow", "It is a paid feature"],
    "answer": 1,
    "why": "A blank prompts you to find the real answer. A fabricated decimal does not, and looks authoritative while being meaningless."
  }
]
```
