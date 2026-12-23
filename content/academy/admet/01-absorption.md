---
title: Absorption and the properties that drive it
summary: LogP, TPSA, solubility and permeability, and why the oral route is the one all the rules were built for.
minutes: 11
tool: admet
tool_input: CC(C)Cc1ccc(cc1)C(C)C(=O)O
---

**Absorption** is getting from where the drug was administered into the
bloodstream. For an oral drug that means surviving the stomach, dissolving in
the gut, and crossing the intestinal wall.

Two properties fight each other throughout.

## LogP and the lipophilicity balance

**LogP** is the partition coefficient between octanol and water: how much a
molecule prefers oil to water, on a log scale. **cLogP** is the calculated
estimate, which is what structure-only tools report.

- Too low (below about 0) and the molecule will not cross a membrane. Membranes
  are oily; a very polar molecule has no reason to enter one.
- Too high (above about 5) and it dissolves poorly in water, binds plasma
  protein indiscriminately, and tends toward metabolic and toxicity problems.

Most oral drugs sit between 1 and 3. **LogD** is the same quantity at a stated
pH, accounting for ionisation, and is the more relevant number for an
ionisable compound at pH 7.4.

## Polar surface area

**TPSA** sums the surface contributed by nitrogen and oxygen atoms and their
hydrogens. It is a fast proxy for how much hydrogen bonding a molecule must
give up to enter a membrane.

The thresholds in common use:

- **TPSA < 140 Å²** for oral absorption
- **TPSA < 90 Å²** to have a chance of crossing the blood-brain barrier

A CNS drug therefore has a much tighter budget than a peripheral one, which is
why CNS programmes are harder.

## Solubility

A drug that does not dissolve cannot be absorbed, however well it would
permeate. Solubility and permeability pull in opposite directions: the greasy
molecule that crosses membranes easily is the one that will not dissolve.

**ESOL** estimates aqueous solubility from logP, molecular weight, rotatable
bonds and aromatic proportion. It is a regression fitted to measured data, so
it is a real estimate with a known error band, not a guess.

## The BOILED-Egg

A compact way of showing both at once: plot TPSA against cLogP and mark two
regions drawn from measured data. The white region predicts gastrointestinal
absorption; the yolk predicts blood-brain barrier penetration. A point in the
yolk is inside the white region too.

It is a two-property model, which is its strength and its weakness. It is
honest about using two numbers, and it cannot know anything that those two
numbers do not capture.

## What this all misses

**Active transport.** Many drugs cross membranes on transporter proteins
rather than by passive diffusion, which puts them outside every rule above.
Levodopa is absorbed by an amino-acid transporter and would fail a naive
permeability prediction.

**Efflux.** P-glycoprotein actively pumps compounds back out of cells and out
of the brain. A molecule can have perfect passive permeability and still fail
to reach the CNS because it is a P-gp substrate.

**Formulation.** Particle size, salt form, excipients and food effects can move
absorption several-fold, and none of it is in the structure.

So these properties bound the problem rather than solve it. They tell you when
absorption is likely to be hard, which is genuinely useful, and they cannot
tell you it will be fine.

## Check

```questions
[
  {
    "q": "A compound has cLogP of 6.5. What problems does that suggest?",
    "options": ["Poor solubility and indiscriminate binding", "It will not cross any cell membrane", "It cannot be synthesised at scale", "It will be excreted too slowly to work"],
    "answer": 0,
    "why": "Very high lipophilicity causes solubility and promiscuity problems. Most oral drugs sit between 1 and 3. Very high lipophilicity also tends toward metabolic and toxicity trouble."
  },
  {
    "q": "What TPSA threshold is usually quoted for a chance of crossing the blood-brain barrier?",
    "options": ["Above 140 Å²", "Below 90 Å²", "Below 250 Å²", "Below 140 Å²"],
    "answer": 1,
    "why": "Oral absorption uses the looser 140 Å² threshold; the blood-brain barrier needs under about 90 Å², which is why CNS programmes are harder."
  },
  {
    "q": "Why do solubility and permeability tend to pull against each other?",
    "options": ["They are measured in different units", "Permeability needs a charge, solubility forbids it", "The greasy molecule that permeates dissolves poorly", "They do not: improving one improves the other"],
    "answer": 2,
    "why": "Lipophilicity helps permeation and hurts dissolution. The whole job is finding the balance."
  },
  {
    "q": "Levodopa is absorbed by an amino-acid transporter. What does that illustrate?",
    "options": ["That levodopa is not really a drug", "That its logP must be unusually high", "That its TPSA is calculated incorrectly", "That active transport sidesteps passive rules"],
    "answer": 3,
    "why": "Every rule here models passive diffusion. Transporter substrates break them in both directions, and structure alone does not reveal it."
  },
  {
    "q": "A compound has excellent predicted passive permeability but does not reach the brain. What is a likely explanation the structural filters would miss?",
    "options": ["It is pumped back out by P-glycoprotein", "Its molecular weight is far too low", "TPSA does not apply to this compound", "It has too few rotatable bonds to pass"],
    "answer": 0,
    "why": "Efflux by P-gp is a common reason a compound with good passive properties fails to reach the CNS, and it is not visible in TPSA or logP."
  }
]
```
