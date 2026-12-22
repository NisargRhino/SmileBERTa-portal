---
title: What binding actually means
summary: Affinity, Kd and IC50, and why a number without its assay conditions is close to meaningless.
minutes: 10
---

"This compound binds the target" is not a yes or no statement. Binding is an
equilibrium: molecules arrive, stay a while, and leave. What varies is how
long they stay and what fraction of the target is occupied at a given
concentration.

## The equilibrium

A ligand L and a protein P form a complex PL:

    P + L  ⇌  PL

At equilibrium, the **dissociation constant** describes the balance:

    Kd = [P][L] / [PL]

Kd has units of concentration. The useful way to read it:

> **Kd is the concentration of ligand at which half the protein is occupied.**

So a lower Kd means tighter binding, because you need less of the compound to
occupy half the target. Typical ranges:

| Kd | Interpretation |
| --- | --- |
| mM (10⁻³ M) | Very weak. Typical of a fragment. |
| µM (10⁻⁶ M) | Weak to moderate. A hit from a screen. |
| nM (10⁻⁹ M) | Strong. Where most drugs live. |
| pM (10⁻¹² M) | Very strong. |

Each step down the table is a thousand-fold tighter.

## Kd, Ki and IC50 are not the same thing

These get used interchangeably and should not be.

- **Kd** is a direct binding measurement, from a method that watches the
  complex form.
- **Ki** is an inhibition constant, derived from how a compound competes with
  something else. It is corrected for the competitor's concentration.
- **IC50** is the concentration that reduces activity by half **under the
  conditions of that particular assay**.

IC50 is the one to be careful with. It depends on substrate concentration, on
incubation time, on the enzyme concentration, on the readout. The same compound
on the same enzyme can give IC50 values several-fold apart in two labs that
both did everything correctly. An IC50 quoted without its assay conditions is
not a property of the molecule.

## Binding free energy

Kd connects to energy:

    ΔG = RT ln(Kd)

At room temperature, roughly every 1.36 kcal/mol of binding free energy
corresponds to a ten-fold change in Kd. That number is worth remembering,
because it tells you how small the energies in play are.

A drug with nanomolar affinity binds with around −12 kcal/mol. A single
hydrogen bond might be worth 1 to 2 kcal/mol. So the difference between a
useful drug and a useless one can be two or three well-placed contacts. This is
why predicting affinity is hard: the whole useful range is a few kcal/mol wide,
and the errors in any estimate are of similar size.

## Residence time

Kd describes equilibrium, not speed. Two compounds with identical Kd can behave
very differently in a patient if one stays bound for seconds and the other for
hours. **Residence time**, the inverse of the off-rate, often predicts in vivo
effect better than affinity does, and almost nothing in computational screening
predicts it well.

## Check

```questions
[
  {
    "q": "A compound has a Kd of 5 nM. What does that mean?",
    "options": ["Half the protein is occupied at 5 nM", "Binding reaches equilibrium in 5 nanoseconds", "The compound is 5% bound at equilibrium", "Five compound molecules bind each protein"],
    "answer": 0,
    "why": "Kd is the concentration at which half the protein is occupied. Lower means tighter. It says nothing about how fast binding happens or how many copies bind."
  },
  {
    "q": "Which measurement is most dependent on the particular assay used?",
    "options": ["Molecular weight", "Kd", "IC50", "Number of rotatable bonds"],
    "answer": 2,
    "why": "IC50 depends on substrate concentration, enzyme concentration, incubation time and readout. Quoted without those conditions it is not a property of the molecule."
  },
  {
    "q": "Roughly how much binding free energy corresponds to a ten-fold improvement in Kd at room temperature?",
    "options": ["13.6 kcal/mol", "136 kcal/mol", "1.36 kcal/mol", "0.1 kcal/mol"],
    "answer": 2,
    "why": "About 1.36 kcal/mol per order of magnitude. The entire useful affinity range is therefore only a few kcal/mol wide, which is why prediction is hard."
  },
  {
    "q": "Two compounds have the same Kd but one has a much longer residence time. What follows?",
    "options": ["They can behave very differently in vivo", "They will behave identically in a patient", "Residence time is another name for Kd", "The longer residence time implies a lower Kd"],
    "answer": 0,
    "why": "Kd describes equilibrium, not kinetics. Residence time often predicts in vivo effect better, and almost nothing in routine computational screening predicts it well."
  }
]
```
