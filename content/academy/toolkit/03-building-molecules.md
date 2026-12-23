---
title: Building and modifying molecules
summary: Drawing, linking, enumerating reactions, swapping groups and generating conformers. Five tools for making the next compound.
minutes: 12
tool: reactions
---

Once you know what you are aiming at, the question becomes what to make. Five
tools cover that, from drawing a structure by hand to enumerating a series.

## Drawing and viewing

**Molecule Builder** builds a molecule in 3D and minimises it with MMFF94 or
UFF, with the optimisation animated so you can watch strain come out.

**Structure Studio** displays proteins and complexes: chains, surfaces,
pockets, cartoon and stick representations.

## Making something new

**Fragment Linking** joins two fragments through an amine or ester bridge and
filters the products against Lipinski and QED. It is the simplest kind of
growing: take two pieces known to bind and connect them.

The limit is that a linker is not neutral. Two fragments that each bind well
may bind far worse when tethered, because the linker holds them at a geometry
neither wanted. Linking is a hypothesis to test, not a synthesis.

**Reaction Enumerator** applies real transformations: amide couplings, Suzuki
couplings, reductive aminations, sulfonamide formation, ester hydrolysis,
nitro reduction, or your own reaction SMARTS. This is how an analogue series
gets built when you have a set of acids and a set of amines.

It enumerates; it does not plan. It says what the transformation would give
from those starting materials. It does not say the reaction works on your
substrate, what the yield is, or whether the product is stable.

**Bioisostere Finder** matches the groups in your molecule against a cited
table of replacements and gives the reasoning behind each: why a tetrazole
replaces a carboxylic acid, why a difluoromethylene replaces an ether.

It is a table, not a model, and deliberately so. Nothing is suggested for a
group you do not have, and every suggestion carries the paper it comes from.
Whether a swap keeps the activity is an experiment; Matched Molecular Pairs
is where you see what a swap actually did in a real dataset.

## Getting to three dimensions

**Conformer Generator** produces conformers with ETKDG and ranks them by
energy.

The honest framing: the bioactive conformation is frequently not the lowest
energy one. A ligand pays a strain penalty to adopt the shape the pocket
wants, and a few kcal/mol of strain is normal. Generating conformers gives you
a set to dock, not an answer about which one binds.

Flexible molecules need more conformers, and the number required grows
sharply with rotatable bonds. A compound with ten rotatable bonds is not well
represented by ten conformers.

## Check

```questions
[
  {
    "q": "Why might two fragments that each bind well bind poorly when linked?",
    "options": ["Linking always increases molecular weight too far", "Fragment binding is never additive in principle", "The linker imposes a geometry neither fragment wants", "Linked compounds cannot be crystallised"],
    "answer": 2,
    "why": "Each fragment has a preferred position and orientation. A rigid or badly placed linker holds them somewhere neither binds well, so the combined affinity can be worse than either alone."
  },
  {
    "q": "What does the Reaction Enumerator deliberately not tell you?",
    "options": ["Whether the reaction works on your substrate", "The molecular formula of the product", "Which atoms the transformation changes", "The polar surface area of the product"],
    "answer": 0,
    "why": "It applies a pattern and reports the product. Feasibility, yield and stability are chemistry it cannot see from a SMARTS string."
  },
  {
    "q": "Why is the lowest-energy conformer often not the bioactive one?",
    "options": ["Force fields systematically misrank conformers", "Crystal structures distort the ligand geometry", "Energy minimisation ignores stereochemistry", "Ligands pay strain to fit the pocket's shape"],
    "answer": 3,
    "why": "Binding is a trade: the ligand gives up some internal comfort to gain contacts with the protein. A few kcal/mol of strain in the bound conformer is entirely normal."
  },
  {
    "q": "Why is the Bioisostere Finder a curated table rather than a model?",
    "options": ["Models cannot represent functional groups", "Each suggestion carries reasoning and a citation", "Tables are faster to evaluate at scale", "No training data exists for isosteres"],
    "answer": 1,
    "why": "A long auto-generated list of replacements with no reasoning attached is how a design tool starts producing confident nonsense. A short cited table can be checked by the reader."
  },
  {
    "q": "A compound has ten rotatable bonds. What follows for conformer generation?",
    "options": ["ETKDG cannot handle that flexibility", "Only the global minimum need be considered", "Ten conformers will not represent it well", "Conformers should be generated without hydrogens"],
    "answer": 2,
    "why": "The accessible conformational space grows sharply with rotatable bonds, so a handful of conformers samples a vanishing fraction of it. Flexible molecules need far more."
  }
]
```
