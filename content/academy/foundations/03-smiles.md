---
title: SMILES and the other structure formats
summary: How to read and write a SMILES string, and when you need a format that carries 3D coordinates instead.
minutes: 11
tool: prep
tool_input: CC(=O)Oc1ccccc1C(=O)O
---

A molecule has to be written down before a computer can do anything with it.
Several formats exist, and picking the wrong one quietly loses information.

## SMILES

**SMILES** writes a molecule as a line of text. The rules are small enough to
learn in one sitting.

**Atoms** are their element symbols. Carbon, nitrogen, oxygen are `C`, `N`,
`O`. Hydrogens on organic atoms are implied, so `CCO` is ethanol: two carbons
and an oxygen, with the hydrogens filled in to satisfy valence.

**Bonds** are implicit single bonds unless stated. `=` is double, `#` is
triple. So `CC` is ethane, `C=C` is ethene, `C#C` is ethyne.

**Branches** go in round brackets. `CC(=O)O` is acetic acid: a carbon, then a
carbon carrying a double-bonded oxygen as a branch, then an oxygen.

**Rings** open and close with matching digits. `C1CCCCC1` is cyclohexane: the
`1` marks where the ring closes.

**Aromatic rings** use lower-case atoms. `c1ccccc1` is benzene. Writing it as
`C1=CC=CC=C1` means the same molecule, but the lower-case form says explicitly
that the ring is aromatic.

Put together, aspirin is:

    CC(=O)Oc1ccccc1C(=O)O

Read left to right: a methyl carbon, a carbonyl carbon with its double-bonded
oxygen, an ester oxygen, an aromatic ring, and a carboxylic acid hanging off
the ring.

## Canonical SMILES

One molecule can be written many valid ways. `OCC` and `CCO` are both ethanol.
A **canonical** SMILES is the one a given toolkit picks deterministically, so
two identical molecules produce identical strings and can be compared as text.

The catch: canonical form is canonical **within one toolkit**. RDKit and
OpenEye can disagree. If you are deduplicating a library, canonicalise
everything with the same software.

## InChI and InChIKey

**InChI** is a standardised identifier designed so that any correct
implementation produces the same string. **InChIKey** is a fixed-length hash of
it, which is what you use as a database key or to search the web for a
compound.

InChIKeys look like `BSYNRYMUTXBXSQ-UHFFFAOYSA-N`. The first block encodes the
skeleton, the second the stereochemistry and isotopes, the last the charge.

## What SMILES does not carry

A SMILES string has no 3D coordinates. It describes what is bonded to what, and
stereochemistry if you write it in, but not the shape the molecule actually
adopts. Docking, shape comparison and anything involving a protein needs real
coordinates.

For those you need:

- **MOL / SDF** — atoms with x, y, z coordinates and a bond block. SDF holds
  many molecules in one file and is the standard way to pass a set around.
- **PDB** — the format crystal structures come in. Built for proteins. It
  records atoms, residues and chains, and handles small molecules clumsily.
- **PDBQT** — what AutoDock Vina wants: a PDB variant carrying partial charges
  and which bonds are allowed to rotate.
- **XYZ** — just elements and coordinates. No bonds at all.

Going from SMILES to 3D means **generating** a conformer, not looking one up.
The coordinates are a plausible guess at a low-energy shape, and a molecule
with several rotatable bonds has many such shapes.

## Try it

The Structure Prep tool below is loaded with aspirin. Convert it to each
format and watch what appears and disappears: the InChIKey has no coordinates,
the XYZ block has no bonds, and the PDB block has both but no aromaticity.

## Check

```questions
[
  {
    "q": "What does the SMILES string `c1ccccc1` represent?",
    "options": ["Cyclohexane", "Benzene, written as an aromatic ring", "A chain of six carbons", "An invalid string"],
    "answer": 1,
    "why": "Lower-case atoms mean aromatic. Cyclohexane, which is not aromatic, is C1CCCCC1."
  },
  {
    "q": "Why can the same molecule have two different canonical SMILES strings?",
    "options": ["Canonical SMILES are random", "Canonicalisation is deterministic within one toolkit, but different toolkits can choose differently", "SMILES cannot represent most molecules", "Only charged molecules have canonical forms"],
    "answer": 1,
    "why": "Canonical means reproducible within one implementation. Deduplicate a library with a single toolkit throughout."
  },
  {
    "q": "You need to dock a compound you have only as a SMILES string. What is missing?",
    "options": ["Nothing, SMILES is enough", "3D coordinates, which must be generated rather than read from the string", "The molecular formula", "The element symbols"],
    "answer": 1,
    "why": "SMILES records connectivity and stereochemistry but no coordinates. A conformer has to be generated, and it is a plausible guess rather than a measurement."
  },
  {
    "q": "Which format carries coordinates but no bond information at all?",
    "options": ["SDF", "PDBQT", "XYZ", "InChI"],
    "answer": 2,
    "why": "XYZ is elements and coordinates only. Bonds have to be inferred from distances if you need them."
  },
  {
    "q": "What is an InChIKey most useful for?",
    "options": ["Storing 3D coordinates", "As a fixed-length database key or search term that is the same across correct implementations", "Recording assay conditions", "Describing a binding pocket"],
    "answer": 1,
    "why": "InChI is standardised across implementations and the InChIKey hashes it to a fixed length, which makes it a good key and a good thing to paste into a search engine."
  }
]
```
