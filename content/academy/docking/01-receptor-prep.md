---
title: Preparing the receptor
summary: What to strip out of a PDB file, what to keep, and why protonation is the step people skip.
minutes: 12
tool: studio
tool_input: 3PTB
---

A crystal structure is not a docking input. It is a model fitted to density,
containing things your docking run should not see and missing things it needs.

## What is in a PDB file

Open any structure and you will typically find the protein chain or chains,
water molecules, the bound ligand if there is one, ions, buffer components,
cryoprotectants such as glycerol, and often more than one copy of the whole
complex in the asymmetric unit.

Almost none of that belongs in the receptor file.

## What to remove

**The bound ligand.** Obviously, if you are docking into its site. Less
obviously, check for a second ligand elsewhere.

**Waters**, in most workflows. This is the uncomfortable one. Some waters are
structural: buried, making several hydrogen bonds, effectively part of the
pocket, and removing them changes the shape of the site. Standard docking
treats the receptor as dry, so you lose them. If a water is making two or more
hydrogen bonds and is buried, consider keeping it and accept that your setup is
now non-standard.

**Buffer and cryoprotectant.** Glycerol, PEG, sulfate, acetate. These are
crystallisation artefacts.

**Extra chains**, unless the pocket sits at an interface between two of them,
in which case you need both.

## What to keep

**Catalytic ions.** Zinc in a metalloprotease, magnesium in a kinase. The
pocket does not work without them, and removing a zinc from a zinc protease
produces a pocket that will happily accept the wrong thing.

**Cofactors** that are part of the site: heme, NAD, FAD.

## Missing atoms and missing residues

Crystal structures routinely have gaps. A flexible loop that was not resolved
appears as missing residues; side chains with poor density appear truncated.

If a gap is far from your pocket, ignore it. If it is at the pocket, you have a
problem: docking into a site with a missing loop means docking into a pocket
that is open where the real one is closed. Either find a better structure or
model the loop and say in your methods that you did.

## Protonation

This is the step most often skipped and it changes results.

PDB files generally contain no hydrogens. Hydrogen positions have to be added,
and where they go depends on pH and on local environment. The ones that matter:

- **Histidine** has a pKa near 6, so at physiological pH it can be neutral on
  either nitrogen, or positively charged. Three possibilities, different
  hydrogen-bonding behaviour.
- **Aspartate and glutamate** are normally deprotonated and negative, but can
  be protonated in a buried hydrophobic pocket.
- **Lysine and arginine** are normally positive.

Getting a pocket histidine wrong flips a hydrogen bond donor into an acceptor,
which can invert the ranking of your compounds.

Open Babel, which this platform uses for receptor preparation, adds hydrogens
at a specified pH. That is a reasonable default and not a substitute for
looking at the pocket residues yourself.

## Check

```questions
[
  {
    "q": "You are docking into a zinc metalloprotease. What should you do with the catalytic zinc?",
    "options": ["Remove it along with the other heteroatoms", "Keep it; the pocket does not function without it", "Replace it with a water molecule", "Dock twice, once with and once without, and average"],
    "answer": 1,
    "why": "Catalytic ions are part of the site. Removing the zinc gives a pocket that will accept things the real one would not."
  },
  {
    "q": "A buried water in the pocket makes three hydrogen bonds to the protein. What is the honest way to handle it?",
    "options": ["Always delete it, since docking assumes a dry receptor", "Consider keeping it as part of the receptor, and note that the setup is non-standard", "Convert it to a sodium ion", "Delete the residues it binds to"],
    "answer": 1,
    "why": "Some waters are structurally part of the pocket. Keeping one is defensible; doing so silently is not."
  },
  {
    "q": "Why does histidine protonation matter so much in a binding site?",
    "options": ["Histidine is the largest residue", "Its pKa is near physiological pH, so it can be neutral on either nitrogen or positively charged, which changes whether it donates or accepts a hydrogen bond", "Histidine cannot be resolved by crystallography", "Histidine always carries a negative charge"],
    "answer": 1,
    "why": "Getting it wrong flips a donor into an acceptor and can invert the ranking of your compounds."
  },
  {
    "q": "A crystal structure has an unresolved loop directly beside your pocket. What follows?",
    "options": ["Nothing; missing residues are ignored by docking", "The pocket is open where the real one may be closed, so either find a better structure or model the loop and say so", "The structure is fraudulent", "Docking will automatically rebuild it"],
    "answer": 1,
    "why": "A missing loop at the pocket changes the pocket's shape. Docking will not tell you; it will just give you a confident wrong answer."
  }
]
```
