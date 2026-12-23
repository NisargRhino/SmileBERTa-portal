---
title: Knowing your target
summary: Structures, domains and pockets. Which experimental structure to use, what region you are actually targeting, and where the binding site is.
minutes: 12
tool: structures
---

Before docking anything you need a structure, a view of which part of the
protein you are aiming at, and a box to aim into. Three tools, in that order.

## Which structure

**Structure Finder** lists every experimental PDB entry mapped to a UniProt
accession, sorted by resolution, with the ligands bound in each.

Two things to take from it. First, if an experimental structure exists,
docking into a predicted model instead is a self-inflicted wound. Second,
**a structure with a drug-like ligand already bound is the best starting
point there is**: the pocket is in a conformation known to accommodate
something, and the crystal ligand defines the box.

The tool distinguishes real ligands from buffers, ions and glycosylation
sugars. That distinction is not cosmetic: a structure whose only "ligand" is
an N-acetylglucosamine at a glycosylation site is an apo structure, and
treating it as ligand-bound points you at an empty pocket.

Resolution sorts the list but does not decide the question. A 1.8 angstrom
structure of the wrong conformational state is worse than a 2.5 angstrom
structure of the right one, and nothing in the file tells you which you have.
That judgement needs the biology.

## Which part of the protein

**Protein Domains** returns InterPro's domain and family annotation with
residue boundaries.

A protein is not one thing. EGFR is an extracellular ligand-binding region, a
transmembrane helix and a kinase domain. A small molecule targets one of
those. This is also why a sequence identity figure is meaningless without a
region attached: "82% identical to ERBB2" is a statement about the kinase
domains, and the full-length proteins are far less alike.

## Where the pocket is

**Pocket Finder** runs fpocket's alpha-sphere detection and ranks cavities by
druggability, returning a centre, a box and the lining residues for each.

Three cautions. The largest pocket is frequently not the active site; an
enzyme's catalytic site is often second or third by volume behind a surface
groove. A high-scoring cavity in a crystal structure can be a lattice contact
or where a cryoprotectant sat. And druggability describes the **shape and
chemistry of the cavity**, not whether the protein matters in disease, which
is the Target Validation question and a completely separate one.

The lining residues are returned precisely so you can check the answer against
what you expect to see.

## Preparing it

**Structure Prep** handles the mechanical work: stripping waters and
crystallisation additives, choosing an alternate location, adding hydrogens,
and writing out the formats docking needs.

The decisions here are not neutral. Which waters you keep can change a result,
because a conserved water bridging ligand and protein is part of the binding
site. Removing all of them is a choice, and usually the right default, but it
is a choice.

## Check

```questions
[
  {
    "q": "Why is a structure with a bound drug-like ligand the best docking starting point?",
    "options": ["Crystallographers refine those structures more carefully", "The pocket is in a conformation known to bind something", "Bound ligands improve the resolution of the data", "It guarantees the protein is in its active state"],
    "answer": 1,
    "why": "An apo pocket may be collapsed or in a conformation that accommodates nothing. A bound ligand proves the pocket can open to that shape, and it also defines where to put the box."
  },
  {
    "q": "Why does a structure whose only ligand is NAG count as apo?",
    "options": ["NAG is a crystallisation additive", "NAG binds too weakly to be modelled", "NAG marks a glycosylation site, not a pocket", "NAG is always modelled at partial occupancy"],
    "answer": 2,
    "why": "N-acetylglucosamine is part of the protein's own carbohydrate modification on the surface. It says nothing about a binding pocket, and treating it as a ligand points you at empty space."
  },
  {
    "q": "What does a high fpocket druggability score tell you?",
    "options": ["The protein is implicated in a disease", "A compound exists that binds there", "The cavity suits a small molecule", "The pocket is the protein's catalytic site"],
    "answer": 2,
    "why": "It is a model over cavity geometry and chemistry. Whether the target matters is the Target Validation question, and whether this particular cavity is the active site needs checking against the lining residues."
  },
  {
    "q": "Why is '82% identical to ERBB2' incomplete without naming a region?",
    "options": ["Identity is only defined over aligned residues", "Different alignment tools give different figures", "Identity below 90% is not considered meaningful", "The figure usually covers one domain, not the protein"],
    "answer": 3,
    "why": "Such figures almost always refer to a conserved domain such as a kinase domain. The full-length proteins, including their very different extracellular regions, are far less similar."
  },
  {
    "q": "Why is removing all crystallographic waters a decision rather than a default?",
    "options": ["Some waters bridge the ligand and the protein", "Waters carry partial charges used by the scoring function", "The PDB format requires waters to be retained", "Docking programs cannot run without solvent"],
    "answer": 0,
    "why": "A conserved water that mediates a hydrogen bond between ligand and protein is effectively part of the binding site, and deleting it changes the answer. Stripping waters is usually right, but not automatically."
  }
]
```
