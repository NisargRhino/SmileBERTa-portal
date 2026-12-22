---
title: Reading a pose
summary: Looking at the contacts rather than the number, and the questions that separate a plausible pose from a decorative one.
minutes: 11
tool: docking
---

The score is one number. The pose is the actual prediction, and it is where
nearly all the information is. Looking at it takes a minute and catches most
of what goes wrong.

## Work through the contacts

For the top pose, ask:

**Are the hydrogen bonds sensible?** A good hydrogen bond is roughly 2.6 to
3.2 Å between heavy atoms, with a donor-hydrogen-acceptor angle not far from
linear. A "hydrogen bond" at 3.6 Å and 110° is a rounding error in a contact
table, not an interaction.

**Is anything charged left unpaired?** A carboxylate or an ammonium buried in
a hydrophobic pocket with nothing to pair with is a large energetic penalty
that most scoring functions underweight. If your top pose does this, be
suspicious of it.

**Are hydrophobic surfaces together?** Aromatic rings and alkyl chains should
be against the greasy parts of the pocket, not pointing into solvent.

**Is the molecule strained?** Look for eclipsed bonds, distorted rings, a
flattened sp³ centre. Docking optimises the interaction score and can pay for
a good contact with an internally strained conformation that would never be
adopted.

**Is it buried?** A pose sitting on the protein surface with half the ligand
in solvent is usually telling you the box was wrong or the ligand does not fit
the real site.

## Compare with what is known

If the structure had a native ligand, overlay your pose on it. Shared targets
have conserved anchor points: the hinge-region hydrogen bonds in a kinase, the
catalytic aspartate in an aspartyl protease, the oxyanion hole in a serine
protease. If a known anchor is not engaged, that is worth explaining before
going further.

## Predicted contacts versus observed contacts

This platform's pharmacophore predictor labels each heavy atom of a molecule
with the interactions it is predicted to make, learned from contacts measured
in crystal structures rather than from docking output.

Putting the two side by side is more informative than either alone. Where the
docked pose forms the contacts the pharmacophore model expects, two
independent methods agree. Where they disagree, one of them is wrong, and
which one is a question worth asking rather than a detail to smooth over.

## The clustering question

Vina returns several poses. Do they agree?

If the top three poses are variations on one binding mode, you have a
consistent prediction. If pose one is in the site, pose two is flipped, and
pose three is in a different groove, you have three guesses, and the score
gap between them is probably too small to choose between.

## Check

```questions
[
  {
    "q": "A contact table lists a hydrogen bond at 3.6 Å with a 110° angle. How should you read it?",
    "options": ["A salt bridge to a charged side chain", "A covalent bond to the residue", "A weak contact generously labelled", "A strong, well-formed hydrogen bond"],
    "answer": 2,
    "why": "A real hydrogen bond is roughly 2.6 to 3.2 Å between heavy atoms with a near-linear angle. The listed geometry is a rounding error in a table. A real hydrogen bond runs roughly 2.6 to 3.2 Å between heavy atoms at a near-linear angle, so 3.6 Å at 110° is a rounding error in a table."
  },
  {
    "q": "Your top pose buries a carboxylate in a hydrophobic pocket with nothing to pair with. What does this suggest?",
    "options": ["Be suspicious: burying a charge is costly", "The ligand needs to be made larger", "Excellent, well-optimised binding geometry", "The receptor is missing a polar hydrogen"],
    "answer": 0,
    "why": "Burying an unpaired charge costs a lot of energy, and fast scoring functions are poor at charging for it. Fast scoring functions tend to underweight that penalty badly."
  },
  {
    "q": "Vina returns poses that occupy three different binding modes with scores within 0.3 kcal/mol. What do you have?",
    "options": ["A successful and fully converged result", "Three guesses with no way to choose between them", "Three equally valid predictions to report", "Proof that the ligand binds at three sites"],
    "answer": 1,
    "why": "Disagreeing modes separated by less than the method's noise mean the prediction has not resolved a binding mode."
  },
  {
    "q": "Why is comparing a docked pose against the pharmacophore predictor's contacts more informative than either alone?",
    "options": ["A reason not to inspect the pose at all", "The pharmacophore model is always right", "A doubling of the reported docking score", "Two independent lines of evidence"],
    "answer": 3,
    "why": "The pharmacophore model is trained on crystal contacts, not docking output, so it is a genuinely separate line of evidence. Agreement is evidence; disagreement locates a question worth asking."
  },
  {
    "q": "What does a top pose sitting on the protein surface with half the ligand in solvent usually indicate?",
    "options": ["A normal and successful docking run", "Unusually strong binding at the surface", "That the ligand is far too rigid to bind", "A misplaced box, or a ligand that cannot fit"],
    "answer": 3,
    "why": "Real binders bury. A surface-perched pose points at the setup before it points at the chemistry."
  }
]
```
