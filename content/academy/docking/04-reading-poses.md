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
    "options": ["A strong hydrogen bond", "A weak or nonexistent interaction being generously labelled", "A covalent bond", "A salt bridge"],
    "answer": 1,
    "why": "A real hydrogen bond is roughly 2.6 to 3.2 Å between heavy atoms with a near-linear angle. The listed geometry is a rounding error in a table."
  },
  {
    "q": "Your top pose buries a carboxylate in a hydrophobic pocket with nothing to pair with. What does this suggest?",
    "options": ["Excellent binding", "Be suspicious: desolvating a charge with no compensating interaction is a large penalty that scoring functions tend to underweight", "The receptor is missing a hydrogen", "The ligand should be larger"],
    "answer": 1,
    "why": "Burying an unpaired charge costs a lot of energy, and fast scoring functions are poor at charging for it."
  },
  {
    "q": "Vina returns poses that occupy three different binding modes with scores within 0.3 kcal/mol. What do you have?",
    "options": ["Three equally valid predictions to report", "Three guesses with no reliable way to choose between them, which is itself the finding", "A proof the ligand binds at three sites", "A successful converged result"],
    "answer": 1,
    "why": "Disagreeing modes separated by less than the method's noise mean the prediction has not resolved a binding mode."
  },
  {
    "q": "Why is comparing a docked pose against the pharmacophore predictor's contacts more informative than either alone?",
    "options": ["The pharmacophore model is always right", "They are independent: agreement is evidence, and disagreement locates a question worth asking", "It doubles the docking score", "It removes the need to look at the pose"],
    "answer": 1,
    "why": "The pharmacophore model is trained on crystal contacts, not docking output, so it is a genuinely separate line of evidence."
  },
  {
    "q": "What does a top pose sitting on the protein surface with half the ligand in solvent usually indicate?",
    "options": ["Unusually strong binding", "A wrongly placed box, or a ligand that does not fit the real site", "That the ligand is too rigid", "A successful run"],
    "answer": 1,
    "why": "Real binders bury. A surface-perched pose points at the setup before it points at the chemistry."
  }
]
```
