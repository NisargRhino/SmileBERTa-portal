---
title: Finding the pocket and setting the box
summary: Where to put the search box, how big to make it, and why the box is the most common silent error in docking.
minutes: 11
tool: docking
---

Vina does not search the whole protein. It searches a rectangular box you
define. Everything outside the box is invisible to it.

This makes the box the single most consequential parameter in the run, and the
one most often set carelessly.

## Finding the site

**If the structure has a bound ligand**, you already know where the site is.
Centre the box on the ligand's centroid. This is the best case and the reason
holo structures are preferred over apo ones.

**If it does not**, you need pocket detection. Geometric methods roll a probe
sphere over the surface and find enclosed concavities, then rank them by
volume and buriedness. The largest pocket is often but not always the
functional site.

**If you know the catalytic residues** from the literature, centre on them.
A published mechanism beats any algorithm.

## Sizing the box

Two failure modes sit on either side.

**Too small** and the ligand cannot adopt its real pose. Vina will still return
a result, scored and ranked and looking perfectly normal, because a cramped
pose is still a pose. Nothing warns you.

**Too large** and the search space grows faster than the sampling can cover it.
Vina's effort is finite, so spreading it over a bigger volume means less
thorough coverage of the part that matters. You also start collecting poses in
surface grooves that are not the site.

A reasonable starting point: the ligand's longest dimension plus roughly 8 Å of
margin in each direction, which for a typical drug-sized molecule gives a box
around 22 to 25 Å per side. For a fragment, smaller. For a peptide, larger.

## Why the box is a silent error

It is worth being explicit. If your box is wrong, you do not get an error. You
get numbers. They have the right units, they fall in the usual range, they sort
into a ranking, and a table of them looks exactly like a table of correct
results.

The only defences are looking at the top pose in the viewer before trusting any
of it, and redocking validation.

## Practical

Run a redocking validation on **3PTB**, trypsin with benzamidine bound. The
validation tool picks the co-crystallised ligand, rebuilds it from its chemical
definition, docks it back into a box derived from the crystal ligand, and
reports the symmetry-corrected RMSD against the crystal pose.

Benzamidine is small and rigid and its site is deep and charged, so this is a
case docking should handle well. Report the RMSD you get.

If your number is above 2 Å, that is still a result worth recording. Note it
and move on rather than rerunning until it looks better.

## Check

```questions
[
  {
    "q": "You set the search box too small for your ligand. What does Vina do?",
    "options": ["Returns normal-looking poses that are wrong", "Quietly enlarges the box to fit the ligand", "Refuses to run until the box is fixed", "Returns a clear out-of-bounds error"],
    "answer": 0,
    "why": "This is the silent failure. The output has the right units and the usual range and sorts into a ranking that looks fine."
  },
  {
    "q": "Why is an unnecessarily large box also a problem?",
    "options": ["Vina rejects boxes above a hard size limit", "Finite sampling effort covers the site less well", "Large boxes reliably crash the search", "The reported score is divided by box volume"],
    "answer": 1,
    "why": "Sampling is finite. A bigger box means less effort where it matters, plus poses in places that are not the site. A bigger box means less effort where it matters, and surface grooves start producing poses of their own."
  },
  {
    "q": "The structure you are using has a co-crystallised ligand. Where should the box go?",
    "options": ["At the protein's overall centre of mass", "Centred on the bound ligand's centroid", "At the N-terminus of the chain", "Around the whole protein surface"],
    "answer": 1,
    "why": "The bound ligand marks the site directly. This is why holo structures are preferred over apo ones."
  },
  {
    "kind": "practical",
    "q": "Run a redocking validation on 3PTB and report the symmetry-corrected heavy-atom RMSD in ångström, to one decimal place.",
    "answer": 1.0,
    "tolerance": 1.0,
    "unit": "Å",
    "tool": "docking",
    "why": "Benzamidine in trypsin is a deep, charged, rigid case and normally redocks well under 2 Å. Anything in that band confirms the setup is reliable for this system. A higher value is still a real result; record it rather than rerunning until it passes."
  }
]
```
