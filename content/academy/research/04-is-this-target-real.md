---
title: Is this target real
summary: What counts as evidence that a protein matters in a disease, why text mining inflates well-studied targets, and how to tell the two apart.
minutes: 10
tool: disease-targets
---

The target decision is made early, with the least data, and it determines
whether everything downstream was worth doing. It is worth spending real
effort on.

## Kinds of evidence, in rough order of strength

**Human genetics.** People carrying a variant that reduces the protein's
function have less of the disease, or more of it. This is the strongest
evidence available short of a drug, because it is a natural experiment in
humans, with human biology, over a lifetime. Targets with genetic support are
substantially more likely to survive clinical development.

**An existing drug.** Something already works through this protein in people.
Powerful, and usually means you are entering a crowded field.

**Somatic mutation.** In cancer, the protein is recurrently mutated in a way
that activates it. Strong, with the caveat that a mutation can be a passenger
rather than a driver.

**Animal models.** A knockout mouse shows the expected phenotype. Useful, and
the graveyard is full of compounds that worked beautifully in mice.

**Expression.** The protein is more abundant in diseased tissue. Weak on its
own: lots of things change in diseased tissue, and most are consequences
rather than causes.

**Text mining.** The protein and the disease co-occur in many papers. This is
not causal evidence at all. It measures how much has been written.

## The failure mode this creates

Aggregated target-disease scores combine all of the above. A protein that has
been studied for thirty years accumulates a high score largely because of the
volume of literature about it, independent of whether anyone has shown it
causes anything.

The effect is self-reinforcing: well-studied targets are easy to work on
because reagents, assays and structures exist, so they get studied more, so
they score higher.

This is why the target validation tool here returns the **breakdown by
evidence type** rather than only the overall score, and flags associations
that rest on literature alone. An association scoring 0.7 on text mining and
zero on genetics is a different proposition from one scoring 0.7 on genetics,
and the two are indistinguishable from the headline number.

## Questions worth asking

- Is there a human genetic link, and in which direction?
- Has anyone drugged it, and what happened?
- Is the protein expressed where the disease is, and is it expressed anywhere
  that would make inhibiting it dangerous?
- What else does the drug have to avoid hitting? A kinase target has five
  hundred relatives with similar active sites.
- Has this been tried? A target with terminated trials against it has already
  given you a result.

## Practical

Run the target validation tool on a gene you are interested in, and on one you
expect to be heavily studied, such as TP53. Compare the evidence breakdowns,
not the headline scores.

## Check

```questions
[
  {
    "q": "Which kind of evidence that a target matters is generally the strongest?",
    "options": ["Raised expression in diseased tissue", "Human genetic variants altering the disease", "Co-occurrence in the published literature", "A phenotype in a knockout mouse"],
    "answer": 1,
    "why": "Human genetics is a natural experiment in the right species over a lifetime. Targets with genetic support are notably more likely to survive clinical development."
  },
  {
    "q": "Why is raised expression in diseased tissue weak evidence on its own?",
    "options": ["Expression is difficult to measure reliably", "Most changes are effects rather than causes", "It cannot be measured in human samples", "Expression data are rarely published"],
    "answer": 1,
    "why": "A great many things change in diseased tissue, and most of them are downstream consequences. Expression tells you something is different, not that it is driving anything."
  },
  {
    "q": "Why does the target validation tool show the evidence breakdown and not just the overall score?",
    "options": ["The overall score is computed incorrectly", "Breakdowns are required by the data licence", "Text mining inflates well-studied targets", "Users prefer to see more numbers"],
    "answer": 2,
    "why": "The aggregate mixes causal evidence with literature volume. A score of 0.7 built from genetics and one built from text mining are very different claims and look identical in the headline figure."
  },
  {
    "q": "Why is the popularity of a target self-reinforcing?",
    "options": ["Funding bodies require citation counts", "Popular targets are easier to patent", "Journals reject work on unstudied proteins", "Existing reagents make further study easier"],
    "answer": 3,
    "why": "Antibodies, assays, cell lines and structures already exist for well-studied proteins, so they are cheaper to work on, so more work is done, so they accumulate still more score."
  },
  {
    "q": "A target has three terminated phase II trials against it. What does that tell you?",
    "options": ["The target is not druggable at all", "Someone has already run your experiment", "The compounds were poorly formulated", "The disease has no commercial value"],
    "answer": 1,
    "why": "It is a result, and an expensive one somebody else paid for. It may have failed for reasons specific to those compounds, but it is evidence you should read before repeating it."
  }
]
```
