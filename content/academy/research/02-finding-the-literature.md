---
title: Finding out what is already known
summary: Searching the literature so you do not spend six months rediscovering a published failure, and judging what a search result is worth.
minutes: 10
tool: literature
---

The cheapest experiment is the one someone else already did and wrote up.

The expensive failure mode is specific and common: a project spends months on
an idea that was tried and abandoned, and the abandonment was published
somewhere the team did not look. The point of a literature search is not
scholarship. It is avoiding that.

## Where to look

**PubMed and Europe PMC** index the biomedical literature. Europe PMC is the
one wired into this platform because it needs no key, returns abstracts in the
same response, and indexes **preprints**, which PubMed does not. For a fast
moving target, the current work is frequently a preprint.

**ChEMBL** holds measured activities extracted from medicinal chemistry
papers: this compound against that target, with the assay. When the question
is "what potency has anyone achieved here", ChEMBL answers it faster than
reading.

**ClinicalTrials.gov** records what has been tried in humans. A target with
six terminated phase II trials is telling you something that no amount of
docking will.

**Patents** are where industrial medicinal chemistry often appears first and
sometimes only. They are also the hardest to search well, and this platform
deliberately does not pretend to: a patent search that silently misses art is
worse than none, because freedom-to-operate is exactly where a false negative
costs money.

## Searching so that it works

Start broad and specific at once. Search the target by gene symbol **and** by
protein name **and** by the common aliases, because papers use all three. A
search for "ERBB1" misses most of the EGFR literature.

Search for the failure, not just the success. "EGFR inhibitor resistance"
finds different papers from "EGFR inhibitor". If you are considering an
approach, search for it with words like *limitation*, *failed*, *withdrawn*
and *retracted* attached.

Follow citations in both directions. The paper that matters is often not in
your search results but in the reference list of something that is, or in the
list of papers citing it.

## What a result is worth

The literature tool here ranks by citation count, and that choice is worth
understanding because it is not a quality ranking.

Citation count measures **attention**. An old review accumulates citations
because it is a convenient thing to cite, not because it is right. A
methodological paper gets cited by everyone who used the method, including
everyone who used it badly. And a result can be cited hundreds of times and
still have failed to replicate.

Three things to check on any hit before you rely on it:

- **Is it peer reviewed?** A preprint has had no external check at all. That
  does not make it wrong, and some of the best current work is preprint only,
  but it changes how much weight one paper can carry on its own.
- **How old is it?** In a fast-moving area a five year old result may have
  been superseded.
- **Did anyone replicate it?** A single paper is a hypothesis. Several
  independent groups is a finding.

## Practical

Search this platform's literature tool for a target you know something about.
Look at what comes back at the top, and ask whether the ranking reflects what
is actually most relevant, or just what is most cited.

## Check

```questions
[
  {
    "q": "Why does this platform's literature search use Europe PMC rather than PubMed alone?",
    "options": ["It is the only one with a free interface", "It indexes preprints and returns abstracts", "It excludes any work that is not peer reviewed", "It ranks results by scientific quality"],
    "answer": 1,
    "why": "Europe PMC needs no key, returns the abstract in the same response, and indexes preprints, which PubMed does not. For a fast-moving target the current work is often a preprint."
  },
  {
    "q": "What does a high citation count actually measure?",
    "options": ["That the result has been replicated", "That the work was peer reviewed", "How much attention the work received", "The statistical strength of the finding"],
    "answer": 2,
    "why": "Reviews and method papers accumulate citations because they are convenient to cite. A heavily cited result can still have failed to replicate."
  },
  {
    "q": "Why search a target by several different names?",
    "options": ["Databases charge per unique query term", "Search engines rank repeated terms higher", "Gene symbols are not unique across species", "Papers refer to the same protein differently"],
    "answer": 3,
    "why": "The same protein appears under its gene symbol, its protein name and several historical aliases. Searching EGFR alone misses papers that say ERBB1 or HER1."
  },
  {
    "q": "Why does this platform not offer a patent search?",
    "options": ["Patents are not relevant to drug discovery", "A search that misses art is worse than none", "Patent databases forbid programmatic access", "Patents are already covered by ChEMBL"],
    "answer": 1,
    "why": "Freedom to operate is exactly the question where a false negative is expensive, and no free programmatic patent source is reliable enough to depend on. An incomplete search that looks complete is the dangerous case."
  },
  {
    "q": "Which search would best reveal that an approach has already been abandoned?",
    "options": ["The target name with resistance and failure terms", "The target name alone, sorted by citations", "The most recent papers on the target", "The target name restricted to open access"],
    "answer": 0,
    "why": "Negative and cautionary results use different vocabulary from the papers announcing success, so you have to search for them deliberately."
  }
]
```
