---
title: Honest numbers
summary: How analyses drift towards flattering answers without anyone lying, and the habits that prevent it.
minutes: 10
---

Most irreproducible results are not fraud. They are the accumulated effect of
many small decisions, each defensible on its own, all made in the direction
that improved the answer.

## How it happens without anyone lying

**Deciding when to stop.** You run an experiment, look at the result, and
decide whether to collect more data. Stopping when the result looks good makes
a significant result far more likely than the p-value suggests, because the
decision to stop was itself informed by the data.

**Deciding what to exclude.** An outlier is removed because the run looked
odd. The run looked odd because it disagreed with the others. Exclusion rules
decided after seeing the data are not rules; they are choices.

**Deciding how to cut the data.** The effect is not significant overall, but
it is in the subgroup. With enough subgroups, something is always significant
somewhere.

**Deciding which metric to report.** The model is poor on one measure and
good on another, and the paper reports the second.

Each of these is a small, reasonable-sounding step. Together they move an
analysis a long way, and nobody involved experiences it as dishonesty.

## The habits that help

**Decide before you look.** Write down the analysis, the sample size and the
exclusion criteria before seeing the outcome. Then the choices cannot be
influenced by what would be convenient.

**Report everything you ran.** Not the best configuration: all of them. If
twenty variants were tried, the best of twenty is expected to look good by
chance alone.

**Compute the trivial baseline.** Always. What does predicting the most common
class get you? What does predicting the mean? A model that does not clearly
beat that is not yet a result, and this check is embarrassing exactly often
enough to be worth doing.

**Separate the data properly.** For molecules that means splitting by
scaffold, not at random, so near-identical compounds cannot sit on both sides.

**Keep a held-out set you touch once.** Every time you look at test
performance and change something, a little of that set leaks into your
decisions. The final number should come from data used exactly once.

## Reporting a bad result

The honest reasons to report something that did not work: it stops the next
person wasting the same months, and a method's limits are part of its
description.

This platform takes that line deliberately. ADMET endpoints that would need a
trained model the project does not have are reported as **unavailable** rather
than estimated, because an invented hERG prediction is worse than none: a
chemist will act on it. The redocking validation reports "unreliable" as a
successful outcome of a test. The pocket finder written here was measured at 6
to 11 angstrom from the true site and was not shipped, and its numbers are
recorded in the code where the next person will find them.

A number you cannot justify is worse than no number, because no number invites
an experiment while a bad number ends the question.

## Check

```questions
[
  {
    "q": "Why does collecting more data until a result becomes significant inflate false positives?",
    "options": ["Larger samples always reduce variance", "The stopping decision depends on the data", "Statistical tests assume equal group sizes", "Later measurements are less accurate"],
    "answer": 1,
    "why": "The p-value assumes the sample size was fixed in advance. Peeking and continuing gives many chances to cross the threshold, so the real false positive rate is far above the nominal one."
  },
  {
    "q": "Why compute a trivial baseline before believing a model?",
    "options": ["Baselines are required for publication", "It gives the reviewers a comparison", "It calibrates the model's confidence scores", "The naive answer is often surprisingly strong"],
    "answer": 3,
    "why": "Predicting the most common class, or the mean, is often competitive. A model that cannot clearly beat it has not demonstrated anything, and this check fails often enough to be worth running every time."
  },
  {
    "q": "Why does this platform report some ADMET endpoints as unavailable instead of estimating them?",
    "options": ["The calculations are too slow to run", "A chemist will act on a bad number", "Regulators prohibit computed toxicity values", "The underlying data are not freely licensed"],
    "answer": 1,
    "why": "An invented hERG or Ames prediction looks exactly like a real one and will be used to make decisions. No number invites an experiment; a wrong number ends the question."
  },
  {
    "q": "What is the problem with repeatedly checking performance on a held-out test set?",
    "options": ["Test sets degrade with repeated use", "It wastes computational resources", "Your choices gradually adapt to that set", "Most frameworks cache the first result"],
    "answer": 2,
    "why": "Every decision made after seeing test performance leaks information from it. After enough iterations the test set has effectively become part of training, and the final figure is optimistic."
  },
  {
    "q": "Why is reporting twenty tried configurations different from reporting the best one?",
    "options": ["Reviewers can then rerun the analysis", "Twenty results are more statistically powerful", "The best of twenty looks good by chance", "It demonstrates the effort invested"],
    "answer": 2,
    "why": "Selecting the maximum of many noisy attempts produces a flattering number even when nothing real is happening. The reader needs to know how many attempts the winner was selected from."
  }
]
```
