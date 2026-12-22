# Task: Honest Evaluation and Overfitting Fix for Both Models

> Do this before any further model work. Everything else is guesswork until the evaluation
> is trustworthy.

## Context

Two models, both RoBERTa (6 layers, 12 heads, 767-token BPE vocab, ~44 M parameters),
initialised from `seyonec/ChemBERTa-zinc-base-v1`:

- **Fragment prediction** — `NisargRhino/protein-models`, trained on BRICS fragments
- **Drug classification** — `NisargRhino/drug-classification`, 8,336 labelled compounds,
  12 categories, 38 labels, 1,350 multi-label. Class sizes range from 2,923
  (anti-infective) down to 48 (urological).

Known symptom: the fragment model overfits badly. There is no published benchmark for
either model.

## The likely root cause, to check first

**If the train/test split is random, that is probably most of the problem.**

Molecular datasets are dense with near-duplicate scaffolds. A random split puts close
analogues on both sides, so the model memorises scaffolds rather than learning chemistry.
Reported metrics come out dramatically inflated while real-world behaviour stays poor —
exactly the pattern described.

The fix is a **scaffold split**: no Bemis–Murcko scaffold may appear in both train and
test. Expect metrics to drop substantially. That drop is not new damage; it is the first
honest measurement, and overfitting that cannot be seen cannot be fixed.

---

## 1. Rebuild the splits

Use RDKit's `MurckoScaffold.MurckoScaffoldSmiles` to compute a scaffold for every compound,
group by scaffold, and allocate whole groups to train / validation / test at 80/10/10.

Allocate the largest scaffold groups first so the split sizes land close to target.

For the classifier, keep class proportions as close as possible across splits while
respecting scaffold grouping. Perfect stratification is impossible here; get close and
record the actual per-class counts per split.

Write the split assignment to a file, commit it, and load it from that file everywhere.
A split regenerated on the fly with a different random seed makes every number in this
repo incomparable to every other.

**Report both numbers in the results table: random-split and scaffold-split.** The gap
between them is itself the clearest measurement of how much the model was memorising, and
it belongs in the write-up.

---

## 2. Baselines — run these before touching the transformer

A 44 M-parameter transformer is only justified if it beats something simple.

**For classification:**
- Random forest on 2048-bit ECFP4
- Logistic regression on ECFP4
- Majority-class baseline, per class

**For fragment prediction:**
- Nearest-neighbour retrieval: find the most similar training molecule by Tanimoto and
  return its fragment
- Most-common-fragment baseline

If a random forest on fingerprints matches the transformer under a scaffold split, that is
an important finding, not a failure. Report it. It would also suggest the transformer needs
more data rather than more tuning, which changes what to do next.

---

## 3. Metrics

**Classification:** per-class precision, recall, F1, and support. Macro-F1 and
micro-F1. A confusion matrix. Top-3 accuracy. For the multi-label subset, Hamming loss
and subset accuracy.

Report per class, always. A single accuracy number hides that urological has 48 training
examples, and hiding that is the opposite of this platform's purpose.

**Fragment prediction:** validity rate (parses in RDKit before correction), rate at which
the SMILES corrector or nearest-fragment snapping has to intervene, exact-match rate
against the reference fragment, Tanimoto to the reference fragment, Rule-of-Three pass
rate, and the fraction of predicted fragments that are genuine substructures of the input.

That last one deserves its own line. A "fragment" that is not actually a substructure of
the molecule it came from is a hallucination, and the current pipeline can produce one
through the nearest-fragment snapping path. Measure how often.

---

## 4. Diagnose the overfitting

Produce a **learning curve**: train and validation loss per epoch. The epoch where
validation loss turns upward is where training should have stopped.

Produce a **data-scaling curve**: performance at 10/25/50/100% of training data. If it is
still climbing at 100%, the problem is data volume, not architecture or regularisation.

Then apply, in this order, measuring after each:
1. Early stopping on scaffold-split validation loss
2. Dropout increase and weight decay
3. Class weighting or balanced sampling for the classifier's long tail
4. Freezing lower transformer layers and fine-tuning only the top ones — often the right
   move for a few thousand examples
5. Only after the above: more data, from ChEMBL

Do not change several things at once. Each gets its own measurement.

---

## 5. Publish it

Write `BENCHMARK.md` in the repo and a `/benchmark` page on the site containing:

- The method, including how the scaffold split was constructed
- Full per-class tables
- Baseline comparisons
- The random-vs-scaffold gap
- Honest statements of where each model fails, with named examples — ciprofloxacin is
  already documented and should appear here
- Exact dataset version, commit hash, and date

Link it from both Hugging Face model cards and from `/learn-classification`.

This page is the point of the whole task. "No published benchmark" is currently the first
item under limitations in the platform overview, and fixing it is worth more than any new
feature: it is what lets a researcher decide whether to trust the models at all, and it is
a genuine contribution, since very few small chemistry models publish scaffold-split
numbers.

---

## 6. Then the target selector

The fragment tool records which target the user picked (KRAS, mTOR, AKT1, ERK2) but one
shared checkpoint answers all of them, so the selector currently does nothing.

Once the evaluation pipeline above is trustworthy, pull per-target bioactivity data from
ChEMBL and train target-specific heads or adapters, evaluated with the same scaffold split.

If a target does not have enough data to beat the shared model on the honest split, **ship
the shared model for that target and say so in the UI** rather than shipping a worse
model that merely appears specific.

---

## Do not

- Do not report random-split numbers as the headline.
- Do not tune on the test set. Validation is for tuning; test is touched once, at the end.
- Do not drop the rare classes to make the macro-F1 look better. Report them with their
  support.
- Do not retrain on user feedback data in this task. Those few hundred ratings are a
  six-to-twelve-month asset and will not move a transformer now.
