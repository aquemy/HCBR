# Protocol: which support policy and how many epochs by default

Written and committed before any run of `run.py` with the seeds named below. The commit that adds
this file contains no result.

## Question

`HCBRClassifier` has two settings whose default the paper does not settle.

1. **Support policy.** The intrinsic strength `S^(l)(e)` is a sum over training cases that contain
   the element `e`. The definition restricts the sum to the cases of class `l` (`same_class`); the
   worked example and the matrix form of the same paper sum over every case that contains `e`
   (`all_cases`). The two give different models.
2. **Number of epochs** of the training algorithm (Algorithm 1). Its update multiplies a strength
   by `1 ± 2w`, so it cannot change the sign of an element when `w < 1/2` and sets it to exactly
   zero when `w = 1/2`. Training can therefore lower accuracy and not recover (a test of the
   package pins this on a two-column table). Whether training helps on held-out data, and how
   much of it, is an empirical question.

This study picks the two defaults. It does not compare HCBR with other classifiers and makes no
claim about datasets other than the seven below.

## What was already seen

Before this protocol was written, the following had been looked at, all with an earlier encoding
of the same seven datasets:

- **Both policies, one epoch, fitted on a whole dataset and scored on that same dataset**
  (training-set MCC, `all_cases` / `same_class`): adult 0.5152 / 0.5091; breast 0.9244 / 0.9440;
  heart 0.6744 / 0.6791; mushrooms 0.7878 / 0.7861; phishing 0.8451 / 0.8438; skin 0.8298 /
  0.8429; splice 0.8980 / 0.8950.
- **One held-out split** (the first 90 % of the file for training, the rest for testing),
  `all_cases`, one epoch: adult MCC 0.5263, skin MCC 0.8247. `same_class` was not run on it.
- On scikit-learn's two-column check data (not one of the seven datasets), training accuracy at
  0 epochs: 0.955 for `all_cases`, 0.975 for `same_class`; 0.765 after one epoch for both, and
  still 0.765 after 100 epochs under `all_cases`.

So the two policies had been seen to differ by at most 0.02 MCC on training data, in both
directions, and no held-out comparison of them had been made. Nothing had been measured on the
seven datasets at 0, 5 or 20 epochs. The third item is the reason the number of epochs is a
factor of this study and why the protocol does not assume that more epochs are better.

## Data

The seven datasets of `data/manifest.toml`: adult, breast, heart, mushrooms, phishing, skin,
splice, fetched and verified by `tools/fetch_data.py`, all cases, positive class as the manifest
says. Each is read as a table of text cells by `fetch_data.load`: a value is a category, nothing
is binned or scaled, and a cell without a value gives no feature.

## Arms

Eight arms: support policy in {`all_cases`, `same_class`} times epochs in {0, 1, 5, 20}.
Everything else is the default of `HCBRClassifier` at the commit of this protocol: cases visited
in the order given, decision rule with all thresholds at 0, `random_state=0`.

## Procedure

- **Folds.** Stratified 10-fold cross-validation, shuffled, `StratifiedKFold(n_splits=10,
  shuffle=True, random_state=seed)`. One seed is one repetition: ten fits per arm. Every arm sees
  the same folds.
- **Training order.** The training cases of a fold are given in the order of the dataset file.
- **Encoding.** `FeatureSetEncoder` is fitted on the training part of each fold only, and the
  held-out part is encoded with it. The eight arms of a fold share the encoded cases. A test of
  the runner checks that this gives the predictions `HCBRClassifier` gives when it does the
  encoding itself.
- **Metric.** Matthews correlation coefficient (MCC) of the predictions on the held-out part of
  each fold, taken as 0 when it is undefined. The value of a repetition is the mean over its ten
  folds. Accuracy is recorded and reported, and plays no part in the decision.
- **Seeds.** Two disjoint sets of twenty repetitions:
  - *noise set*, seeds 1000 to 1019: used only to estimate how much a difference between two arms
    varies from one repetition to the next;
  - *decision set*, seeds 0 to 19: used only for the means the decision is taken on.

  Both sets resample the folds of the same seven datasets; they are independent in the fold
  assignment and in nothing else.
- **Scale.** Only the full run counts: 7 datasets, 8 arms, 40 repetitions, 10 folds, which is
  22,400 fits. `run.py --quick` exists to test the code path: a few hundred cases per dataset, two
  repetitions per set, and seeds of its own (9000, 9001 and 9100, 9101), so that no seed of this
  protocol is used before the review below. Its output is marked as such and is never reported.

## Comparisons

A comparison is a paired difference between two arms, per dataset and per repetition (same
folds), in MCC.

- `sigma`: the standard deviation of that difference over the twenty repetitions of the noise
  set (with the n - 1 divisor).
- `mean`: the mean of that difference over the twenty repetitions of the decision set.
- `z = mean / (sigma / sqrt(20))`.

A difference is **resolved** on a dataset when `|z| >= 3` and `|mean| >= 0.01`. The second
condition is there because a difference of less than 0.01 MCC is of no practical use as a reason
to prefer a default, however precisely it is measured. If `sigma` is 0, the difference is
resolved when `|mean| >= 0.01` and not otherwise.

For a comparison of A against B over the seven datasets:

- `W_A`, `W_B`: the number of datasets where the difference is resolved in favour of A, of B;
- `macro`: the mean over the seven datasets of `mean`.

**A is preferred to B** when `W_A - W_B >= 3` and `macro >= 0.01` in favour of A. Otherwise
neither is preferred.

## Decision

1. **Policy.** The difference compared is `same_class` minus `all_cases`, averaged over the four
   epoch levels within each repetition. If `same_class` is preferred, it becomes the default.
   In every other case the default is `all_cases`: it is the form the paper's worked example and
   matrix form describe, and it was the provisional default before this study. Whether
   `all_cases` is itself preferred, or the comparison is unresolved, is reported either way.
2. **Epochs**, under the policy chosen in step 1. Let `best` be the epoch level with the highest
   mean MCC over the seven datasets in the decision set (the smaller level in case of equality).
   The default is the smallest level that `best` is not preferred to. Fewer epochs are preferred
   at equal merit because training has no convergence guarantee.

The comparison of the two policies at each epoch level, and of every epoch level with `best`
under each policy, is reported in full, whatever the outcome.

## What will be reported

- For each dataset and arm: mean MCC and mean accuracy over the decision set, with the standard
  deviation over its repetitions.
- For each comparison: `mean`, `sigma`, `z` and whether it is resolved, per dataset; `W_A`,
  `W_B` and `macro`.
- The two decisions and the rule that produced each.
- Any deviation from this protocol, with its reason.

A null or negative outcome is reported as such. The MCC of the chosen defaults is not an
estimate of performance on new data, since the defaults were chosen on these folds.

## Gates

- The runner and the analysis are reviewed by a reviewer who did not write them before any run
  with the seeds above.
- The results and the verdict are reviewed by a reviewer who did not produce them before the
  defaults are changed.
