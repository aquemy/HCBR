# Protocol: which support policy and how many epochs by default

Written and committed before any run of `run.py` with the seeds named below. The first version
is commit `e2717a5`; it was amended once, after the independent review of the code and before
any such run. [Amendments](#amendments), at the end, says what changed and why.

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

Properties of these files that bear on what the numbers mean (measured during the review, on
folds drawn with seeds that are not those of this protocol):

- **Order.** Mushrooms, breast and skin are not in random order: on mushrooms the share of
  positive cases is about 0.1 in the first tenths of the file and about 0.8 in the later ones.
  Adult, heart, phishing and splice look randomly ordered. No file is sorted by class.
- **Repeated rows.** A held-out case often has an identical row in its training part: about
  87 % of them on skin, 68 % on phishing, 40 % on breast, 33 % on adult, 9 % on splice, none on
  heart and mushrooms. On skin and phishing a held-out score is therefore close to a
  training-set score. Adult has 1,061 distinct rows that occur with both labels.
- **Numbers as categories.** Heart's age, blood pressure and cholesterol, and skin's three colour
  channels, are numbers treated as unordered categories (144 distinct cholesterol values in 270
  cases). `n_bins` exists for such columns and is not used here: the study is about the two
  defaults named above, with every other setting at its default.

## Arms

Eight arms: support policy in {`all_cases`, `same_class`} times epochs in {0, 1, 5, 20}.
Everything else is the default of `HCBRClassifier` at the commit of the run: cases visited in the
order they are given, decision rule with all thresholds at 0, `random_state=0`.

## Procedure

- **Folds.** Stratified 10-fold cross-validation, shuffled, `StratifiedKFold(n_splits=10,
  shuffle=True, random_state=seed)`. One seed is one repetition: ten fits per arm. Every arm sees
  the same folds.
- **Training order.** The training algorithm depends on the order of the cases, so the order is
  part of the repetition: the training cases of a fold are given in a random order, drawn from
  `numpy.random.default_rng([seed, fold])`, the same for the eight arms. The decision is taken
  on these runs alone. Every fold is also run with its training cases in the order of the file;
  those numbers are reported next to the others and decide nothing.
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

  Both sets draw the folds and the orders anew on the same seven datasets; they are independent
  in those two things and in nothing else.
- **Scale.** Only the full run counts: 7 datasets, 8 arms, 2 orders, 40 repetitions, 10 folds,
  which is 44,800 fits. `run.py --quick` exists to test the code path: it runs on made-up tables,
  never on a dataset, with seeds of its own. Its output is marked as such and is never reported.
- **Provenance.** The run is made from a commit with no uncommitted change, with the extension
  compiled from that commit; the commit and the SHA-256 of the compiled extension are recorded
  with the results.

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

1. **Epochs, for each policy.** Under a policy, a level is *dominated* when some larger level is
   preferred to it. The level of the policy is the smallest level that is not dominated (the
   largest level never is). Fewer epochs are chosen at equal merit because training has no
   convergence guarantee.
2. **Policy.** `same_class` at its level is compared with `all_cases` at its level. If
   `same_class` is preferred, the defaults are `same_class` and its level. In every other case
   they are `all_cases` and its level: `all_cases` is the form the paper's worked example and
   matrix form describe, and it was the provisional default before this study. Whether
   `all_cases` is itself preferred, or the comparison is unresolved, is reported either way.

The comparison of every pair of levels under each policy, and of the two policies at each level
and on the average of the four levels, is reported in full, whatever the outcome.

## What will be reported

- For each dataset and arm: mean MCC and mean accuracy over the decision set, with the standard
  deviation over its repetitions, for the random orders and for the order of the file.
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

## Amendments

### After the review of the code, before any run

The first version of this protocol (commit `e2717a5`) and its code were reviewed by a reviewer who
did not write them. The code did what the protocol said; the reviewer's objections were to the
protocol. No run with the seeds of this protocol had been made, and none was made before this
amendment was committed.

What changed, and why:

1. **Training order is drawn at random for each fold** instead of being the order of the file.
   With the order of the file, every repetition trained on about 90 % of the same file in the
   same order, so `sigma` held no variation due to order, while the order moves the result of
   training by far more than the folds do: on mushrooms, by about 0.18 MCC against a fold-to-fold
   `sigma` of about 0.001. A default chosen that way would have been a property of how seven
   files happen to be sorted. The order of the file is still run and reported.
2. **Epochs are chosen under each policy, and the policies are compared at their own levels.**
   The first version chose the policy on the average of the four levels, then the epochs under
   it, and could return a pair that another arm beats on every dataset.
3. **The level of a policy is the smallest level that no larger level is preferred to.** The
   first version compared each level with the best one only; since "preferred" is not
   transitive, it could return 0 epochs when 1 epoch was preferred to 0.
4. **`--quick` runs on made-up tables.** It ran on up to 400 cases of each dataset, which is all
   of heart.
5. **Provenance** is checked by the runner, and the properties of the data listed under
   [Data](#data) are stated.

What had been seen between the first version and this amendment, in addition to the list at the
top:

- The output of one `--quick` run of the first version (seeds 9000, 9001, 9100, 9101; all of
  heart, 400 cases of each other dataset, order of the file) was on disk. Its author read the
  first four lines of the report, which hold no number; the reviewer may have read all of it.
- The reviewer's own runs on the seven datasets, with fold seeds 5000 to 5007 and order seeds
  6000 to 6005. What was reported from them, and so known when this amendment was written: the
  size of the shift between the order of the file and random orders for the trained levels
  against 0 epochs (largest per dataset: mushrooms 0.18, heart 0.061, skin 0.039, phishing
  0.032, splice 0.021, breast 0.014, adult 0.008), in how many random orders the sign of that
  difference is reversed, that the comparison of the two policies shifts by at most 0.008, and
  the fold-to-fold `sigma` of some differences. Which arm is ahead was not reported.

So the rule above was rewritten knowing that training is sensitive to order and roughly how
much, and not knowing the direction of any comparison under random orders.

