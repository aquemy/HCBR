# Protocol: stress benchmark

Written and committed before any run with the seeds below. The run, its report and what the
report allows one to say are added afterwards, without changing this file other than under
"Amendments".

## Question

How does `HCBRClassifier` do on a current, standard benchmark of tabular classification, next to
the methods used on such data today, and where does it break?

Two parts answer it:

1. **Datasets.** The 30 binary classification datasets of TabArena, against gradient-boosted
   trees, a random forest, logistic regression and naive Bayes.
2. **Made-up problems.** Six families of generated cases, each built to break one assumption, with
   the rule that labels the cases known.

The study measures. It takes no decision on the defaults of the classifier.

## What was already seen

- The study of `experiments/support_policy` on seven small datasets, and on those datasets the
  partition HCBR builds: between 95 % and 100 % of its elements hold a single feature.
- By reading the model: with the default decision rule, the answer of HCBR is the sign of a sum
  of one weight per feature of the case, with no constant term. A code-path check on one split
  of `credit-g` (seed 12345, not a seed of this protocol) confirmed that the default arm answers
  class 1 exactly when its support is above 0. This is where predictions S1 to S3 come from.
- Code-path checks, none with a seed of this protocol, and none in which a score of an arm on a
  dataset of the benchmark was computed or looked at:
  - one split of `credit-g` with seed 12345: the shapes and types of the answers, the settings
    two arms chose (`hcbr_cv`: 16 intervals and 5 epochs; both logistic regressions: a penalty
    of 10), one cut, and seconds;
  - one sample of each family of made-up problems with seed 99999: shapes, the share of class 1,
    and seconds;
  - `stress_run.py --quick`, which runs on made-up tables of 240 rows with seeds of its own; its
    scores were seen and say nothing about a dataset;
  - `stress_run.py --timing`, one split of each dataset with seed 7000: seconds only, no score
    is computed.
- The description of each dataset on OpenML: rows, columns, class counts, missing cells, licence.
- Two earlier choices of datasets were dropped at the owner's request before anything was run on
  them: n-gram representations of court cases, and sparse text sets of the LIBSVM collection.
  Files of the second were partly downloaded and never read.

## Datasets

TabArena (Erickson, Purucker, Tschalzev, Holzmüller, Mutalik Desai, Salinas and Hutter,
"TabArena: A Living Benchmark for Machine Learning on Tabular Data", arXiv:2506.16791, NeurIPS
2025 Datasets and Benchmarks Track) is a curated benchmark of tabular data. Its suite
TabArena-v0.1 (OpenML study 457) holds 51 datasets; 30 of them have two classes, and all 30 are
used. `datasets.toml` lists them with their OpenML id and version, target, number of
rows and columns, number of rows of the rarer class, number of missing cells and licence, as read
from OpenML on 2026-12-24. `stress_data.py` refuses a download that differs in any of these.

- 748 to 150,000 rows; 724,703 rows in all.
- The rarer class is between 1.8 % and 50 % of the rows. It is class 1. On the one dataset whose
  classes have the same number of rows, class 1 is the label that sorts last.
- 15 datasets have a rarer class below 20 % of the rows.
- Columns are numbers or categories as OpenML declares them. Ten datasets have missing cells.

This is not TabArena's protocol: the folds are drawn here, the arms are configured here, and no
number of this study is comparable digit for digit with TabArena's leaderboard.

TabPFN, the reference tabular foundation model, is not among the arms: its current release needs
an account, the acceptance of a licence and a token, none of which this study has.

## Made-up problems

A case is a set of features. Unless said otherwise there are 2,000 cases to learn from and
10,000 to answer, over 200 features. A case holds each of the first 20 features with probability
0.3 and each of the others with probability 0.1, independently. The **score** of a case is the
number of the features 1 to 10 it holds minus the number of the features 11 to 20 it holds; the
other 180 features decide nothing. The base rule is "class 1 when the score is above 0". The
cases to answer always carry the label of the rule.

Within a family, every condition is a view of the same sample, so that conditions are compared
sample by sample.

| Family | What changes | Conditions |
|---|---|---|
| `cut` | Class 1 when the score is above `t`: away from 0 the rule needs a constant term and the classes are unbalanced. Two encodings of the same cases: `set` (one feature per feature held) and `table` (two features per column, "absent" and "present", as a table of categories gives). | t in -3, -1, 0, 1, 3, times the two encodings: 10 |
| `xor` | Class 1 when the case holds exactly one of two features, each held with probability 0.5; 198 features decide nothing. | the two encodings: 2 |
| `label_noise` | A share of the training labels is flipped. The cases flipped at a rate are flipped at every higher rate. | 0, 5, 10, 20, 30 %: 5 |
| `order` | The same training cases in three orders. | as drawn; class 0 first; class 1 first: 3 |
| `dimension` | 500 cases to learn from, 2,000 to answer, and more and more features that decide nothing, each held with probability 0.05. A smaller dimension keeps the first columns of the largest. | 100, 1,000, 10,000, 100,000 features: 4 |
| `copies` | One feature written several times: the copies are held together or not at all. `noise`: a feature that decides nothing, held by half of the cases. `signal`: more copies of feature 1. | noise: 0, 1, 5, 20, 100 copies; signal: 5, 20, 100: 8 |

## Arms

On the datasets, HCBR reads a table as sets: one feature per category of a column of categories,
and one per interval of a column of numbers. A column of numbers with more distinct values than
the number of intervals is cut into that many intervals holding about the same number of
training rows. A missing cell gives no feature. A category is passed as text, so that a category
written with digits is never cut into intervals.

| Arm | What it is |
|---|---|
| `hcbr` | `HCBRClassifier` as shipped (`all_cases`, 1 epoch, cases in the order given), 16 intervals |
| `hcbr_0`, `hcbr_5` | the same with 0 and with 5 epochs |
| `hcbr_same` | the same with `support_policy="same_class"` |
| `hcbr_cut` | `hcbr`, answering class 1 when its support is above a cut chosen on the training cases: the cut with the best MCC on the supports of 3 inner folds, each fold scored by a model fitted on the two others. Its scores, and so its AUC, are those of `hcbr`. |
| `hcbr_raw` | `hcbr` with no intervals: every distinct number is a category |
| `hcbr_b4`, `hcbr_b64` | `hcbr` with 4 and with 64 intervals |
| `hcbr_cv` | HCBR with the number of intervals (4, 16, 64) and of epochs (0, 1, 5) that have the best mean AUC over 3 inner folds |
| `nb` | Bernoulli naive Bayes (scikit-learn defaults) on the sets `hcbr` sees |
| `lr` | L2 logistic regression on the sets `hcbr` sees, penalty among 100, 10, 1, 0.1 by mean AUC over 3 inner folds |
| `lr_raw` | the same logistic regression on the columns: numbers imputed by the median with an indicator of missingness, then standardised; categories one-hot, those seen fewer than 10 times grouped |
| `rf` | random forest, 300 trees, scikit-learn defaults; numbers imputed by the median, categories as integer codes |
| `gbt` | LightGBM, 100 trees, library defaults; categories and missing values handled natively |

`nb` and `lr` are given exactly the information HCBR is given. `lr_raw`, `rf` and `gbt` are given
the columns, as one would use them.

On the made-up problems the arms are `hcbr`, `hcbr_0`, `hcbr_5`, `hcbr_same`, `hcbr_cut`, `nb`,
`lr` and `gbt`, all on the sets, and `hcbr_20` (20 epochs) on the family `order`.

Ties in a choice go to the first candidate in the order written above. A cut is chosen among 0,
the midpoints between neighbouring distinct supports, and one cut below and one above them all;
of several best cuts the nearest to 0, then the lower.

## Procedure

**Datasets.** A repetition is one seed: the rows are cut into 3 stratified folds
(`StratifiedKFold(3, shuffle=True, random_state=seed)`), each fold is held out once, and every
arm is fitted on the two others. The training rows are given to every arm in an order drawn for
the fold (`numpy.random.default_rng([seed, fold])` over the sorted row numbers): HCBR visits the
cases in the order given, and the order of a dataset file is not one to depend on.

Everything an arm learns, it learns from the training rows of the fold: categories, intervals,
medians, scales, settings, cuts. One shortcut, inside the training rows only: for the arms that
choose a setting or a cut on inner folds over sets (`hcbr_cut`, `hcbr_cv`, `lr`), the categories
and intervals are learned once on all the training rows of the fold, not again inside each inner
fold. `lr_raw` learns its whole pipeline again inside each inner fold.

**Made-up problems.** A repetition is one seed: one sample
(`numpy.random.default_rng([f, seed])`, with `f` the rank of the family in the table above,
from 0), every condition of the family, every arm. The
training cases are given in the order of the sample, which is random, except in `order`.

**Metrics.** Area under the ROC curve (AUC) of the arm's score, and Matthews correlation
coefficient (MCC) of its answers, 0 when undefined. The value of a repetition is the mean of the
metric over its folds. AUC is the metric TabArena uses for two classes and does not depend on
where an arm cuts; MCC does, and is the metric of the earlier study of this repository.

**Seeds.** Datasets: 2000 to 2009 (noise) and 3000 to 3009 (decision). Made-up problems: 4000 to
4009 (noise) and 5000 to 5009 (decision). The model seeds of the forest and of the boosted trees
are the seed of the repetition; HCBR and the logistic regressions draw nothing.

**Scale.** 30 datasets x 20 repetitions x 3 folds x 14 arms = 25,200 lines, and 32 conditions x
20 repetitions x 8 arms, plus `hcbr_20` on 3 conditions, = 5,180 lines. From the timing pass,
about 5 hours of one processor, run on 14 processes of one thread each. Nothing is run at a
smaller scale and reported.

**Provenance.** The full run starts only from a tree without uncommitted changes and writes the
commit, the SHA-256 of the compiled extension, the versions and the machine. The extension is
rebuilt from that commit before the run; the runner cannot check this, so it is recorded by hand
in the report's reading guide.

## Comparisons

Differences are paired by repetition. For a difference between two arms on a dataset, or between
two (condition, arm) of a family:

- `sigma` is the standard deviation (n - 1) of the difference over the 10 noise repetitions;
- `mean` is its mean over the 10 decision repetitions;
- `z = mean / (sigma / sqrt(10))`;
- it is **resolved** when `|z| >= 3` and `|mean| >= 0.01`. When `sigma` is 0, the size alone
  decides.

`sigma` measures how a difference moves when the folds, or the sample, are drawn again. It is
not a test of significance, there are several hundred comparisons, and nothing is corrected for
their number.

On the datasets these differences are reported, in AUC and in MCC, with the number of datasets
resolved each way, and the mean and median over the datasets: `hcbr` minus `gbt`, `rf`,
`lr_raw`, `lr`, `nb`, `hcbr_0` and `hcbr_raw`; `hcbr_cv` minus `gbt` and `hcbr`; `hcbr_cut`,
`hcbr_5`, `hcbr_same`, `hcbr_b4` and `hcbr_b64` minus `hcbr`; `lr` minus `lr_raw`.

## Predictions

Written before the run, each with what would refute it. They are reported as held or not held,
whichever way they fall.

| | Prediction | Why |
|---|---|---|
| T1 | `gbt` is resolved above `hcbr` in AUC on at least 20 of the 30 datasets. | Trees use the order of numbers and interactions between columns; HCBR sums one weight per feature. |
| T2 | `lr` is resolved above `hcbr` in AUC on at least 15 of the 30 datasets. | Same information, same form of model; logistic regression fits its weights, HCBR counts them and corrects them in one pass. |
| T3 | `hcbr_cut` is resolved above `hcbr` in MCC on at least 8 of the 15 datasets whose rarer class is below 20 %. | No constant term: with unbalanced classes the sign of the support is cut in the wrong place. |
| T4 | `hcbr` is resolved above `hcbr_raw` in AUC on at least 15 of the 30 datasets. | Without intervals a number seen once carries almost no evidence, and a number never seen none. |
| S1 | On `xor`, `hcbr`, `nb` and `lr` have a mean MCC within 0.1 of 0 in both encodings, and `gbt` above 0.9. | No sum of feature weights expresses "exactly one of two". |
| S2 | On `cut` with sets, at t = -3 and at t = 3, `hcbr_cut` is resolved above `hcbr` in MCC. | The rule needs a constant term, which a cut supplies. |
| S3 | On `cut`, at t = -3 and at t = 3, `hcbr` on the table encoding is resolved above `hcbr` on sets in MCC. | The "absent" features of a table can carry the constant term. |
| S4 | On `copies`, 100 copies of a feature that decides nothing lower the MCC of `hcbr` by a resolved 0.05 or more against no copy, and move `lr` by less than 0.02. | The copies form one element of 100 features, and the weight of an element in a case grows with its size. |
| S5 | On `order`, `hcbr` is a resolved 0.05 or more lower in MCC with either class first than with the cases as drawn. | Training corrects the model case by case; the earlier study saw one pass in file order do worse than none. |
| S6 | On `label_noise` with 30 % of the training labels flipped, `hcbr_0` is resolved above `hcbr` in MCC. | The pass of training corrects the model on the flipped cases too. |

No prediction is made on `dimension`, on `hcbr` against `nb` or `rf`, on the epochs, or on the
support policy: these are open.

## What will be reported

`stress_report.py` writes `RESULTS.md` from the lines, after checking that they are every
dataset, repetition, fold and arm of this protocol, once each, that the folds of a repetition
hold every row of a dataset once, and that all arms answered the same cases. It reports:

- the predictions, held or not;
- for every arm, the mean and the median of AUC and of MCC over the datasets and its mean rank;
- the comparisons above, and for the first six the difference on each dataset;
- AUC and MCC of every arm on every dataset, and on every condition of every family;
- the settings the arms chose, and the fits that stopped at their iteration limit;
- the partition HCBR builds on each whole dataset: features, elements, the share of elements
  that hold one feature, the largest element;
- the seconds of each arm on one split of each dataset, measured apart, one thread, one arm
  after the other.

A reading guide written by hand says what the numbers allow one to say and what they do not.

## Gates

1. A reviewer who did not write the code reads this protocol and the code against it, before any
   run with the seeds above. Nothing is run until that review says "ready to run".
2. A second reviewer, who has seen neither, recomputes the report from the lines with code of
   their own and judges each claim of the reading guide, before anything is recorded as found.

## Amendments

None.
