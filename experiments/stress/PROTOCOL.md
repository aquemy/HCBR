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

### 1. After the first review of the code, before any run (2026-12-24)

The review read the protocol and the code at commit `87574aa` and said "not ready": one finding
that would have made numbers of the run wrong, and several that needed a fix or a disclosure.
Nothing had been run with the seeds of this protocol. Where this amendment and the text above
disagree, the amendment holds.

**Scores (the blocking finding).** The AUC of `nb` was computed from its probability of class 1.
With many features that probability rounds to exactly 0 or 1, and the cases it rounds together
lose their order: on a made-up problem of the reviewer the recorded AUC was 0.79 where the
ranking of the model gives 0.84. The score of `nb` is now its log-odds of class 1, and the score
of `gbt` the sum of its trees, of which its probability is a rounding. The answers of both arms
are unchanged. The score of `rf` stays its probability, a mean over 300 trees.

**Arms with a cut, for the comparisons in MCC.** An arm answers where it cuts: `hcbr` at a
support of 0, `nb`, `lr`, `lr_raw`, `rf` and `gbt` at a probability of one half. The review
showed that this makes MCC measure the cut as much as the method: a logistic regression whose
penalty is chosen by AUC can rank the cases almost perfectly and answer poorly. Three arms are
added, on the datasets and on the made-up problems:

| Arm | What it is |
|---|---|
| `nb_cut`, `lr_cut`, `gbt_cut` | `nb`, `lr` and `gbt`, answering class 1 when their score is above a cut chosen as `hcbr_cut` chooses its own: the best MCC on the scores of 3 inner folds, each scored by a fit on the two others. `lr_cut` first chooses its penalty as `lr` does, on all the training rows of the fold. Their scores, and so their AUC, are those of the arm they cut. |

Three comparisons are added, in MCC only: `hcbr_cut` minus `gbt_cut`, `lr_cut` and `nb_cut`.
These are the comparisons in MCC between HCBR and another method. The comparisons in MCC between
`hcbr` and `gbt`, `rf`, `lr_raw`, `lr` and `nb` are still reported, as written above, and are to
be read as a description of where each cuts. `rf` and `lr_raw`, the two slowest arms, have no
arm with a cut.

The shortcut of the procedure extends to the new arms: `nb_cut` and `lr_cut` use the categories
and intervals learned on all the training rows of the fold, `gbt_cut` the categories seen in
all of them, and `lr_cut` the penalty chosen on all of them.

**Penalty of the logistic regressions.** 0.01 is added to the penalties tried, which are now
100, 10, 1, 0.1 and 0.01: the review saw the weakest one chosen in nearly every made-up problem
without noise.

**Dataset by dataset.** The differences reported on each dataset are the first seven comparisons
of the list in AUC (`hcbr` minus `gbt`, `rf`, `lr_raw`, `lr`, `nb`, `hcbr_0`, `hcbr_raw`), and
in MCC `hcbr_cut` minus `hcbr` and the three comparisons between arms with a cut. The code had
another six than the six the protocol named.

**Statements corrected; the code does what is written here.**

- A download is refused when its name, version, target, rows, columns, class counts or missing
  cells differ from the list. The licence is recorded and not checked.
- Seven columns, in six datasets, are declared as text by OpenML, one of them a date with 663
  distinct values. They are treated as categories.
- A column of numbers is cut into at most the number of intervals asked for: fewer when its
  values repeat.
- `gbt` is given a missing number as missing, and a missing category as a category of its own.
- Of several best settings `hcbr_cv` takes the one with the fewest intervals, then the fewest
  epochs.
- S5 holds when it holds with class 0 first and with class 1 first.
- S1 and S4 each make two claims and hold when both do. The report gives the numbers of each.

**T4.** On four datasets (NATICUSdroid, Amazon_employee_access, coil2000_insurance_policies,
in_vehicle_coupon_recommendation) no column of numbers has more than 16 distinct values, so
`hcbr`, `hcbr_raw` and `hcbr_b64` are one and the same arm, and no difference between them can
be resolved. T4 stays as written, 15 of the 30 datasets, which is 15 of the 26 where it can
hold. The report names the datasets where the two arms gave the same answers.

**Checks.** The report now also refuses: an AUC outside 0 to 1; a fold that does not hold a
third of each class to within one row; conditions of one sample that do not answer the same
labels; a description of the run whose seeds, arms, datasets or list of datasets are not those
of the tree that writes the report; partitions or seconds of other datasets. The runner records
the commit at which it started, and a commit made while it runs marks the run as not clean. A
warning raised inside an arm, other than a fit at its iteration limit, is no longer dropped.

**Scale.** 30 x 20 x 3 x 17 arms = 30,600 lines, and 32 x 20 x 11 arms, plus `hcbr_20` on 3
conditions, = 7,100 lines. The timing pass is run after the full run, at its commit.

**What was seen since the protocol was written.** None of it with a seed of this protocol, and
none on a dataset of the benchmark.

- `stress_run.py --quick` also runs the six families, at 300 cases to learn from and 400 to
  answer, with seeds of its own, and its report prints the ten predictions. The reviewer read
  them: S1 held, S2 to S6 did not, at that size.
- The reviewer ran made-up problems at full size with seeds 123 and 777 and reported: the share
  of class 1 of each condition of `cut` (0.89, 0.60, 0.40, 0.23, 0.04); that S1 is nearly
  certain; that even the best possible cut gains `hcbr` at most 0.04 of MCC at t = -3 and
  t = 3, so that S2 will probably not hold; the MCC of `lr` at two penalties on two conditions
  (0.19 against 0.60, and 0.35 against 0.70); the two AUC of `nb` above.
- The tests written for this amendment print, on made-up problems with seeds 9 and 11, the cuts
  and penalties the new arms chose.

No prediction is changed. S2 in particular stays as written.

### 2. After the second review of the code, before any run (2026-12-24)

A second reviewer, who had not seen the first round, read commit `d07a9bd` and said "not ready":
one finding about an arm added by amendment 1. Nothing had been run with the seeds of this
protocol. Where this amendment and the text above disagree, this amendment holds.

**The cut of an arm is chosen on 10 inner folds, not 3 (the blocking finding).** A cut is chosen
on the scores of fits on part of the training rows and applied to the scores of a fit on all of
them. The two are not on the same scale. For naive Bayes the review derived the shift and
measured it: its log-odds move by about J (1/N1 - 1/N0) / (k - 1), with J features, N1 and N0
the sizes of the classes and k the number of folds. On made-up tables with 6 % of class 1 and
24,000 categories, the cut chosen on 3 folds made `nb_cut` answer class 1 for 99 % of the cases,
with an MCC of 0.01 where a cut on the right scale gives 0.14. The other arms lost 0.00 to 0.02
on the same tables. This would have favoured `hcbr_cut` in the comparison with `nb_cut`.

All four arms with a cut (`hcbr_cut`, `nb_cut`, `lr_cut`, `gbt_cut`) now choose it on 10
stratified inner folds, or on as many as the rarer class has training cases when it has fewer.
On the reviewer's tables `nb_cut` then reaches 0.141 where the right scale gives 0.144. Settings
(`hcbr_cv`, the penalties) are still chosen on 3 inner folds.

What remains, and is to be read in the results and not assumed away:

- The shift is divided by 4.5, not removed. Counting features and class sizes only, it is
  largest on kddcup09_appetency (about 61 on 3 folds, so about 14 on 10), then on
  Amazon_employee_access and taiwanese_bankruptcy_prediction (about 6 and 5 on 3 folds). Whether
  14 matters depends on the spread of the log-odds there, which nobody has looked at.
- The report gives, for each dataset, the share of the cases each of these arms answers class 1,
  next to the share of class 1. A misplaced cut shows there. A comparison between two arms with
  a cut on a dataset where one of them is visibly misplaced is to be read as such.
- The review also saw the final fit of the logistic regression 1.15 to 1.5 times wider than its
  inner fits on 3 folds, for a loss of 0.00 to 0.03 of MCC, and `gbt_cut` lose 0.06 on one
  table of 600 rows with 5 % of class 1.

**Penalty of the logistic regressions.** 1,000 and 10,000 are added to the penalties tried,
which are now 10,000, 1,000, 100, 10, 1, 0.1 and 0.01. With amendment 1 the strongest one was
chosen in 11 of 12 of the reviewer's noisy or high-dimensional made-up problems, where a
stronger one gained up to 0.03 of AUC. The report now also lists the penalties chosen on the
made-up problems.

**Report.**

- The rank in AUC is among the 13 arms without a cut: an arm with a cut has the AUC of the arm
  it cuts. The rank in MCC is among the 17, and the report says that it sets arms with a chosen
  cut next to arms without.
- The table of comparisons in MCC says which of its lines compare like with like.
- The report names the datasets on which `hcbr` is the same arm as `hcbr_raw`, as `hcbr_b64`
  and as `hcbr_b4`.
- The check on the conditions of a sample compares their numbers of cases of class 1, and for
  `cut` those of the two encodings of one `t`: less than "the same labels", as amendment 1 had
  it.

**Runner.** The lines are written as soon as the last fit is done, before the partitions are
described. The timing pass records its commit and its seed, and the report refuses seconds
measured at another commit than the run. The timing pass is run before the full run, at its
commit, into a directory outside the tree: it is the first time the 17 arms meet the real
tables, keeps no score, and leaves the tree clean. Its two files are then added to the results.
What the full run prints, warnings raised inside an arm included, is kept in a file next to the
results.

**What was seen since amendment 1.** None of it with a seed of this protocol, and none of it a
score on a dataset of the benchmark.

- A timing pass at `d07a9bd` (seed 7000, no score kept): the 17 arms ran on the 30 datasets, in
  399 s for one split of each.
- The second reviewer ran made-up problems at full size with seeds 31, 123 and 777, and made-up
  tables with seeds 70 to 73, and reported: the figures on `nb_cut` and on the other cuts above;
  the MCC of `hcbr` with a cut at 0 and with its chosen cut on `cut` at t = 3 on sets (0.48 and
  0.49; 0.52 and 0.53), at t = -3 on sets (0.70 and 0.68; 0.71 and 0.70) and at t = 3 on the
  table encoding (0.68 and 0.62); on `copies` with 100 copies of a feature that decides nothing
  (0.99 and 1.00); on `label_noise` at 30 % (0.30 and 0.31); and the penalties `lr` chose.
- From the columns and labels of the datasets, with nothing fitted: the shift predicted above,
  and that no fold of the 30 datasets trips the new check on the folds.

No prediction is changed. From what the two reviewers reported, S2 and S4 look unlikely to hold;
they stay as written.

### 3. After the third review of the code, before any run (2026-12-24)

A third reviewer, who had seen neither earlier round, read commit `525262d` and said "ready to
run", with no blocking finding. This amendment records what that review found and what was
changed after it. The changes were then given back to the same reviewer. Nothing had been run
with the seeds of this protocol.

**A rule for a misplaced cut, fixed before the run.** The review ran the four arms with a cut
on made-up tables of its own and found:

- `nb_cut` on a table like kddcup09_appetency (1.8 % of class 1, 13,800 features): the cut,
  chosen where 9 % of the training rows are above it, is crossed by 71 % of the cases to
  answer. Ten folds do not save it there. On a table like Amazon_employee_access the loss is
  small (MCC 0.196 against 0.203 with a cut on the right scale).
- `lr_cut` on about 500 training rows, when the penalty 10,000 is chosen: the scores are then
  spread over less than the fits differ by, and the arm answered class 1 for every case, on
  the 2 tables of 24 where that penalty was chosen. blood-transfusion-service-center and
  diabetes have 499 and 512 training rows.
- `hcbr_cut` on tables of about 500 rows: cuts off by +0.69, +0.47 and -0.28 standard
  deviations of its scores, in 3 tables of 6. This is against HCBR.
- `gbt_cut`: nothing of the kind.

The first two would favour `hcbr_cut` in a comparison. So that this is read from the results by
a rule and not by eye, the choice an arm with a cut records now ends with the share of the
training cases above its cut, each scored by a fit that did not see it, and the report gives,
for each such arm on each dataset and each made-up problem: that share, the share of the cases
it answers class 1, and the folds of the decision repetitions in which it answered one class
only. **A cut is called misplaced** on a dataset, or on a made-up problem, when one of these
holds:

- the two shares differ by more than 0.01 and the larger is more than 1.5 times the smaller;
- the same, of the share of the training cases below the cut and the share of the cases
  answered class 0;
- in at least a tenth of the folds, the arm answered one class only though the cut, had it
  carried over, left at least 5 cases of the fold on the other side.

The second and the "though" of the third come from the reviewer's check of this amendment: a
cut that moves from 70 % to 95 % of the cases is misplaced though neither share is 1.5 times
the other, and a cut that leaves almost no training case above it answers one class in a fold
by right, not by misplacement (marking it would set aside the datasets where an arm cannot
rank the cases, in favour of that arm). The three comparisons in MCC between arms with a cut are reported
twice: on the 30 datasets, and on those where the cut of neither arm is misplaced. The second is
the one to read as a comparison between methods. No dataset is removed from any other table.

**The run can be cut short and go on.** The machine this is run on stopped during the third
review, for a reason outside this work. The runner now leaves the lines of each repetition in a
directory outside the tree as soon as the repetition is done, and a run started again at the
same commit reads them and does not run them again. A repetition draws nothing but from its
seeds, so its lines are the same either way; a test compares the two, byte for byte. The
description of the run says how many repetitions were read. A process now keeps one dataset in
memory and not all those it has read.

**Scale.** The machine is shared, so the run uses fewer than 14 processes; their number is in
the description of the run and does not change a line. "About 5 hours of one processor" was
measured before the cuts on 10 folds and the wider penalties, and is now a lower bound.

**Report.** The penalties the two logistic regressions chose are listed for each dataset.

**To be kept in mind when reading.**

- In `order`, the arms with a cut and the penalty of `lr` depend on the order of the training
  cases through the folds they are cut into: their scores can move between the three orders
  though the method they cut does not look at the order.
- On the sets, `nb` reads a category it never saw as evidence for the rarer class: the feature
  "unseen" of a column is absent from every training row. It is naive Bayes as stated, and a
  weak form of it on columns with many categories.
- For a column of numbers cut into intervals, the shift of amendment 2 mostly cancels: its
  "about 5" for taiwanese_bankruptcy_prediction is too high. The formula fits columns with many
  categories.

**What was seen since amendment 2.** None of it with a seed of this protocol, and none of it a
score on a dataset of the benchmark.

- The third reviewer ran `--quick` (S1 held, S2 to S6 did not; `lr_cut` at an MCC of 0 on the
  two encodings of `cut` at t = -3), made-up problems at full size with seeds 611 to 613, and made-up tables
  with seeds 811 to 814 and 821 to 832, and reported, besides the figures above:
  - on `cut`, `hcbr` with a cut at 0 and with its chosen cut: 0.54 and 0.53 at t = 3 on sets,
    0.71 and 0.71 at t = -3 on sets, 0.71 and 0.71 at t = 3 on the table encoding;
  - on `label_noise` at 30 %: `hcbr` 0.34, `hcbr_cut` 0.34, `lr_cut` 0.71, `nb_cut` 0.49,
    `gbt_cut` 0.41, and `lr` cut at one half 0.00;
  - on `dimension`, the MCC of `hcbr_cut`, `lr_cut` and `nb_cut`: 0.84 to 0.93, 0.94 to 0.99
    and 0.69 to 0.72 at 100 features; 0.81 to 0.94, 0.68 to 0.74 and 0.31 to 0.34 at 1,000;
    0.75 to 0.82, 0.41 to 0.43 and 0.10 to 0.11 at 10,000; 0.51 to 0.59, 0.14 to 0.15 and 0.00
    to 0.05 at 100,000;
  - the penalties `lr` chose on `dimension`, and that a penalty beyond 10,000 changes its AUC
    by at most 0.0003.
- From the columns and labels of the datasets, with nothing fitted: the number of features of
  each, and that the smallest rarer class of a training fold has 113 rows, so that every cut is
  chosen on 10 folds.

No prediction is changed. No prediction was made on `dimension`, and none is added now that a
reviewer has reported numbers on it. From what the three reviewers reported, S2 and S4 look
unlikely to hold; they stay as written.

**The check of this amendment.** The reviewer read commit `cb0e51e` and said "ready to run"
again. It compared the arms with a cut before and after on 182 fits (same scores, cuts and
answers), and a plain quick run with one resumed from a damaged checkpoint (same bytes). What it
found and what was done:

- The two weaknesses of the rule for a misplaced cut, corrected above. This changes the report
  and its tests only: the files that produce the lines (`stress_run.py`, `stress_methods.py`,
  `stress_data.py`, `stress_synthetic.py`) are those of `cb0e51e`, the commit the reviewer
  read. The review of the results recomputes the rule from the lines with its own code.
- The checkpoint is used only when `--checkpoint` is given. A file of it cut short by a machine
  stop makes the next start fail and say so; that file is then deleted by hand, and its
  repetition is run again. When a repetition fails, the others in flight finish and are not
  kept. Neither can put a wrong line in the results. The description of a run holds the
  seconds, processes and extension of its last start only; the report now says how many
  repetitions were read from a checkpoint.
- Three misstatements in the first version of this amendment, corrected above: the conditions
  on which `lr_cut` had an MCC of 0, the offsets of `hcbr_cut`, and S3, on which no reviewer
  reported anything against it.
- One test passed for another reason than the one it names; it is corrected.
- What it saw in the quick run at `cb0e51e`: 6 cuts of 128 marked by the first version of the
  rule (`lr_cut` on the four conditions of `cut` at t = -3 and t = 3, `nb_cut` on `copies`
  with 100 copies, `hcbr_cut` on `xor` with sets, the last one wrongly), and none on the two
  made-up tables.
