# Protocol: order ladder

Written and committed before any run with the seeds below. The run, its report and what the
report allows one to say are added afterwards, without changing this file other than under
"Amendments".

## Question

`HCBRClassifier` scores a case by a sum of one weight per cell of the case. The stress benchmark
of `experiments/stress` found it at chance where the label is "exactly one of two features", and
0.050 of area under the ROC curve below gradient-boosted trees on the mean of 30 datasets.

Does a read that counts what a case shares with each stored case at a higher order of
interaction do better on the same cells, and how far from boosted trees does it land?

The study measures. It takes no decision on the defaults of the classifier.

## The read

A case is a set of cells. For a case to answer and a stored case, `k` is the number of cells
they share. A stored case of class 1 adds `phi(k)` to `V1`, one of class 0 adds it to `V0`, and
the score of the case to answer is `log V1 - log V0`. Nothing is fitted: the stored cases are
training cases, and a stored case can be added or removed without touching the others.

Two cases that share `k` cells share `C(k, d)` sets of `d` cells. The profile `phi` therefore
sets the order of the interactions the vote can express:

| profile | `phi(k)` | orders |
| --- | --- | --- |
| `kv1` | `k` | 1 |
| `kv2` | `k + rho C(k, 2)` | 1 and 2 |
| `kv3` | `k + rho C(k, 2) + rho^2 C(k, 3)` | 1 to 3 |
| `kvA` | `sum over d of rho^(d-1) C(k, d) = ((1 + rho)^k - 1) / rho` | all |
| `knn` | the share of class 1 among the stored cases that share the most cells | rival |

At `rho = 0` every profile is `kv1`. One number, `rho`, says how much an order counts next to
the order below. `ladder_kernel.order_weights` is the function that holds this choice.

Each profile chooses its `rho` among 16 values from 0 to 100 (`ladder_kernel.RHOS`), and `knn`
its number of neighbours among 1, 3, 10, 30, 100, 300, by the area under the curve of stored
cases each answered by the other stored cases. Of several best settings, the first listed, which
is the simplest.

### Cells

On a table, three families of cells, all from the encoder of the stress benchmark (16 intervals
for a column of numbers with more than 16 values), learned on the training rows:

- `s`: the sets HCBR itself is given. One cell a column: its category or its interval.
- `t`: every column is worth 15 cells. Two rows share all 15 in a column of categories when
  they have the same category. In an ordered column, each rank is written as its side of 15
  boundaries spread between the ranks, so two rows share 15 minus the distance of their
  positions. A column is ordered when it holds numbers.
- `tw`: as `t`, each column counted from 1 to 4 times by its merit. The merit of a column is how
  well it orders the training cases alone, each case scored by the cases of the other four
  fifths with the same code (`ladder_methods.merits`). A column of merit 0 counts once: a column
  that says nothing alone may say something with another.

A missing value shares nothing, as in the stress benchmark: it gives no feature there either.
Each family is the number of features two sets share, with repeated features for the weights,
so every profile is a positive semi-definite kernel on sets.

On the made-up problems, whose cases are sets already: `s`, the features shared, and `sw`, each
feature counted from 1 to 4 times by its merit as a column of two values, present and absent.

An arm is a family and a profile: `tw_kvA`, `s_kv1`, and so on. The arm the predictions are
about is `tw_kvA`.

### Stored cases

The stored cases are the first 10,000 training cases in the order given, which is drawn for
each fold. A setting is chosen on the first 2,000 of them. The cells and the merits come from
all the training cases. A dataset with more than 15,000 rows is therefore answered from a
sample of its training rows, and the report says which.

### Solved strengths

The vote gives each stored case the strength +1 or -1 of its class. `tw_kvA_ridge` solves the
strengths: a ridge regression of the classes on the kernel of `tw_kvA` at the `rho` that arm
chose, scaled so that a case with itself gives 1, with a penalty chosen among 10, 1, 0.1, 0.01
and 0.001 by the area under the curve of the stored cases, each answered by the regression
fitted without it. It is run where a fold has at most 3,000 training rows: 10 datasets.

## What is known of the read

Search of 25 December 2026, by a helper whose references were then checked at Crossref for the
five named here. What each paper contains is as the helper read it, not read again.

- The vote with `kvA` on one cell a column is, up to a constant, a product kernel that depends
  on the number of columns two rows disagree on, with one parameter. This is the kernel method
  of Aitchison and Aitken for binary data ("Multivariate binary discrimination by the kernel
  method", Biometrika 63, 1976, doi:10.1093/biomet/63.3.413) and the multiplicative rule of the
  context model of Medin and Schaffer ("Context theory of classification learning",
  Psychological Review 85, 1978, doi:10.1037/0033-295X.85.3.207).
- `2^k` and the sum of `C(k, d)` up to a degree are the Boolean kernels of Khardon, Roth and
  Servedio ("Efficiency versus Convergence of Boolean Kernels for On-Line Learning Algorithms",
  JAIR 24, 2005, doi:10.1613/jair.1655). A parameter that shrinks the longer conjunctions is
  quoted by Polato, Lauriola and Aiolli ("A Novel Boolean Kernels Family for Categorical Data",
  Entropy 20, 2018, doi:10.3390/e20060444).
- Weights per degree learned from data are in Lauriola, Polato and Aiolli ("Learning deep
  kernels in the space of monotone conjunctive polynomials", Pattern Recognition Letters 140,
  2020, doi:10.1016/j.patrec.2020.10.013), for a support vector machine.

So the read is not a new method. The search found no comparison of this family with boosted
trees on a current suite of datasets, which is what this study adds, with the reading of `rho`
as the weight of an order.

## What was already seen

- The results of the stress benchmark, on the same datasets and at the same seeds, for the arms
  this study runs again: `hcbr`, `hcbr_cv`, `nb`, `lr`, `lr_raw`, `gbt`. The two groups of
  datasets below are cut on those results.
- No vote, no tuned tree and no CatBoost model was scored on a dataset of the benchmark. The
  timing pass (`ladder_run.py --timing`, seed 7000, one split of each dataset) computes no
  score.
- `ladder_run.py --quick`, on made-up tables of 240 rows with seeds of its own: its scores were
  seen and say nothing about a dataset.
- Two families of made-up problems at full size with seed 9000, which is not a seed of this
  protocol. One draw each, scores seen:
  - exclusive or, table encoding: `s_kv1` 0.500, `s_kv2` 0.514, `s_kv3` 0.528, `s_kvA` 0.851,
    `s_knn` 0.842, `gbt` 1.000. Set encoding: `s_kv2` 0.699, `s_kvA` 0.722, `s_knn` 0.741.
  - label noise at 30 % of flipped labels: `s_kv1` 0.939, `s_kvA` 0.937, `hcbr` 0.746, `lr`
    0.940, `sw_kvA` 0.921.

  Predictions M1 to M6 were written after these draws, and their thresholds come from them. The
  plan before any code said "a read of order 2 or more solves the exclusive or". The draw says
  otherwise and M2 and M4 now predict the opposite: among 200 columns of which two matter, every
  pair of rows shares most cells, a profile of low order barely tells a near case from a far
  one, and only a steep profile leaves chance.
- A defect found on these draws and fixed before any dataset was scored: the merit of a column
  was first computed by leaving one case out, which scores every column of few values as
  useless. It is now computed across five parts of the training cases.

## Datasets and made-up problems

The 30 binary datasets of TabArena, as the stress benchmark lists and checks them
(`experiments/stress/datasets.toml`), with its folds: three folds a repetition, stratified, the
training rows of a fold in an order drawn for that fold.

Two groups, cut on the results of the stress benchmark by the area under the curve of `gbt`
minus that of the better of `lr` and `lr_raw`:

- **Interaction-heavy** (7), at least 0.02: churn, customer_satisfaction_in_airline,
  hazelnut-spread-contaminant-detection, in_vehicle_coupon_recommendation, jm1,
  online_shoppers_intention, polish_companies_bankruptcy.
- **Linear-enough** (18), at most 0.005: APSFailure, Amazon_employee_access, Diabetes130US,
  E-CommereShippingData, Fitness_Club, HR_Analytics_Job_Change_of_Data_Scientists,
  Is-this-a-good-customer, NATICUSdroid, bank-marketing, blood-transfusion-service-center,
  coil2000_insurance_policies, credit-g, credit_card_clients_default, diabetes, heloc,
  kddcup09_appetency, qsar-biodeg, seismic-bumps.

Five datasets are in neither group.

Made-up problems, from `stress_synthetic.py` at its full sizes (2,000 cases to learn from,
10,000 to answer, 200 features): `xor` in its two encodings, `label_noise` at its five shares
of flipped labels, and `cut`.

## Arms

On the datasets:

| arm | what it is |
| --- | --- |
| `hcbr`, `hcbr_cv`, `nb`, `lr`, `lr_raw`, `gbt` | the arms of the stress benchmark, answered by its code |
| `gbt_tuned` | LightGBM with a setting and a number of trees chosen on held-out rows |
| `cat` | CatBoost as it comes |
| `s_`, `t_`, `tw_` with `kv1`, `kv2`, `kv3`, `kvA`, `knn` | the 15 votes |
| `tw_kvA_ridge` | the solved strengths, on 10 datasets |

`gbt_tuned`: a fifth of the training rows is held out. Ten settings, the default first and nine
drawn (learning rate from 0.02 to 0.2, leaves from 4 to 128, rows in a leaf from 2 to 64, share
of columns from 0.4 to 1, share of rows from 0.6 to 1, L2 penalty from 0.001 to 10), each grown
until the loss on the held-out rows has not improved for 50 trees, at most 1,000. The setting of
the best area under the curve there is fitted again on all the training rows with the number of
trees it stopped at. This is a tuned model on one machine-hour scale, not the tuned and
ensembled entries of the TabArena leaderboard.

On the made-up problems: `hcbr`, `hcbr_0`, `nb`, `lr`, `gbt` of the stress benchmark, and the
10 votes `s_` and `sw_`.

A line of an arm of the stress benchmark, at a seed it also ran, must be the line it wrote. The
report counts those that are.

## Left out, and why

- **Size corrections.** The plan listed three ways to correct the overlap for the size of a
  case. In a vote that divides `V1` by `V0`, the size of the case to answer cancels, and on a
  table every case has the same number of cells up to its missing values. They are left to the
  study of sets of unequal sizes.
- **A weight per order learned freely.** One `rho` is the default; free weights are an ablation
  for a later study, once this one says whether the order matters at all.
- **Logistic regression with pairs of cells.** It belongs with the study of explicit
  conjunction cells, where pairs are the cells.
- **A random forest, an explainable boosting machine, neural networks.** The forest was below
  the boosted trees in the stress benchmark. The others are not installed in this environment.
- **A cell for a missing value.** Votes, `hcbr`, `nb` and `lr` all see a missing value as no
  feature. The boosted trees see it natively, which is part of their advantage on the datasets
  with many missing cells.

## Repetitions and statistics

- Seeds: those of the stress benchmark. On the datasets, 2000 to 2009 for the noise repetitions
  and 3000 to 3009 for the decision repetitions; on the made-up problems, 4000 to 4009 and 5000
  to 5009. A repetition is three folds, so an arm has 60 fits on a dataset.
- A value is the mean of the area under the curve over the three folds of a repetition. The
  value of a group of datasets is the mean of the values of its datasets.
- A difference between two arms is the mean over the decision repetitions of their paired
  difference. Its standard error comes from the standard deviation of the same difference over
  the noise repetitions, which are not used for anything else. It is **resolved** when it is at
  least 3 standard errors from zero and at least 0.01.
- The area under the curve is the metric. The MCC of a vote is given with the cut at `V1 = V0`,
  which answers the more frequent class on unbalanced data; no prediction is about it.

## Predictions

On the datasets, in area under the curve, for the mean of the group named:

| | prediction |
| --- | --- |
| T1 | Interaction-heavy: `tw_kvA` is at least 0.02 above `tw_kv1`, resolved. |
| T2 | Interaction-heavy: `tw_kvA` closes at least half of the gap from `lr` to `gbt_tuned`. |
| T3 | Linear-enough: `tw_kvA` is at most 0.005 below `lr`. |
| T4 | All: `tw_kvA` is at least 0.01 above `tw_knn`, resolved. |
| T5 | All: `tw_kvA` is at least 0.02 above `hcbr`, resolved. |
| T6 | All: `tw_kvA` is at most 0.01 below `gbt`. |
| T7 | The 10 small datasets: `tw_kvA_ridge` is at least 0.005 above `tw_kvA`, resolved. |
| T8 | All: `t_kvA` is at least 0.005 above `s_kvA`. |
| T9 | All: `tw_kvA` is not below `t_kvA`. |

T2, T3, T4, M1 and M5 are the predictions of the plan as it was approved; the others were added
when this protocol was written. T3 and T6 are the most likely to fail: a vote smooths where a
regression extrapolates, and the trees read missing values and every training row.

On the made-up problems, for the mean over the decision repetitions:

| | prediction |
| --- | --- |
| M1 | Exclusive or, table encoding: `s_kv1` is between 0.45 and 0.55, `s_kvA` at least 0.70. |
| M2 | Exclusive or, table encoding: `s_kv2` and `s_kv3` are below 0.60. |
| M3 | Exclusive or, set encoding: `s_kvA` is at least 0.60. |
| M4 | Exclusive or, table encoding: `s_kvA` is at least 0.05 below `gbt`. |
| M5 | 30 % of the labels flipped: `s_kvA` is at most 0.01 below `s_kv1`. |
| M6 | 30 % of the labels flipped: `s_kvA` is at least 0.05 above `hcbr`. |

M1 is the gate of the plan: a read of every order must leave chance where a read of one order
cannot.

## What the report gives beyond the predictions

- The mean of every arm on all the datasets and on each group, and its MCC.
- The ladder: each profile minus `kv1` on the same cells, in each family and each group.
- `tw_kvA` minus each bar, in each group.
- Dataset by dataset: the bars, `tw_kv1`, `tw_kvA`, `tw_knn`, and the median `rho` chosen.
- Every condition of the made-up problems.

## Running it

    uv sync --group dev --group experiments
    python experiments/order_ladder/ladder_run.py --jobs 4 --checkpoint <a directory outside the tree>
    python experiments/order_ladder/ladder_report.py

The full run starts from a clean commit and refuses otherwise. Before it: an independent review
of the code. After it and before any verdict is recorded: an independent review of the results.

## Cost

The timing pass before this commit, on one process: 1,513 seconds for one split of each of the
30 datasets, of which 731 for `cat`, 528 for the votes, 109 for `gbt_tuned`, 85 for `lr_raw`, 30
for `lr`, 23 for `hcbr_cv` and 8 for `gbt`. The votes cost the most on the widest tables:
163 seconds on APSFailure (170 columns), 136 on kddcup09_appetency (212) and 106 on Bioresponse
(1,776). The full run is 60 such passes: about 25 hours of one processor. The same pass is run
again at the commit of the full run and kept with its results.

## Amendments

None.
