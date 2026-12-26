# Protocol: order ladder

Written and committed before any run with the seeds below. The first version is commit
`b6a400a`. Three independent reviews of the code, each before any run, found what it could not
answer as written; "Amendments" lists what changed and why. No run with the seeds
below was made and no new arm was scored on a dataset before this version. After the run, this
file changes only under "Amendments".

## Question

`HCBRClassifier` scores a case by a sum of one weight per cell of the case. The stress benchmark
of `experiments/stress` found it at chance where the label is "exactly one of two features", and
0.050 of area under the ROC curve below gradient-boosted trees on the mean of 30 datasets.

Two questions, each with its own read of the stored cases:

1. **Order.** With a strength solved for each stored case, does a read that counts the pairs,
   the triples or all the sets of cells two cases share do better than one that counts the cells?
2. **Counting.** With no strength solved, how far does a vote of the stored cases go, and what
   does solving the strengths add to it?

For both: how far from boosted trees do they land, on the same rows and on all of them?

The study measures. It takes no decision on the defaults of the classifier.

## The two reads

A case is a set of cells. For a case to answer and a stored case, `k` is the number of cells
they share. Two cases that share `k` cells share `C(k, d)` sets of `d` cells, and a profile
`phi` adds these up to an order:

| profile | `phi(k)` | orders |
| --- | --- | --- |
| `kv1` | `k` | 1 |
| `kv2` | `k + rho C(k, 2)` | 1 and 2 |
| `kv3` | `k + rho C(k, 2) + rho^2 C(k, 3)` | 1 to 3 |
| `kvA` | `sum over d of rho^(d-1) C(k, d) = ((1 + rho)^k - 1) / rho` | all |

At `rho = 0` every profile is `kv1`. One number, `rho`, says how much an order counts next to
the order below. `ladder_kernel.order_weights` is the function that holds this choice.

### Solved: the ladder of orders

Each stored case `i` has a strength `a_i`, and the score of a case to answer is the sum of
`a_i K(x, x_i)`, where `K` is `phi(k)` divided by one number, its value at the largest `k` a
stored case has with itself. With `kv1` this is one weight per cell, the model of HCBR with its
weights fitted. With `kv2` it is one weight per cell and per pair of cells, and so on: the
profile is the order of the interactions the score can express, whatever `rho` is.

The strengths are those of a ridge regression of the classes, written +1 and -1, around their
mean `m`. The case is answered class 1 where `m` plus the score is above 0; `m` is kept out of
the score, next to which the sums of a steep profile on a wide table would be lost in the last
digits. A read chooses its `rho` among 8 values from 0.00001 to 100 (`kv1` has none) and its
penalty among 8 from 1000 to 0.0001. The stored cases are cut into three parts, the cases of
each class dealt in turn; each setting is fitted on two parts and judged by the area under the
curve on the third, and the first listed of the best mean is then fitted on all the stored
cases. Under the largest penalty a strength is the class of its case less `m`, over the penalty.

An arm is named `family_profile_ridge`. The stored cases are the first 3,000 training cases.

### Counted: the vote

A stored case of class 1 adds `phi(k)` to `V1`, one of class 0 adds it to `V0`, and the score
is `log V1 - log V0`. No strength is fitted: a stored case can be added or removed without
touching the others. `rho`, the cells and the weights of the columns are still chosen on the
training cases.

In a vote the profile is not an order of interaction. With strengths fixed at the class of the
case, a profile only says how much more a near stored case counts than a far one: `kvA` on
ordered cells is a product of Laplace kernels and `rho` its bandwidth. The independent review
showed it on made-up data: the vote of `kv2` stays at chance on an exclusive or that the solved
read of `kv2` answers, and `kvA` beats `kv1` by a wide margin on a table with no interaction at
all. So the counted arms compare a steep profile with a flat one, and `knn`, the share of class
1 among the stored cases that share the most cells, is their rival.

Each profile chooses its `rho` among 16 values from 0 to 100 (`ladder_kernel.RHOS`), and `knn`
its number of neighbours among 1, 3, 10, 30, 100, 300, 1,000 and 3,000. The stored cases are
cut into the same three parts as for a solved read; each of the first 2,000 stored cases is
answered by the stored cases of the two other parts, and the setting of the best mean over the
parts of the area under the curve is taken. Of several best, the first listed, which is the
simplest.

An arm is named `family_profile`. The stored cases are the first 10,000 training cases. Three
arms, `s_kvA_3k`, `t_kvA_3k` and `tw_kvA_3k`, are the same read from the 3,000 stored cases of
the solved reads, with a setting chosen among those.

### Cells

On a table, three families of cells, all from the encoder of the stress benchmark (16 intervals
for a column of numbers with more than 16 values), learned on the training rows:

- `s`: the sets HCBR itself is given. One cell a column: its category or its interval.
- `t`: every column is worth 15 cells. Two rows share all 15 in a column of categories when
  they have the same category. In an ordered column, each rank is written as its side of 15
  boundaries spread between the ranks, so two rows share 15 minus the distance of their
  positions. A column is ordered when it holds numbers. The ranks are those a training row
  has: an interval that holds no training row takes no room.
- `tw`: as `t`, each column counted from 1 to 4 times by its merit. The merit of a column is how
  well it orders the training cases alone, each case scored by the cases of the other four
  fifths with the same code (`ladder_methods.merits`). The column of the largest merit counts 4
  times if that merit is at least 0.1, and less in proportion if not. A column of merit 0 counts
  once: a column that says nothing alone may say something with another.

A missing value shares nothing, as in the stress benchmark: it gives no feature there either.
Each family is the number of features two sets share, with repeated features for the weights,
so every profile is a positive semi-definite kernel on sets.

The ladder of orders is read on `t`. A set of `d` cells is in at most `d` columns, and the
cells of one column already carry every function of that column, so a solved read of order `d`
on `t` is a sum of terms of at most `d` columns each, and of no more. The second review checked
it on a grid of made-up rows, and a test does (`test_order_ladder.py`): the share of the fitted
score that needs more than `d` columns is below 1e-12, with missing cells among the stored rows.

On `s` the same holds, but a pair of columns of 16 intervals is 256 unrelated pairs of cells
under one weight, too many to learn from 3,000 rows: on made-up tables with a product of two
columns of numbers planted in the label, the second review found `s_kv2_ridge` no better than
`s_kv1_ridge` where boosted trees gained 0.04 from the interaction and `t_kv2_ridge` gained
0.04. On `t` neighbouring intervals share their boundaries, and with them their strength. So
`s` is kept as a contrast, with `kv1`, `kv2` and `kvA`, and `tw` with `kv1` and `kvA`.

A row to answer whose value falls in an interval that holds no training row shares, on `s`
too, the cell of the next interval that holds one.

On the made-up problems, whose cases are sets already: `s`, the features shared, and `sw`, each
feature counted from 1 to 4 times by its merit as a column of two values, present and absent.

### Stored cases

The stored cases are the first training cases in the order given, which is drawn for each fold:
10,000 for a counted read, 3,000 for a solved one. The cells and the merits come from all the
training cases. So:

- A counted read is answered from a sample of the training rows on 9 datasets, those with more
  than 15,000 rows, one of which is interaction-heavy (customer_satisfaction_in_airline) and 7
  linear-enough. The report names them and gives every table also for the 21 others.
- A solved read is answered from a sample on 20 datasets.
- `lr_3k`, `gbt_3k`, `gbt_add_3k`, `gbt_tuned_3k`, `lr_10k` and `gbt_10k` are `lr`, `gbt`,
  `gbt_add` and `gbt_tuned` fitted on the same first rows and nothing else. They learn their
  intervals on those rows; a read has its intervals and, for `tw`, the weights of its columns
  from all the training rows, which favours the read a little.

## What is known of the read

Search of 25 December 2026, by a helper whose references were then checked at Crossref for the
five named here. What each paper contains is as the helper read it, not read again.

- The counted read with `kvA` on one cell a column is, up to a constant, a product kernel that
  depends on the number of columns two rows disagree on, with one parameter. This is the kernel
  method of Aitchison and Aitken for binary data ("Multivariate binary discrimination by the
  kernel method", Biometrika 63, 1976, doi:10.1093/biomet/63.3.413) and the multiplicative rule
  of the context model of Medin and Schaffer ("Context theory of classification learning",
  Psychological Review 85, 1978, doi:10.1037/0033-295X.85.3.207).
- `2^k` and the sum of `C(k, d)` up to a degree are the Boolean kernels of Khardon, Roth and
  Servedio ("Efficiency versus Convergence of Boolean Kernels for On-Line Learning Algorithms",
  JAIR 24, 2005, doi:10.1613/jair.1655). A parameter that shrinks the longer conjunctions is
  quoted by Polato, Lauriola and Aiolli ("A Novel Boolean Kernels Family for Categorical Data",
  Entropy 20, 2018, doi:10.3390/e20060444).
- Weights per degree learned from data are in Lauriola, Polato and Aiolli ("Learning deep
  kernels in the space of monotone conjunctive polynomials", Pattern Recognition Letters 140,
  2020, doi:10.1016/j.patrec.2020.10.013), for a support vector machine.

So neither read is a new method. The search found no comparison of this family with boosted
trees on a current suite of datasets, which is what this study adds.

## What was already seen

- The results of the stress benchmark, on the same datasets and at the same seeds, for the arms
  this study runs again: `hcbr`, `hcbr_cv`, `nb`, `lr`, `lr_raw`, `gbt`. The two groups of
  datasets below are cut on those results.
- No read, no tuned tree, no tree of one split and no CatBoost model was scored on a dataset of
  the benchmark. The timing pass (`ladder_run.py --timing`, seed 7000, one split of each
  dataset) computes no score.
- `ladder_run.py --quick`, on made-up tables of 240 rows with seeds of its own: its scores were
  seen and say nothing about a dataset.
- Two families of made-up problems at full size with seed 9000, which is not a seed of this
  protocol. One draw each, scores seen, here with the code of this version:
  - exclusive or, table encoding: `s_kv1` 0.500, `s_kv2` 0.514, `s_kv3` 0.528, `s_kvA` 0.851,
    `s_knn` 0.842; `s_kv1_ridge` 0.501, `s_kv2_ridge` 0.991, `s_kv3_ridge` 0.989, `s_kvA_ridge`
    0.989; `gbt` 1.000. Set encoding: `s_kv2` 0.699, `s_kvA` 0.722, `s_knn` 0.741,
    `s_kv2_ridge` 0.985, `s_kvA_ridge` 0.987.
  - label noise at 30 % of flipped labels: `s_kv1` 0.939, `s_kvA` 0.939, `s_knn` 0.923,
    `sw_kvA` 0.923, `s_kv1_ridge` 0.940, `s_kv2_ridge` 0.940, `s_kvA_ridge` 0.940, `hcbr` 0.746,
    `lr` 0.940.

  Predictions M1 to M6 were written after these draws, and their thresholds come from them.
- The checks of the two independent reviews, on made-up data at seeds of their own, as they
  reported them. First review: on a table whose label adds up three columns with no
  interaction, `tw_kv1` 0.712 and `tw_kvA` 0.829; on an exclusive or, the figures quoted under
  "Counted" above. Second review: the tables with a planted product quoted under "Cells"; on a
  purely additive rule with 4 % of class 1, a solved read without the mean `m` scored 0.905 at
  order 1 and 0.965 at every order, and 0.986 at each order with it.
- The checks of the third review, on made-up data at a seed of its own, as it reported them:
  on wide tables a solved read of a steep profile ranked held-out cases at 0.96 and, once the
  mean was added to its score, scored every case the same; left out and scaled back, `knn` with
  3 neighbours showed 0.554 on noise against 0.503 on fresh cases; on 14 purely additive
  tables of 3,000 rows `gbt_3k` minus `gbt_add_3k` was negative every time, down to -0.034, and
  `t_kv2_ridge` minus `t_kv1_ridge` stayed between -0.0011 and 0.
- A check of this version on made-up tables of 20 columns of numbers and 3,000 rows, seed
  424242, one draw each. With three planted products: `t_kv1_ridge` 0.680, `t_kv2_ridge` 0.838,
  `t_kvA_ridge` 0.841, `s_kv2_ridge` 0.647, `t_kvA` 0.794. With none: every `t_..._ridge` at
  0.767, and at 0.780 with 8 % of class 1.
- Defects found on these draws and fixed before any dataset was scored:
  - The merit of a column was first computed by leaving one case out, which scores every column
    of few values as useless. It is computed across five parts of the training cases.
  - The penalties of the solved read first stopped at 1. With 30 % of flipped labels it then
    scored 0.847 on the draw above, against 0.940 now.
  - The weights of the columns were first relative to the largest merit, whatever it was, so
    that noise alone could give a column four times the weight of another.

## Datasets and made-up problems

The 30 binary datasets of TabArena, as the stress benchmark lists and checks them
(`experiments/stress/datasets.toml`), with its folds: three folds a repetition, stratified, the
training rows of a fold in an order drawn for that fold.

Two groups, cut on the results of the stress benchmark by the area under the curve of `gbt`
minus that of the better of `lr` and `lr_raw`, on the mean of its 20 repetitions:

- **Interaction-heavy** (7), at least 0.02: churn, customer_satisfaction_in_airline,
  hazelnut-spread-contaminant-detection, in_vehicle_coupon_recommendation, jm1,
  online_shoppers_intention, polish_companies_bankruptcy.
- **Linear-enough** (18), at most 0.005: APSFailure, Amazon_employee_access, Diabetes130US,
  E-CommereShippingData, Fitness_Club, HR_Analytics_Job_Change_of_Data_Scientists,
  Is-this-a-good-customer, NATICUSdroid, bank-marketing, blood-transfusion-service-center,
  coil2000_insurance_policies, credit-g, credit_card_clients_default, diabetes, heloc,
  kddcup09_appetency, qsar-biodeg, seismic-bumps.

Five datasets are in neither group.

The name of the first group is a guess: trees can beat a linear model by cutting a column finer
than 16 intervals, with no interaction. `gbt_add`, boosted trees of one split each, adds up one
function per column at the resolution of the trees; `gbt_tuned` minus `gbt_add` is what
interactions add to the trees, and the report gives it for each group and each dataset, and
`gbt_tuned_3k` minus `gbt_add_3k` on the 3,000 stored rows of the ladder. `gbt` and `gbt_3k`,
at their default of 100 trees, do not serve for this: on purely additive made-up tables of
3,000 rows the third review found `gbt_3k` below `gbt_add_3k` every time.

Made-up problems, from `stress_synthetic.py` at its full sizes (2,000 cases to learn from,
10,000 to answer, 200 features): `xor` in its two encodings, `label_noise` at its five shares
of flipped labels, and `cut`.

## Arms

On the datasets, 42 arms:

| arm | what it is |
| --- | --- |
| `hcbr`, `hcbr_cv`, `nb`, `lr`, `lr_raw`, `gbt` | the arms of the stress benchmark, answered by its code |
| `lr_3k`, `gbt_3k`, `lr_10k`, `gbt_10k` | `lr` and `gbt` fitted on the first 3,000 and 10,000 training rows |
| `gbt_add`, `gbt_add_3k` | LightGBM with trees of one split, their number chosen on held-out rows; on all the training rows and on the first 3,000 |
| `gbt_tuned`, `gbt_tuned_3k` | LightGBM with a setting and a number of trees chosen on held-out rows; on all the training rows and on the first 3,000 |
| `cat` | CatBoost as it comes |
| `s_`, `t_`, `tw_` with `kv1`, `kv2`, `kv3`, `kvA`, `knn` | the 15 counted reads |
| `s_kvA_3k`, `t_kvA_3k`, `tw_kvA_3k` | three counted reads from the 3,000 stored cases of the solved reads |
| `t_kv1_ridge`, `t_kv2_ridge`, `t_kv3_ridge`, `t_kvA_ridge` | the ladder of the solved reads |
| `s_kv1_ridge`, `s_kv2_ridge`, `s_kvA_ridge` | the solved reads on one cell a column |
| `tw_kv1_ridge`, `tw_kvA_ridge` | the solved reads on the weighted cells |

`gbt_tuned`: a fifth of the training rows is held out. Ten settings, the default first and nine
drawn (learning rate from 0.02 to 0.2, leaves from 4 to 128, rows in a leaf from 2 to 64, share
of columns from 0.4 to 1, share of rows from 0.6 to 1, L2 penalty from 0.001 to 10), each grown
until the loss on the held-out rows has not improved for 50 trees, at most 1,000. The setting of
the best area under the curve there is fitted again on all the training rows with the number of
trees it stopped at. This is a tuned model on one machine-hour scale, not the tuned and
ensembled entries of the TabArena leaderboard. Its limits: the nine drawn settings are the same
for every dataset at a seed, and one fifth held out is from 100 to 330 rows on the smallest
datasets, so it can fall below the default there.

`gbt_add`: the default setting with two leaves a tree, grown the same way, at most 4,000 trees.

On the made-up problems, 21 arms: `hcbr`, `hcbr_0`, `nb`, `lr`, `gbt` of the stress benchmark,
the 10 counted reads `s_` and `sw_`, and the solved reads `s_kv1_ridge`, `s_kv2_ridge`,
`s_kv3_ridge`, `s_kvA_ridge`, `sw_kv1_ridge`, `sw_kvA_ridge`. A cell there is a feature, so the
ladder is that of `s`. They have 2,000 cases to learn from, so every read stores them all.

A line of an arm of the stress benchmark, at a seed it also ran, must be the line it wrote. The
report refuses the results otherwise.

## Left out, and why

- **Size corrections.** The plan listed three ways to correct the overlap for the size of a
  case. In a vote that divides `V1` by `V0`, the size of the case to answer cancels, and on a
  table every case has the same number of cells up to its missing values. The solved read
  divides by one number and not by the sizes, which would mix the orders where cells are
  missing. They are left to the study of sets of unequal sizes.
- **A weight per order learned freely.** One `rho` is the default; free weights are an ablation
  for a later study, once this one says whether the order matters at all.
- **Logistic regression with pairs of cells.** It belongs with the study of explicit
  conjunction cells, where pairs are the cells. `s_kv2_ridge` is its counterpart here, with a
  squared loss and one penalty for all pairs.
- **A random forest, an explainable boosting machine, neural networks.** The forest was below
  the boosted trees in the stress benchmark. The others are not installed in this environment.
- **A cell for a missing value.** The reads, `hcbr`, `nb` and `lr` all see a missing value as
  no feature. The boosted trees see it natively, which is part of their advantage on the
  datasets with many missing cells. A value never seen in a column of few numbers is read as
  missing too.
- **A solved read on more than 3,000 stored cases.** The solution costs the cube of their
  number. Larger stores need an approximation, which is a study of its own.

## Repetitions and statistics

- Seeds: those of the stress benchmark. On the datasets, 2000 to 2009 for the noise repetitions
  and 3000 to 3009 for the decision repetitions; on the made-up problems, 4000 to 4009 and 5000
  to 5009. A repetition is three folds, so an arm has 60 fits on a dataset.
- A value is the mean of the area under the curve over the three folds of a repetition. The
  value of a group of datasets is the mean of the values of its datasets.
- A difference between two arms is the mean over the decision repetitions of their paired
  difference. Its standard error comes from the standard deviation of the same difference over
  the noise repetitions, which are not used for anything else. It measures the noise of the
  folds on these datasets, not what another set of datasets would give.
- "At least `d` above, by 3 standard errors": the difference is at least `d` and at least 3 of
  its standard errors above zero. "At most `d` below": the difference is at least `-d`.
- "Closes at least half of the gap from a low bar to a high one": the arm is at least at the
  middle of the two, on the mean of the group. "Gains over its first order at least half of
  what the trees gain": the same with each side counted from its own base. A gap or a gain of
  the trees below 0.005 is none, and the prediction then does not hold.
- The area under the curve is the metric. The MCC of a counted read is given with the cut at
  `V1 = V0`, which answers the more frequent class on unbalanced data, and that of a solved read
  where its regression crosses 0, which under a steep profile answers the more frequent class
  everywhere. No prediction is about it.

## Predictions

On the datasets, in area under the curve, for the mean of the group named.

The ladder, on the 3,000 stored cases:

| | prediction |
| --- | --- |
| L1 | Interaction-heavy: `t_kv2_ridge` is at least 0.01 above `t_kv1_ridge`, by 3 standard errors. |
| L2 | Linear-enough: `t_kv2_ridge` is at most 0.005 below `t_kv1_ridge`. |
| L3 | Interaction-heavy: `t_kvA_ridge` gains over `t_kv1_ridge` at least half of what `gbt_tuned_3k` gains over `gbt_add_3k`. |
| L4 | All: `t_kvA_ridge` is at least 0.005 above `s_kvA_ridge`. |
| L5 | All: `tw_kvA_ridge` is at least 0.005 above `tw_kvA_3k`, by 3 standard errors. |

The counted reads, on the 10,000 stored cases:

| | prediction |
| --- | --- |
| C1 | All: `tw_kvA` is at least 0.02 above `tw_kv1`, by 3 standard errors. |
| C2 | All: `tw_kvA` is at least 0.01 above `tw_knn`, by 3 standard errors. |

Against the bars:

| | prediction |
| --- | --- |
| B1 | All: `tw_kvA` is at least 0.02 above `hcbr`, by 3 standard errors. |
| B2 | Linear-enough: `tw_kvA` is at most 0.005 below `lr`. |
| B3 | Interaction-heavy: `tw_kvA` closes at least half of the gap from the better of `lr` and `lr_raw` on each dataset to `gbt_tuned`. |
| B4 | All: `tw_kvA` is at most 0.01 below `gbt`. |
| B5 | All: `tw_kvA_ridge` is at most 0.01 below `gbt_3k`. |

L1 to L3 are the question of order. L1 can fail in two ways the report tells apart: if
`gbt_tuned_3k` gains nothing over `gbt_add_3k` either, 3,000 rows of these datasets hold no
interaction the trees can use, and the group is misnamed at that size; if the trees gain and
the read does not, the read misses what they find. L3 sets the two gains side by side. L2 can
hardly fail: at its smallest `rho` a read of order 2 is one of order 1. It checks that the
choice of `rho` costs nothing, and M5 does the same under noise. L5
compares two reads that differ in two ways at once (strengths solved, and a sum around the
mean of the classes where the vote takes a ratio); it says whether solving helps, not which of
the two does. C1 is about a steep profile against a
flat one, not about an order. B2, B4 and B5 are the most likely to fail: a read smooths where a
regression extrapolates, and the trees read missing values, and in B4 every training row. C2
gives `knn` more neighbours than the first version did, up to every stored case of the ladder.

On the made-up problems, for the mean over the decision repetitions:

| | prediction |
| --- | --- |
| M1 | Exclusive or, table encoding: `s_kv1_ridge` is between 0.45 and 0.55, `s_kv2_ridge` at least 0.90. |
| M2 | Exclusive or, table encoding: `s_kv2` is below 0.60 and `s_kvA` at least 0.70. |
| M3 | Exclusive or, table encoding: `s_kvA` is at least 0.05 below `s_kv2_ridge`. |
| M4 | 30 % of the labels flipped: `s_kvA` is at most 0.01 below `s_kv1`. |
| M5 | 30 % of the labels flipped: `s_kv2_ridge` is at most 0.02 below `s_kv1_ridge`. |
| M6 | 30 % of the labels flipped: `s_kvA` is at least 0.05 above `hcbr`. |

M1 is the gate of the plan: a read of order 2 must answer what a read of order 1 cannot. M2 and
M3 say that a vote does not get there by its profile.

## What the report gives beyond the predictions

- The mean of every arm on all the datasets, on each group and on the 21 datasets whose
  training rows are all stored by a counted read, and its MCC.
- The ladder of the solved reads: each order minus the first on `t`, `s` and `tw`, the trees'
  own gain from interactions on the same rows, the cells, solving against counting, and the
  reads against `lr_3k`, `gbt_add_3k`, `gbt_3k` and `gbt_tuned_3k`, in each group.
- The counted reads: each profile minus `kv1` on the same cells, in each family and each group.
- `tw_kvA` minus each bar, in each group, and what interactions and tuning add to the trees.
- Dataset by dataset: the bars, the ladder, and the median `rho` and penalty chosen.
- Every condition of the made-up problems.

## Running it

    uv sync --group dev --group experiments
    python experiments/order_ladder/ladder_run.py --jobs 4 --checkpoint <a directory outside the tree>
    python experiments/order_ladder/ladder_report.py

The full run starts from a clean commit and refuses otherwise. The report refuses results whose
lines, repetitions, folds or record of the run are not those of this protocol. Before the run:
an independent review of the code. After it and before any verdict is recorded: an independent
review of the results.

## Cost

The timing pass (`ladder_run.py --timing`, no score kept) at commit `0fc8a7c`, on one process:
2,518 seconds for one split of each of the 30 datasets, of which 1,424 for the reads, 741 for
`cat`, 111 for `gbt_tuned`, 87 for `lr_raw`, 31 for `lr`, 28 for `gbt_add`, 25 for
`gbt_tuned_3k` and 23 for `hcbr_cv`. The widest tables cost the most: 433 seconds on
kddcup09_appetency (212 columns), 326 on APSFailure (170), 264 on Diabetes130US and 221 on
Bioresponse (1,776). The full run is 60 such passes, about 42 hours of one processor, and the
made-up problems. The commit of the run differs from `0fc8a7c` only in how a run that fails
stops, in a comment and in this file; the timing is kept with the results.

## Amendments

### 1. After the independent review of the code, before any run (25 December 2026)

The review found the arithmetic of the vote, the cells, the reuse of the arms of the stress
benchmark and the separation of training and held-out rows correct. It found the following,
and this version answers each. Nothing had been run with the seeds of the protocol.

1. **The ladder of the first version measured how steep a profile is, not an order of
   interaction.** The first version ran the ladder `kv1` to `kvA` on the vote and solved the
   strengths for `tw_kvA` alone, on 10 datasets. The ladder is now on the solved read, on the
   cells `s` (amendment 2 moves it to `t`), on every dataset from 3,000 stored cases.
   Predictions T1 to T9 became L1 to L5, C1,
   C2 and B1 to B5, and M1 to M6 were rewritten: M1, the gate, is now about the solved reads.
   `gbt_add` was added to check the name of the interaction-heavy group.
2. **The choice of `rho` by leaving a case out was biased against flat profiles.** The class of
   the case left out lost one vote, which a flat profile turned into a ranking by class: 0.144
   of area under the curve on made-up noise, against 0.496 on fresh cases. The vote of that
   class is now scaled back to all its cases. The solved reads choose on held-out stored cases
   and not by leaving one out.
3. **The prediction on the solved strengths was not tested as stated, and its penalty stopped at
   the edge of its list.** The statistic of each prediction is now written out above and the
   report computes that. The solved read chooses its own `rho`, its penalties go from 1000 to
   0.0001, and `s_kvA_3k` and `tw_kvA_3k` are the counted reads on its rows.
4. **The 10,000 stored cases confounded the comparisons with the bars.** `lr_10k`, `gbt_10k`,
   `lr_3k` and `gbt_3k` are fitted on the stored rows, and the report names the datasets
   answered from a sample and gives every table without them.
5. **The checks of the report were weaker than those of the stress benchmark.** It now checks
   the folds, the conditions and sizes of the made-up problems, the record of the run, and that
   every line of an arm of the stress benchmark is the line it wrote, and refuses otherwise.
6. **A column of numbers that are mostly one value lost its scale.** The positions of an ordered
   column are now those of the ranks a training row has.
7. **Two rows with the same cells could get scores that differ in the last digits, depending on
   the batch.** The scores of a vote are rounded to 9 decimals.
8. Smaller points: the weights of the columns no longer amplify merits that are all small; B3
   takes the better of the two logistic regressions on each dataset, as the groups do; "nothing
   is fitted" became "no strength is fitted"; the timing pass runs in a process of one thread,
   as the run does.

Not changed, and known: `gbt_tuned` stops on the loss and chooses on the area under the curve;
the solved read lands on its smallest penalty on the exclusive or, which has no noise.

### 2. After the second independent review of the code, before any run (25 December 2026)

The second review, of the version of amendment 1 (commit `1528323`), found the model classes,
the cells, the additive trees and the report correct, and the following. Nothing had been run
with the seeds of the protocol.

1. **The ladder on `s` could not see an interaction between two columns of numbers**, and the
   reason given for not reading it on `t` was wrong. The ladder is now `t_kv1_ridge` to
   `t_kvA_ridge`, and L1 to L4 are stated on it. "Cells" gives the argument and the check.
2. **Without the mean of the classes, a higher order gained on a purely additive rule** where
   the classes are unbalanced, by fitting the constant. The strengths are solved around the
   mean.
3. **The high bar of L3 was not a gap of interaction at 3,000 rows.** `gbt_add_3k` was added and
   L3 compares the gain of the read over its first order with that of the trees over it.
4. **`knn` was not a fair rival**: left out, many neighbours ranked the cases by class, and 300
   neighbours were too few for 10,000 stored cases. Its neighbours are scaled back as the votes
   are, and 1,000 and 3,000 are listed.
5. **The third of the stored cases a solved read chose on was small and held few cases of a
   rare class.** The choice is on three parts with each class dealt in turn.
6. **Dividing the kernel by the sizes of the two cases mixed the orders where cells are
   missing.** The kernel is divided by one number.
7. **The report checked fewer fields of the record of the run than amendment 1 said.** It checks
   the lists of settings, the folds and the list of datasets, and refuses a record without them.
8. **A run with one job fitted in the process that had loaded the libraries**, whose number of
   threads could differ from that of the stress benchmark. Every repetition runs in a process
   started for it.
9. Smaller points: the scores of a solved read are rounded to 12 significant digits, so that a
   case is scored the same in any batch; the groups of datasets are said to be cut on 20
   repetitions; the two columns `rho` of the report are named.

Not changed, and known: a row to answer in an interval with no training row shares the next
cell on `s`; the nine drawn settings of `gbt_tuned` are the same for every dataset at a seed.

### 3. After the third independent review of the code, before any run (25 December 2026)

The third review, of the version of amendment 2 (commit `4aefe21`), found no error that would
make the numbers wrong, checked the claim on the orders with a decomposition of its own, and
found the following. Nothing had been run with the seeds of the protocol.

1. **A solved read could be chosen on a ranking that its score could not hold.** The choice was
   judged on the sum of the strengths, and the score was that sum plus the mean of the classes,
   in which the sums of a steep profile on a wide table disappear. The score is now the sum, and
   the mean is used for the class only.
2. **Scaled back, `knn` with few neighbours still saw the class of the case left out**, through
   the ties it broke. No case is left out any more: the counted reads choose their setting on
   held-out parts of the stored cases, as the solved reads do, and amendments 1.2 and 2.4 no
   longer describe the code.
3. **`gbt_3k` minus `gbt_add_3k` was not what interactions add to the trees at 3,000 rows**:
   one has 100 trees whatever happens, the other a number chosen on held-out rows. `gbt_tuned_3k`
   was added and L3 is stated on it.
4. **L3 and B3 held on a gap of any size.** A gap below 0.005 is now none.
5. **A repetition that failed was reported only once every other had run.** A failure is now
   raised at once and the repetitions that wait are not started; those already handed to a
   process finish, and what was done before the failure is kept. A fourth review, of this
   amendment alone, found the first attempt at this did not stop anything, and checked the
   rest of the amendment by running it.
6. Smaller points: the MCC of a solved read is said to be of little use; L2 and M5 are said to
   be hard to fail; the description of the largest penalty was corrected.

Not changed, and known: a counted read chooses its setting against two thirds of the stored
cases and answers with all of them, which matters most for the number of neighbours of `knn`;
on a rare class the choice rests on few cases of it in each part.
