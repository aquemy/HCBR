# Order ladder: reads of higher interaction order on the cells of HCBR

HCBR scores a case by a sum of one weight per cell. Does a read of the stored cases that counts
the pairs, the triples or all the sets of cells two cases share do better, and how far from
boosted trees does it land? Two reads are measured: one that solves a strength for each stored
case, on which the order of interaction is tested, and a vote that fits no strength. The study
measures; it takes no decision on the defaults. Neither read is a new method (the protocol names
what each one is in the literature): what is new here is the comparison.

## Outcome

**Letting the score use pairs of cells recovers, at 3,000 stored cases, about what boosted trees
gain from interactions; the read is ahead of tuned trees on the small datasets and behind them
on every larger one.** The 30 datasets, the folds and the seeds are those of the stress
benchmark. Mean area under the ROC curve (AUC) over the datasets:

| Arm | What it is | Rows it learns from | Mean AUC |
|---|---|---|---:|
| `hcbr` | HCBR, one epoch | all | 0.781 |
| `tw_kvA` | the vote, all orders, weighted columns | at most 10,000 stored | 0.820 |
| `t_kv1_ridge` | the solved read, order 1 | at most 3,000 | 0.819 |
| `t_kv2_ridge` | the solved read, order 2 | at most 3,000 | 0.825 |
| `t_kvA_ridge` | the solved read, all orders | at most 3,000 | 0.827 |
| `lr_3k`, `lr` | logistic regression on the sets HCBR reads | 3,000, all | 0.811, 0.824 |
| `gbt_tuned_3k`, `gbt_tuned` | LightGBM, tuned | 3,000, all | 0.821, 0.840 |
| `cat` | CatBoost at its defaults | all | 0.846 |

Of the eighteen predictions written before the run, fourteen held (L1 to L5, C1, B1, B5, M1 to
M6) and four did not (C2, B2, B3, B4). The four are about the vote.

## What the results say

Counts such as 7/0 are datasets where the first arm is above and below the second. The figures
are in [RESULTS.md](RESULTS.md); those by dataset are in its section "Across the datasets".

**The order of the interactions (the solved read on ordered cells, at most 3,000 stored cases)**

- On the seven datasets where default LightGBM was at least 0.02 above logistic regression in
  the stress benchmark, order 2 adds 0.020 to order 1 (L1). It is above on all seven, but the
  mean is that of four datasets, which gain 0.019 to 0.046 (churn, in_vehicle_coupon_recommendation,
  customer_satisfaction_in_airline, hazelnut-spread-contaminant-detection); the three others
  gain 0.003 to 0.005, under the 0.01 of the prediction.
- There, all orders add 0.0229 to order 1, where tuned trees add 0.0237 to trees of one split on
  the same rows (L3). By dataset the read gains more than the trees do on five and less on two
  (0.005 against 0.020 on polish_companies_bankruptcy). Over the 30 datasets the two gains go
  together (rank correlation 0.77).
- Orders above 2 add little: 0.003 on those seven datasets and 0.001 over the 30 (17/13).
  Bioresponse is the exception, with 0.014.
- On the 18 datasets where logistic regression was within 0.005 of LightGBM, order 2 costs
  nothing (+0.002, L2).
- On made-up additive problems the orders above 1 change nothing (at most 0.0005). On an
  exclusive or, order 1 is at chance (0.4996) and order 2 at 0.991 (M1).
- The ordered cells are worth 0.010 over one cell per column (L4, 27/3), and solving the
  strengths 0.024 over the vote on the same stored cases (29/1; L5 is the same with weighted
  columns, 0.017).

**The solved read against the other methods**

- On the 10 datasets with at most 3,000 training rows, where every arm learns from the same
  rows, `t_kvA_ridge` is 0.020 above logistic regression (9/1), 0.010 above tuned LightGBM (9/1)
  and 0.004 above CatBoost (8/2).
- On the 20 larger datasets it keeps 3,000 rows. Against tuned LightGBM on those same rows it is
  level (+0.004 in mean, 0.000 in median, 10/10). Against the methods that learn from all the
  rows it is 0.006 below logistic regression (9/11), 0.025 below tuned LightGBM and 0.031 below
  CatBoost, and below both on all 20.
- On the seven interaction-heavy datasets it ends 0.005 below tuned LightGBM on the same rows
  (3/4).
- B5 held (the read with weighted columns is 0.017 above default LightGBM on 3,000 rows), but
  against the weakest of the trees: 100 trees whatever the data, below logistic regression on
  the linear-enough datasets.

**The vote**

- With all orders it is 0.040 above `hcbr` on the same cells of information (B1, 30/0), and
  0.038 above its own order 1 (C1). For a vote the profile is a bandwidth: it says how fast a
  stored case stops counting as it shares less, and is no order of interaction.
- It is 0.005 above nearest neighbours on the same overlap (20/10), where 0.01 was predicted
  (C2).
- It does not reach logistic regression on the linear-enough datasets (0.009 below, B2), closes
  a quarter of the gap to tuned trees on the interaction-heavy ones where half was predicted
  (B3; two datasets close it, four close nothing), and is 0.011 below default LightGBM (B4, 8/22).

**Seconds**

- For one split of each of the 30 datasets, the reads take 1,424 s together, tuned LightGBM on
  3,000 rows 25 s and on all rows 111 s, CatBoost 741 s. A solved read tries 64 settings on
  three parts of its stored cases.

## What they do not say

- **Not that the read beats tuned trees at equal rows.** Over the 30 datasets `tw_kvA_ridge` is
  0.007 above `gbt_tuned_3k`, and two datasets make that mean: kddcup09_appetency (+0.106) and
  Amazon_employee_access (+0.050), where tuned trees on 3,000 rows fall below logistic
  regression on the same rows. Without them it is 0.002, and the count is 18/12.
- **Not that `tw_kvA_ridge` is a method of 3,000 rows.** The weights of its columns are fitted on
  the classes of all the training rows. Where there are no other rows the weights lower it
  (0.001 below `t_kvA_ridge` on the 10 small datasets); where there are, they raise it (+0.004,
  and +0.028 on kddcup09_appetency). Comparisons at equal rows are those of `t_kvA_ridge`.
- **Nothing on a solved read with more than 3,000 stored cases.** Its cost grows with the cube
  of that number. Whether the deficit on the larger datasets is the rows or the read was not
  measured.
- **The z of the report is not evidence about other datasets.** It measures how a mean over
  these 30 datasets moves when their rows are shuffled and split again. Counted once each, the
  seven interaction-heavy datasets give L1 a 95 % interval of 0.009 to 0.032 (from resampling
  the datasets, computed by the review).
- **The groups were drawn from results on these same datasets.** The interaction-heavy group is
  the one with room above a logistic regression, which favours L1; the trees of one split guard
  L3 against it. "Linear-enough" means that default trees were not ahead, not that there is no
  interaction: tuned trees gain 0.004 to 0.011 from interactions on four of those datasets, and
  the read gains as much.
- **The chosen `rho` measures nothing.** For order 2 the choice spreads over the eight values
  about evenly, and takes all eight on 16 datasets.
- **The tuning is not even.** A solved read tries 64 settings on three parts of 3,000 rows, the
  tuned trees 10 settings on one held-out fifth, CatBoost and `gbt` none.
- **Nothing on noise in favour of the reads.** With 30 % of the labels flipped they stay with
  logistic regression (0.948) and far above `hcbr` (0.744, M6), but untrained HCBR (`hcbr_0`,
  0.980) is above them all.
- **MCC is not to be read for these arms.** Without a chosen cut, a vote of order 1 answers a
  single class on 90 % of the folds, and a solved read on 24 %.
- **Some figures of this file are not in the protocol** and were computed after the results were
  seen: everything counted by dataset, the split at 3,000 training rows, the correlation of the
  two gains, and `t_kvA_ridge` in place of `tw_kvA_ridge` against the bars.

## How it was checked

- **Before the run**, the protocol and the code were reviewed four times by reviewers who did
  not write them. The first two found that the study could not answer its question as written
  (the order was first tested on the vote, then on cells where it had no power); the third
  found three weaknesses in what the numbers would mean, and the fourth one error in how a
  failed run stops. Each amendment, and what had been seen when it was written, is in the
  protocol. Until the run, no arm of this study was scored on a dataset and no seed of the
  protocol was used.
- **During the run**, the lines of the six arms shared with the stress benchmark were compared
  with its own on the first 55 repetitions, and nothing else was read.
- **After the run**, a reviewer who had seen none of the above recomputed the eighteen
  predictions and the 1,180 cells of the tables from the raw lines with code of its own, and
  found them all. The 12,500 lines of the arms of the stress benchmark are the lines it wrote.
  The sections above follow that review: the split of L1 into four datasets and three, the two
  datasets behind the mean against tuned trees, the labels the weights of the columns see, and
  the reading of B5 are its findings.
- **Changed after the run:** the section "Across the datasets" was added to `ladder_report.py`.
  No other line of the report changed.
- **Recorded by hand:** the run was made from commit `bedcee6` with no uncommitted change, on
  5 processes of a machine shared with other work, in 11.7 hours, with no repetition read from a
  checkpoint. The timing pass was made at commit `0fc8a7c`, which differs from it only in how a
  failed run stops, in a comment and in the protocol.

## Run it again

```
uv sync --group dev --group experiments
python experiments/stress/stress_data.py             # downloads and checks the 30 datasets
python experiments/order_ladder/ladder_run.py --jobs 5 --checkpoint ~/.cache/hcbr-ladder
python experiments/order_ladder/ladder_run.py --timing
python experiments/order_ladder/ladder_report.py
```

## Files

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The questions, the two reads, the arms, the procedure and eighteen predictions. Committed before the run. |
| `ladder_kernel.py` | Profiles, counts of stored cases by level, the vote, the kernel, the cells of a table. |
| `ladder_methods.py` | The arms: the counted and the solved reads, LightGBM tuned and with trees of one split, CatBoost, and the arms of the stress benchmark by its own code. |
| `ladder_run.py`, `ladder_report.py` | The runner and the report. Their tests are in `python/tests/test_order_ladder.py`. |
| [RESULTS.md](RESULTS.md), `results/` | The report and the raw lines of the run. |

The datasets, the folds, the seeds and the made-up problems are those of
[the stress benchmark](../stress/README.md).
