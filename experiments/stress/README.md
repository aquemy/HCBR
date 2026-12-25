# Stress benchmark: HCBR on current tabular datasets and on made-up problems

How does `HCBRClassifier` compare with the methods used on tables today, and which of its
assumptions break first? The study measures; it takes no decision on the defaults.

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The question, the arms, the procedure and ten predictions, with three amendments. Committed before the run. |
| [RESULTS.md](RESULTS.md) | Every number, written by `stress_report.py`. Not edited by hand. |
| `results/` | One line per dataset or made-up problem, repetition, fold and arm (37,700 lines), the partitions, the timing pass and what produced them. |
| `datasets.toml` | The 30 datasets, with their OpenML id, version, size and licence. |
| `stress_run.py`, `stress_methods.py`, `stress_data.py`, `stress_synthetic.py`, `stress_report.py` | The runner, the arms, the datasets, the made-up problems and the report. Their tests are in `python/tests/test_stress_benchmarks.py`. |
| This file | What the results allow one to say, written by hand after the reviews below. |

## Outcome

**On this benchmark HCBR is not competitive.** The 30 datasets are the binary ones of
TabArena-v0.1, with folds drawn here and every method at its defaults; HCBR is version 0.2.0
with 16 intervals per column of numbers. Mean area under the ROC curve (AUC) over the datasets:

| Arm | What it is | Mean AUC |
|---|---|---:|
| `hcbr` | HCBR, one epoch | 0.781 |
| `nb` | naive Bayes on the sets of features HCBR reads | 0.797 |
| `lr` | logistic regression on the same sets | 0.824 |
| `rf` | random forest on the columns | 0.825 |
| `gbt` | LightGBM on the columns | 0.831 |

Of the ten predictions written before the run, six held (T1, T2, T4, S1, S3, S6) and four did
not (T3, S2, S4, S5).

## What the results say

A difference is *resolved* when its mean is at least 0.01 and at least 3 standard errors from
zero. Counts are datasets out of 30.

**Against other methods, in AUC**

- LightGBM is resolved above `hcbr` on 23 and below on 2 (mean difference 0.051); the random
  forest on 23 and 3. Among `hcbr`, `nb`, `lr`, `lr_raw`, `rf` and `gbt`, `hcbr` is last or
  second to last on 28 datasets.
- Logistic regression on the same sets is resolved above `hcbr` on 28 and never below. On the
  two others it is also above, by less than 0.01. The input and the form of the model are the
  same in both arms (one weight per feature, summed), so this deficit is not the encoding and not
  the absence of interactions.
- On average `lr` closes 86 % of the gap in mean AUC between `hcbr` and `gbt`. The share differs
  by dataset: its median is 81 % on the 23 datasets where `gbt` is resolved above `hcbr`, and it
  is under half on five of them. `lr` and `gbt` themselves differ on 17 datasets, 6 for `lr`.
- Naive Bayes on the same sets is resolved above `hcbr` on 19 and below on 3.
- `hcbr` is resolved above LightGBM on seismic-bumps and kddcup09_appetency, and above the
  random forest on those two and coil2000_insurance_policies. The three have a rare class (1.8 %
  to 6.6 % of the cases) and are datasets where logistic regression is resolved above the random
  forest; `hcbr` stays resolved below `lr` on all three.

**Settings of HCBR**

- One epoch against none: resolved better on 17, worse on 5 (mean +0.025 AUC). Five epochs
  against one: better on 5, worse on 17.
- The two support policies differ by less than 0.01 AUC on 29 datasets.
- 16 intervals against one feature per distinct number: resolved better on 16, never worse (T4,
  which asked for 15; with the two sets of seeds exchanged the count is 14). Neither 4 nor 64
  intervals is better than 16 on balance.
- Choosing intervals and epochs on inner folds (`hcbr_cv`) gains 0.013 AUC on average, resolved
  on 13 and never resolved worse, and is still resolved below LightGBM on 22.

**Answers, in Matthews correlation coefficient (MCC)**

- A cut chosen on the training rows does not help HCBR (T3 failed: resolved on 3 of the 15
  unbalanced datasets, where 8 were predicted). Its cut at a support of 0 already answers class 1
  about as often as the class occurs. The same choice helps logistic regression on all 15.
- With the cut chosen the same way on both sides, `hcbr_cut` is resolved below `lr_cut` on 29,
  below `gbt_cut` on 26 and below `nb_cut` on 21, and above them on 0, 1 and 5. Leaving out the
  two datasets where a cut is misplaced by the rule of the protocol changes none of this.

**The partition**

- At least 93 % of the elements hold a single feature on 27 datasets, and all of them on 11.
  The exceptions are kddcup09_appetency (48 %), blood-transfusion-service-center (72 %) and
  churn (79 %). The partition described is that of the whole dataset.

**Made-up problems**

- `xor` (S1 held): the arms that sum one weight per feature, `hcbr`, `nb` and `lr`, are at chance
  in both encodings; LightGBM is at an MCC of 0.986.
- `cut` (S2 failed, S3 held): at the extreme class balances a chosen cut does not improve `hcbr`
  on sets; writing the cases as a table, with a feature for an absent value, does (+0.09 and
  +0.15 MCC). At the balanced settings the table encoding is resolved worse (0.07).
- `copies` (S4 failed): 100 copies of a feature that decides nothing do not lower the trained
  `hcbr`. They lower the untrained `hcbr_0` from 0.80 to 0.46 MCC, and naive Bayes from 0.76 to
  0.11. This holds for a feature that decides nothing: 20 copies of a feature that does decide
  lower the trained `hcbr` by 0.11.
- `order` (S5 failed by the letter): with the cases of one class first `hcbr` loses 0.046 and
  0.061 MCC, both resolved, where 0.05 was predicted on each side. The data cannot say that the
  first loss is under 0.05. AUC does not move, so the effect is on where the cut falls. Twenty
  epochs remove it; five leave 0.01 on one side.
- `label_noise` (S6 held): with 30 % of the training labels flipped the untrained `hcbr_0` is
  0.43 MCC above the trained `hcbr`, and five epochs are worse than one from 5 % of flipped
  labels on. With 5 % flipped the trained arm is still better than the untrained one. Logistic
  regression answering at one half falls to an MCC of 0 from 20 % while its AUC stays above
  0.94: it chooses its strongest penalty, and the cut is then misplaced; `lr_cut` does not have
  the problem.
- `dimension`: with a fixed number of cases and 1,000, 10,000 and 100,000 features, the AUC of
  `hcbr` is 0.992, 0.973 and 0.890, that of `lr` 0.949, 0.789 and 0.612, and that of `nb` 0.738,
  0.583 and 0.526. `hcbr` is resolved above LightGBM up to 10,000 features and below it at
  100,000. Training plays no part in this ranking: `hcbr_0` has the same AUC to within 0.007,
  and the same answers at 100,000 features.

**Seconds**

- Given the sets of features, fitting and answering one split of each of the 30 datasets takes
  0.5 s for `hcbr` in total, 0.2 s for `nb` and 36 s for `lr`. With the encoding of the table
  counted (`hcbr_b4`, `hcbr_b64`) it is about 8 s, the order of LightGBM (11 s). The random
  forest takes 234 s. One split, measured once.

## What they do not say

- **Nothing beyond these datasets and these settings.** Binary targets, folds drawn here and not
  the splits of TabArena, so no figure is comparable digit for digit with its leaderboard.
  Every method is at its defaults or chooses among a few settings; none is tuned.
- **Not which part of HCBR loses to logistic regression.** The run does not separate how the
  strengths are first set from how training updates them.
- **Nothing on what the partition contributes.** No arm removes or changes it. Where nearly
  every element is a single feature it has little to act on; whether it adds anything, there or
  on kddcup09_appetency, was not measured.
- **No regime on real data where HCBR is ahead.** The `dimension` family is one generated
  family, and its result is that of the untrained counting. Of the two real datasets with more
  features than cases, `hcbr` is 0.010 above LightGBM on kddcup09_appetency and 0.149 below it
  on Bioresponse, and below logistic regression on both.
- **Counts of resolved differences understate consistent small ones.** Of the 960 verdicts on a
  dataset, 89 are unresolved only because the difference is under 0.01. The support policies,
  for one, differ steadily on 15 datasets, 7 one way and 8 the other.
- **Some means rest on a few datasets.** The mean gain of a chosen cut for HCBR (+0.005 MCC) is
  one dataset; its median is negative. Half of the mean gain of 16 intervals over none comes
  from three datasets.
- **MCC without a chosen cut partly measures the cut.** Several arms answer a single class on
  many folds (`hcbr_0` on every fold of Bioresponse, `lr` on 280 of 1,800 folds, `nb` and `rf`
  on every fold of kddcup09_appetency). Comparisons of ranking should be read in AUC.
- **Some comparisons of this file are not in the protocol** and were computed after the results
  were seen: `lr` against `gbt`, the share of the gap that `lr` closes, the position of `hcbr`
  among six arms, what a chosen cut does for `lr`, how often an arm answers class 1, and the
  sums of the timing table.

## How it was checked

- **Before the run**, the protocol and the code were reviewed three times by a reviewer who did
  not write them, and amended after each review; the amendments, and what had been seen when
  each was written, are in the protocol. The third review found nothing that blocked the run.
  The rule that marks a cut as misplaced was written in the last amendment, before any result.
- **During the run**, the mean scores of the first two datasets to finish (GiveMeSomeCredit and
  customer_satisfaction_in_airline) were read twice. The code, the rule and the predictions
  were in the commit of the run and were not changed afterwards.
- **After the run**, a reviewer who had seen none of the above wrote an analysis of its own from
  the protocol and the raw lines. It reproduces the 5,872 values it compared with the report.
  The lines are the run the protocol describes: every case is held out once per repetition, the
  folds are stratified, all arms answer the same cases, no AUC is below one half on a fold and no
  fit stopped at its iteration limit. With the threshold at 2 or at 4 standard errors, 33 and 27
  of the 960 verdicts change and none changes direction; T4 is the only prediction that flips
  when the two sets of seeds are exchanged. The wording of the two sections above follows that
  review, which corrected ten of the twenty-three statements first drafted and rejected two.
- **Changed after the run:** the caption of the timing table in `stress_report.py`, which now
  says which arms are timed with their encoding. No number of the report changed.
- **Recorded by hand:** the run was made from commit `4774c0b` with no uncommitted change, on
  6 processes of a machine shared with other work, in 2 h 22 min, with no repetition read from a
  checkpoint. The extension was compiled before the commits of this study, which change none of
  its sources; its SHA-256 is the one in `results/run.json`. The timing pass was made at the same
  commit before the run.

## Run it again

```
uv sync --group dev --group experiments
python experiments/stress/stress_data.py             # downloads and checks the 30 datasets
python experiments/stress/stress_run.py --jobs 6 --checkpoint ~/.cache/hcbr-stress
python experiments/stress/stress_run.py --timing
python experiments/stress/stress_report.py
```

The full run took 2 h 22 min on 6 processes of a busy machine and refuses to overwrite results.
With `--checkpoint`, a run that was stopped starts again where it was. The runner and the arms
are deterministic: the same commit, datasets and library versions give the same lines.
