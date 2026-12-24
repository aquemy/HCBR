# Study: default support policy and number of epochs

`HCBRClassifier` has two settings whose default the paper does not settle: the support policy
(`all_cases` or `same_class`) and the number of training epochs. This study picks them with a
rule fixed before the run.

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The question, the procedure and the rule, with its amendments. Committed before the run. |
| [RESULTS.md](RESULTS.md) | Every number and the decision, written by `analyze.py`. Not edited by hand. |
| `results/folds.csv.xz`, `results/run.json` | The confusion counts of every fold and arm, and what produced them. |
| `run.py`, `analyze.py` | The runner and the analysis. Their tests are in `python/tests/test_support_policy_study.py`. |
| This file | What the results allow one to say, written by hand after the reviews below. |

## Outcome

**The defaults are `support_policy="all_cases"` and `epochs=1`.** They were the provisional
defaults, so nothing changes.

Of the eight arms, four have no other arm preferred to them: `all_cases` with 1 and 5 epochs and
`same_class` with 1 and 5 epochs. The defaults are the first of those in the order the protocol
fixed. They are an arm that nothing is preferred to; they are not preferred to the three others.
Which arms are in that set depends on the constants of the rule: with a margin of two datasets
instead of three, only the two arms with 1 epoch remain.

## What the results say

All figures are differences in Matthews correlation coefficient (MCC) on held-out folds of the
seven datasets, with the training cases in random order unless stated.

- **Neither policy is preferred to the other**, at any of the four numbers of epochs.
  `same_class` has the higher mean at every level, by 0.005 to 0.009. At 1 epoch the difference
  is below 0.01 on four datasets, resolved in favour of `same_class` on two (breast 0.012, skin
  0.018) and unresolved on heart (0.011). The two policies do differ: on skin `same_class` is
  ahead at every level, on adult `all_cases` is ahead at 5 and 20 epochs. `all_cases` stays the
  default because the protocol keeps it unless `same_class` is preferred, not because it scored
  higher.
- **One epoch improves on no training on all seven datasets**: under `all_cases` by 0.02 (heart)
  to 0.35 (skin), median 0.07, and much the same under `same_class`.
- **More than one epoch is not better on the whole, and the best number differs by dataset.**
  Compared with 1 epoch, 5 and 20 epochs gain about 0.03 on mushrooms, lose about 0.3 on skin
  and 0.05 to 0.07 on adult, and 20 epochs loses about 0.2 on heart, where it ends below no
  training at all. Skin accounts for most of the average loss (0.057 with it, 0.012 without, for 5 epochs
  under `all_cases`). On skin and adult the loss is in MCC; accuracy stays well above that of
  the untrained model. By the rule, 1 epoch is not preferred to 5 epochs.
- **The order of the training cases matters as much as the settings studied.** With the cases in
  the order of the dataset file, MCC after training is lower in 37 of the 42 trained cells, and
  by more than 0.01 on mushrooms (0.18 at 1 epoch, 0.17 at 5, none at 20), phishing (about 0.02)
  and skin (0.02 to 0.06). On mushrooms, in the order of the file, 1 epoch is below no training
  (0.785 against 0.797). The classifier visits the cases in the order given unless
  `order="shuffled"` is set, so the gain from one epoch reported above holds for input that has
  been shuffled. The rule applied to the runs in the order of the file gives the same defaults.

## What they do not say

- Not that `all_cases` is better, or as good; not that `same_class` is better: its margin is
  below 0.01 and comes mostly from skin, where 87 % of the held-out cases have an identical row
  in their training part.
- Not that 1 epoch is the best number of epochs. Only 0, 1, 5 and 20 were run.
- Nothing in terms of significance. `sigma` measures how a difference moves when the folds and
  the order are drawn again on the same seven files; a large `z` says that a difference is
  reproducible on those files. There are 196 comparisons and no correction for their number.
- Nothing beyond these seven datasets, with every value taken as a category and every threshold
  of the decision rule at 0.
- Not that a random order is better than a sorted one in general: each file has one order, so
  what is measured is a property of seven files.
- Not why more epochs lower MCC on skin, adult and heart. Only held-out answers were recorded.
- Not how well the classifier does on new data. The defaults were chosen on these folds, and on
  several datasets many held-out cases have an identical row in their training part (the shares
  are in the protocol).

## How it was checked

- **Before the run**, the protocol and the code were reviewed three times by a reviewer who did
  not write them. The first two reviews found the code faithful to the protocol and the protocol
  flawed, and it was amended each time; the amendments, and what had been seen when they were
  written, are in the protocol. The third review found nothing to change. 48 deliberate faults
  in the runner and the analysis each fail a test.
- **After the run**, a second reviewer, who had seen none of the above, wrote an analysis of its
  own from the protocol and the raw counts. It reproduces every number and label of the report.
  The raw counts are the run the protocol describes: every case is held out once per repetition,
  both orders share their folds, the arms without training are identical in both orders, and MCC
  was never undefined. The defaults do not change when the two sets of seeds are exchanged, when
  `sigma` is taken from the decision set, when any one dataset is left out, or when the
  constants of the rule are moved (`z` at 2, 5 or 10; the smallest difference that counts at
  0.005 or 0.02; the margin at 2 or 4 datasets). The wording of the two sections above follows
  that review, which corrected several of the statements first drafted.
- **Recorded by hand:** the run was made from commit `d0dd619` with no uncommitted change; the
  extension was compiled from that commit immediately after it was made, and its SHA-256 is the
  one in `results/run.json`. The runner cannot check what an extension was compiled from.

## Run it again

```
python tools/fetch_data.py
python experiments/support_policy/run.py        # about nine minutes; refuses to overwrite results
python experiments/support_policy/analyze.py
```

The runner and the model are deterministic: the same commit, datasets and versions of NumPy and
scikit-learn give the same counts.
