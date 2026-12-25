# Order ladder: reads of higher interaction order on the cells of HCBR

HCBR scores a case by a sum of one weight per cell. Does a read of the stored cases that counts
the pairs, the triples or all the sets of cells two cases share do better, and how far from
boosted trees does it land? Two reads are measured: one that solves a strength for each stored
case, on which the order of interaction is tested, and a vote that fits no strength. The study
measures; it takes no decision on the defaults.

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The questions, the two reads, the arms, the procedure and eighteen predictions. Committed before the run. |
| `ladder_kernel.py` | Profiles, counts of stored cases by level, the vote, the kernel, the cells of a table. |
| `ladder_methods.py` | The arms: the counted and the solved reads, LightGBM tuned and with trees of one split, CatBoost, and the arms of the stress benchmark by its own code. |
| `ladder_run.py`, `ladder_report.py` | The runner and the report. Their tests are in `python/tests/test_order_ladder.py`. |

The datasets, the folds, the seeds and the made-up problems are those of
[the stress benchmark](../stress/README.md).

## State

The protocol and the code are committed. The full run has not been made: this file gets its
outcome once the run and the two reviews of the protocol are done.
