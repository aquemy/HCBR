# Order ladder: a read of higher interaction order on the cells of HCBR

Does a vote of stored cases that counts what two cases share at a higher order of interaction do
better than a sum of one weight per cell, and how far from boosted trees does it land? The study
measures; it takes no decision on the defaults.

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | The question, the read, the arms, the procedure and fifteen predictions. Committed before the run. |
| `ladder_kernel.py` | The vote: profiles, counts of stored cases by level, cells of a table. |
| `ladder_methods.py` | The arms: the votes, the solved strengths, tuned LightGBM, CatBoost, and the arms of the stress benchmark by its own code. |
| `ladder_run.py`, `ladder_report.py` | The runner and the report. Their tests are in `python/tests/test_order_ladder.py`. |

The datasets, the folds, the seeds and the made-up problems are those of
[the stress benchmark](../stress/README.md).

## State

The protocol and the code are committed. The full run has not been made: this file gets its
outcome once the run and the two reviews of the protocol are done.
