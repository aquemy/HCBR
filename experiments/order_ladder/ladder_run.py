"""Run the order-ladder study of PROTOCOL.md.

    python experiments/order_ladder/ladder_run.py              # the full run
    python experiments/order_ladder/ladder_run.py --timing     # seconds of each arm, one split
    python experiments/order_ladder/ladder_run.py --quick      # a test of the code path only

The datasets, the made-up problems, the folds and the files are those of the stress benchmark,
whose code is used as it is: a line of an arm that both studies answer, at a seed that both
use, is the same line. The full run refuses to start from a tree with uncommitted changes, and
to overwrite results that are there. ``--quick`` runs on made-up tables with seeds of its own
and never reads a dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import catboost
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

import hcbr
import ladder_kernel
import ladder_methods
import stress_data
import stress_run
import stress_synthetic
from hcbr import _core
from stress_run import Line, Task

HERE = Path(__file__).resolve().parent
#: The seeds of the stress benchmark.
SEEDS = stress_run.SEEDS
SYNTHETIC_SEEDS = stress_run.SYNTHETIC_SEEDS
#: The families of made-up problems answered here.
FAMILIES = ("cut", "xor", "label_noise")


def tabarena_repetition(name: str, set_name: str, seed: int, scale: str) -> list[Line]:
    """Answer one dataset with every arm, for one repetition: three folds."""
    data = stress_run.dataset(name, scale)
    lines = []
    for fold, (train, test) in enumerate(stress_run.splits(data.labels, seed)):
        answers = ladder_methods.table_arms(
            data.frame.iloc[train], data.labels[train], data.frame.iloc[test], seed
        )
        key = {
            "scale": scale,
            "part": "tabarena",
            "dataset": name,
            "condition": "",
            "set": set_name,
            "seed": seed,
            "fold": fold,
            "n_train": len(train),
        }
        lines += [
            stress_run.line(key, arm, data.labels[test], answer) for arm, answer in answers.items()
        ]
    return lines


def synthetic_repetition(family: str, set_name: str, seed: int, scale: str) -> list[Line]:
    """Answer every condition of a family of made-up problems, for one sample."""
    sizes = stress_synthetic.SMALL if scale == "quick" else stress_synthetic.FULL
    lines = []
    for problem in stress_synthetic.problems(family, seed, sizes):
        answers = ladder_methods.set_arms(problem.train, problem.train_labels, problem.test, seed)
        key = {
            "scale": scale,
            "part": "synthetic",
            "dataset": family,
            "condition": problem.condition,
            "set": set_name,
            "seed": seed,
            "fold": 0,
            "n_train": problem.train.shape[0],
        }
        lines += [
            stress_run.line(key, arm, problem.test_labels, answer)
            for arm, answer in answers.items()
        ]
    return lines


def _task(task: Task) -> list[Line]:
    part, name, set_name, seed, scale = task
    run_one = tabarena_repetition if part == "tabarena" else synthetic_repetition
    return run_one(name, set_name, seed, scale)


def tasks(scale: str) -> list[Task]:
    """Return the repetitions of a run, the longest first."""
    quick = scale == "quick"
    names = list(stress_run.QUICK_DATASETS) if quick else list(stress_data.read_manifest())
    result = [
        ("tabarena", name, set_name, seed, scale)
        for name in reversed(names)  # the list goes from the smallest dataset to the largest
        for set_name, seeds in (stress_run.QUICK_SEEDS if quick else SEEDS).items()
        for seed in seeds
    ]
    result += [
        ("synthetic", family, set_name, seed, scale)
        for family in FAMILIES
        for set_name, seeds in (stress_run.QUICK_SEEDS if quick else SYNTHETIC_SEEDS).items()
        for seed in seeds
    ]
    return result


def run(
    scale: str, jobs: int, checkpoint: Path | None = None, commit: str = ""
) -> tuple[list[Line], int]:
    """Run every repetition and return the lines in the order of the tasks.

    With a checkpoint, the lines of a repetition are left there as soon as it is done, and a
    repetition already there at the same commit is read and not run again. Also returned: the
    number of repetitions read from the checkpoint.
    """
    work = tasks(scale)
    done = {task: stress_run._read_kept(checkpoint, task, commit) for task in work}
    read = sum(lines is not None for lines in done.values())
    left = [task for task in work if done[task] is None]
    if left:
        # Always in processes started for it, one job included: a library takes its number of
        # threads when it is loaded, and the lines must not depend on the number of jobs.
        pool = ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"))
        running = {pool.submit(_task, task): task for task in left}
        try:
            for finished in as_completed(running):
                task = running[finished]
                done[task] = finished.result()
                stress_run._keep(checkpoint, task, commit, done[task] or [])
        except BaseException:
            # A repetition failed: those that wait are not started. Those already handed to a
            # process finish, and their lines are not kept.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()
    return [entry for task in work for entry in done[task] or []], read


def time_one(name: str, scale: str) -> list[dict[str, Any]]:
    """Time every arm on one split of a dataset. No score is kept.

    The reads are computed together, so their seconds are given once, as the arm ``reads``.
    """
    data = stress_run.dataset(name, scale)
    train, test = stress_run.splits(data.labels, stress_run.TIMING_SEED)[0]
    answers = ladder_methods.table_arms(
        data.frame.iloc[train], data.labels[train], data.frame.iloc[test], stress_run.TIMING_SEED
    )
    seconds = {
        arm: answer.seconds
        for arm, answer in answers.items()
        if arm not in ladder_methods.TABLE_READS
    }
    seconds["reads"] = answers[ladder_methods.TABLE_READS[0]].seconds
    return [
        {
            "dataset": name,
            "n_train": len(train),
            "n_test": len(test),
            "columns": data.frame.shape[1],
            "arm": arm,
            "seconds": f"{spent:.3f}",
        }
        for arm, spent in seconds.items()
    ]


def timing(names: list[str], scale: str) -> list[dict[str, Any]]:
    """Time every arm on one split of each dataset, one after the other, in one process.

    The process is started for it, as those of a run are, so that it has one thread too.
    """
    rows = []
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for name in names:
            timed = pool.submit(time_one, name, scale).result()
            rows += timed
            spent = sum(float(row["seconds"]) for row in timed)
            print(f"{name}: {spent:.1f} s", file=sys.stderr, flush=True)
    return rows


def provenance(
    scale: str, seconds: float, changed: bool, jobs: int, commit: str, read: int = 0
) -> dict[str, Any]:
    """Say what produced the lines: sources, versions, machine, protocol constants.

    ``commit``: the commit of the tree when the run started. ``changed``: whether the tree had
    uncommitted changes when the run started or when its last fit was done, or was at another
    commit by then, as seen before anything was written.
    """
    quick = scale == "quick"
    return {
        "scale": scale,
        "commit": commit,
        "uncommitted_changes": changed,
        "hcbr": hcbr.__version__,
        "extension_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
        "machine": platform.platform(),
        "jobs": jobs,
        "seconds": round(seconds, 1),
        "repetitions_read_from_a_checkpoint": read,
        "datasets_list_sha256": hashlib.sha256(stress_data.MANIFEST.read_bytes()).hexdigest(),
        "datasets": list(stress_run.QUICK_DATASETS) if quick else list(stress_data.read_manifest()),
        "families": list(FAMILIES),
        "table_arms": list(ladder_methods.TABLE_ARMS),
        "set_arms": list(ladder_methods.SET_ARMS),
        "n_splits": stress_run.N_SPLITS,
        "seeds": {k: list(v) for k, v in (stress_run.QUICK_SEEDS if quick else SEEDS).items()},
        "synthetic_seeds": {
            k: list(v) for k, v in (stress_run.QUICK_SEEDS if quick else SYNTHETIC_SEEDS).items()
        },
        "memory": ladder_methods.MEMORY,
        "small": ladder_methods.SMALL,
        "sample": ladder_methods.SAMPLE,
        "settings_of_the_tuned_trees": ladder_methods.CONFIGS,
        "rhos": list(ladder_kernel.RHOS),
        "neighbours": list(ladder_kernel.NEIGHBOURS),
        "rhos_of_the_solved_reads": list(ladder_methods.RIDGE_RHOS),
        "penalties": list(ladder_methods.PENALTIES),
    }


def main(arguments: list[str] | None = None) -> int:
    """Run the study, or its timing pass, and write the files."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="made-up tables; tests the code only")
    parser.add_argument("--timing", action="store_true", help="seconds of each arm, no score")
    parser.add_argument("--only", nargs="*", default=None, help="with --timing: these datasets")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="a directory outside the tree where each repetition is kept as soon as it is "
        "done, and read from when the run is started again at the same commit",
    )
    options = parser.parse_args(arguments)
    scale = "quick" if options.quick else "full"
    output = options.output or HERE / ("results-quick" if options.quick else "results")
    names = list(stress_run.QUICK_DATASETS) if options.quick else list(stress_data.read_manifest())

    # One thread per process: the processes are the parallelism, and the answers of the boosted
    # trees do not depend on a thread count. The libraries read these when they are loaded, so
    # they hold in the processes started from here, which is where a run with several jobs and
    # the timing pass do their work.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

    if options.timing:
        output.mkdir(parents=True, exist_ok=True)
        rows = timing([n for n in names if options.only is None or n in options.only], scale)
        with (output / "timing.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        described = {
            "scale": scale,
            "commit": stress_run._git("rev-parse", "HEAD"),
            "uncommitted_changes": stress_run.uncommitted_changes(),
            "seed": stress_run.TIMING_SEED,
        }
        (output / "timing.json").write_text(json.dumps(described, indent=1) + "\n", "utf-8")
        return 0

    commit = stress_run._git("rev-parse", "HEAD")
    changed = stress_run.uncommitted_changes()
    if not options.quick:
        if any((output / name).exists() for name in stress_run.FILES.values()):
            print(f"error: {output} already holds results; move them first", file=sys.stderr)
            return 1
        if changed:
            print("error: uncommitted changes; commit before the full run", file=sys.stderr)
            return 1
        if options.checkpoint and options.checkpoint.resolve().is_relative_to(
            Path(stress_run._git("rev-parse", "--show-toplevel")).resolve()
        ):
            print("error: the checkpoint must be outside the tree", file=sys.stderr)
            return 1
        for name in names:  # downloaded and checked here, once, before any process starts
            stress_data.cached(name)
    output.mkdir(parents=True, exist_ok=True)
    if options.checkpoint:
        options.checkpoint.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    lines, read = run(scale, options.jobs, options.checkpoint, commit)
    seconds = time.perf_counter() - start
    # Read before anything is written: the results are themselves uncommitted files.
    changed = (
        changed
        or stress_run.uncommitted_changes()
        or stress_run._git("rev-parse", "HEAD") != commit
    )
    stress_run.write(lines, output)  # before anything else that could fail
    (output / "run.json").write_text(
        json.dumps(provenance(scale, seconds, changed, options.jobs, commit, read), indent=1)
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(lines)} lines in {seconds:.1f} s -> {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
