"""Run the stress benchmark of PROTOCOL.md.

    python experiments/stress/stress_run.py              # the full run
    python experiments/stress/stress_run.py --timing     # seconds of each arm, one split a dataset
    python experiments/stress/stress_run.py --quick      # a test of the code path, never a result

The full run writes one line per (dataset or made-up problem, repetition, fold, arm) with the
confusion counts and the area under the ROC curve on the cases held out, a description of the
partition HCBR builds on each dataset, and a JSON file that says what produced them.
``stress_report.py`` turns them into the report. The full run refuses to start from a tree with
uncommitted changes, and to overwrite results that are there. ``--quick`` runs on made-up tables
with seeds of its own and never reads a dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import hcbr
import stress_data
import stress_methods
import stress_synthetic
from hcbr import _core

HERE = Path(__file__).resolve().parent
N_SPLITS = 3
#: The repetitions on the datasets: one seed is one assignment of the rows to three folds.
SEEDS = {"noise": tuple(range(2000, 2010)), "decision": tuple(range(3000, 3010))}
#: The repetitions on the made-up problems: one seed is one sample of cases.
SYNTHETIC_SEEDS = {"noise": tuple(range(4000, 4010)), "decision": tuple(range(5000, 5010))}
#: ``--quick`` has seeds and tables of its own, so that it never produces a number of the protocol.
QUICK_SEEDS = {"noise": (9000, 9001), "decision": (9100, 9101)}
QUICK_DATASETS = ("quick_a", "quick_b")
QUICK_ROWS = 240
TIMING_SEED = 7000
#: The arms of a family of made-up problems that has more than the usual ones.
EXTRA_ARMS = {"order": ("hcbr_20",)}
FIELDS = (
    "scale",
    "part",
    "dataset",
    "condition",
    "set",
    "seed",
    "fold",
    "arm",
    "n_train",
    "n_test",
    "tp",
    "fp",
    "fn",
    "tn",
    "auc",
    "choice",
    "unconverged",
)
FILES = {"tabarena": "tabarena.csv.xz", "synthetic": "synthetic.csv.xz"}
Line = dict[str, Any]


def synthetic_arms(family: str) -> tuple[str, ...]:
    """Return the arms a family of made-up problems is answered with."""
    return stress_methods.SET_ARMS + EXTRA_ARMS.get(family, ())


def made_up(name: str) -> stress_data.Dataset:
    """Return a small table with numbers, categories, missing cells and a rare class."""
    rng = np.random.default_rng([424242, QUICK_DATASETS.index(name)])
    n = QUICK_ROWS
    frame = pd.DataFrame(
        {
            "amount": rng.normal(size=n),
            "count": rng.integers(0, 40, size=n).astype(np.float64),
            "kind": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "code": pd.Categorical(rng.integers(100, 130, size=n)),
        }
    )
    lean = frame["amount"].to_numpy() + (frame["kind"] == "a").to_numpy() + rng.normal(size=n)
    labels = (lean > np.quantile(lean, 0.75)).astype(np.int8)
    frame.loc[rng.random(n) < 0.1, "count"] = np.nan
    frame.loc[rng.random(n) < 0.1, "kind"] = np.nan
    return stress_data.Dataset(name, frame, labels)


def dataset(name: str, scale: str) -> stress_data.Dataset:
    """Return the dataset of the list, or the made-up table ``--quick`` runs on."""
    return made_up(name) if scale == "quick" else stress_data.cached(name)


def line(
    key: dict[str, Any], arm: str, truth: npt.NDArray[np.int8], answer: stress_methods.Answer
) -> Line:
    """Return the line of one arm on one set of held-out cases."""
    predicted = answer.predicted
    two_classes = 0 < int(truth.sum()) < len(truth)
    return {
        **key,
        "arm": arm,
        "n_test": len(truth),
        "tp": int(((truth == 1) & (predicted == 1)).sum()),
        "fp": int(((truth == 0) & (predicted == 1)).sum()),
        "fn": int(((truth == 1) & (predicted == 0)).sum()),
        "tn": int(((truth == 0) & (predicted == 0)).sum()),
        "auc": f"{roc_auc_score(truth, answer.score):.6f}" if two_classes else "nan",
        "choice": answer.choice,
        "unconverged": answer.unconverged,
    }


def splits(
    labels: npt.NDArray[np.int8], seed: int
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Cut the rows into the folds of one repetition.

    Each fold comes with its training rows in an order drawn for that fold: HCBR visits them in
    the order given, and the order of a dataset file is not one to depend on.
    """
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    result = []
    for fold, (train, test) in enumerate(folds.split(np.zeros(len(labels)), labels)):
        order = np.random.default_rng([seed, fold]).permutation(np.sort(train))
        result.append((order, test))
    return result


def tabarena_repetition(name: str, set_name: str, seed: int, scale: str) -> list[Line]:
    """Answer one dataset with every arm, for one repetition: three folds."""
    data = dataset(name, scale)
    lines = []
    for fold, (train, test) in enumerate(splits(data.labels, seed)):
        answers = stress_methods.table_arms(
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
        lines += [line(key, arm, data.labels[test], answer) for arm, answer in answers.items()]
    return lines


def synthetic_repetition(family: str, set_name: str, seed: int, scale: str) -> list[Line]:
    """Answer every condition of a family of made-up problems, for one sample."""
    sizes = stress_synthetic.SMALL if scale == "quick" else stress_synthetic.FULL
    lines = []
    for problem in stress_synthetic.problems(family, seed, sizes):
        answers = stress_methods.set_arms(
            problem.train, problem.train_labels, problem.test, seed, synthetic_arms(family)
        )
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
        lines += [line(key, arm, problem.test_labels, answer) for arm, answer in answers.items()]
    return lines


def _task(task: tuple[str, str, str, int, str]) -> list[Line]:
    part, name, set_name, seed, scale = task
    run = tabarena_repetition if part == "tabarena" else synthetic_repetition
    return run(name, set_name, seed, scale)


def tasks(scale: str) -> list[tuple[str, str, str, int, str]]:
    """Return the repetitions of a run, the longest first."""
    quick = scale == "quick"
    names = list(QUICK_DATASETS) if quick else list(stress_data.read_manifest())
    result = [
        ("tabarena", name, set_name, seed, scale)
        for name in reversed(names)  # the list goes from the smallest dataset to the largest
        for set_name, seeds in (QUICK_SEEDS if quick else SEEDS).items()
        for seed in seeds
    ]
    result += [
        ("synthetic", family, set_name, seed, scale)
        for family in stress_synthetic.FAMILIES
        for set_name, seeds in (QUICK_SEEDS if quick else SYNTHETIC_SEEDS).items()
        for seed in seeds
    ]
    return result


def partition(name: str, scale: str) -> dict[str, Any]:
    """Describe the partition HCBR builds on a whole dataset, with the encoding of the arms."""
    data = dataset(name, scale)
    table = stress_methods.cells(data.frame)
    sets, _ = stress_methods.encode(table, table[:1], stress_methods.BINS)
    model = hcbr.HCBRClassifier(random_state=0).fit(sets, data.labels)
    sizes = np.diff(np.asarray(model.model_.element_features_indptr))
    return {
        "cases": len(data.labels),
        "features": int(sizes.sum()),
        "elements": len(sizes),
        "single_feature_elements": int((sizes == 1).sum()),
        "largest_element": int(sizes.max()),
    }


def timing(names: list[str], scale: str) -> list[dict[str, Any]]:
    """Time every arm on one split of each dataset, one after the other. No score is kept."""
    rows = []
    for name in names:
        data = dataset(name, scale)
        train, test = splits(data.labels, TIMING_SEED)[0]
        answers = stress_methods.table_arms(
            data.frame.iloc[train], data.labels[train], data.frame.iloc[test], TIMING_SEED
        )
        rows += [
            {
                "dataset": name,
                "n_train": len(train),
                "n_test": len(test),
                "arm": arm,
                "seconds": f"{answer.seconds:.3f}",
            }
            for arm, answer in answers.items()
        ]
        print(f"{name}: {sum(a.seconds for a in answers.values()):.1f} s", file=sys.stderr)
    return rows


def _git(*arguments: str, directory: Path = HERE) -> str:
    done = subprocess.run(
        ["git", *arguments],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def uncommitted_changes(directory: Path = HERE) -> bool:
    """Say whether the tree that holds ``directory`` differs from its last commit."""
    return bool(_git("status", "--porcelain", directory=directory))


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
        "machine": platform.platform(),
        "jobs": jobs,
        "seconds": round(seconds, 1),
        "repetitions_read_from_a_checkpoint": read,
        "datasets_list_sha256": hashlib.sha256(stress_data.MANIFEST.read_bytes()).hexdigest(),
        "datasets": list(QUICK_DATASETS) if quick else list(stress_data.read_manifest()),
        "families": list(stress_synthetic.FAMILIES),
        "table_arms": list(stress_methods.TABLE_ARMS),
        "set_arms": list(stress_methods.SET_ARMS),
        "n_splits": N_SPLITS,
        "seeds": {k: list(v) for k, v in (QUICK_SEEDS if quick else SEEDS).items()},
        "synthetic_seeds": {
            k: list(v) for k, v in (QUICK_SEEDS if quick else SYNTHETIC_SEEDS).items()
        },
    }


Task = tuple[str, str, str, int, str]


def _kept(checkpoint: Path, task: Task) -> Path:
    part, name, set_name, seed, scale = task
    return checkpoint / f"{scale}-{part}-{name}-{set_name}-{seed}.json"


def _read_kept(checkpoint: Path | None, task: Task, commit: str) -> list[Line] | None:
    """Return the lines a task left in the checkpoint at this commit, if it did."""
    if checkpoint is None or not _kept(checkpoint, task).exists():
        return None
    kept = json.loads(_kept(checkpoint, task).read_text(encoding="utf-8"))
    if kept["commit"] != commit or kept["task"] != list(task):
        return None
    lines: list[Line] = kept["lines"]
    return lines


def _keep(checkpoint: Path | None, task: Task, commit: str, lines: list[Line]) -> None:
    """Leave the lines of a task in the checkpoint, whole or not at all."""
    if checkpoint is None:
        return
    partial = _kept(checkpoint, task).with_suffix(".partial")
    partial.write_text(
        json.dumps({"commit": commit, "task": list(task), "lines": lines}), encoding="utf-8"
    )
    partial.replace(_kept(checkpoint, task))


def run(
    scale: str, jobs: int, checkpoint: Path | None = None, commit: str = ""
) -> tuple[list[Line], int]:
    """Run every repetition and return the lines in the order of the tasks.

    With a checkpoint, the lines of a repetition are left there as soon as it is done, and a
    repetition already there at the same commit is read and not run again: a run that was cut
    short goes on where it stopped. A repetition draws nothing but from its seeds, so its lines
    are the same either way. Also returned: the number of repetitions read from the checkpoint.
    """
    work = tasks(scale)
    done = {task: _read_kept(checkpoint, task, commit) for task in work}
    read = sum(lines is not None for lines in done.values())
    left = [task for task in work if done[task] is None]
    if jobs == 1:
        for task in left:
            done[task] = _task(task)
            _keep(checkpoint, task, commit, done[task] or [])
    elif left:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            running = {pool.submit(_task, task): task for task in left}
            for finished in as_completed(running):
                task = running[finished]
                done[task] = finished.result()
                _keep(checkpoint, task, commit, done[task] or [])
    return [entry for task in work for entry in done[task] or []], read


def write(lines: list[Line], directory: Path) -> None:
    """Write the lines of each part to its compressed file."""
    for part, name in FILES.items():
        with lzma.open(directory / name, "wt", encoding="utf-8", newline="", preset=9) as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(entry for entry in lines if entry["part"] == part)


def main(arguments: list[str] | None = None) -> int:
    """Run the benchmark, or its timing pass, and write the files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="made-up tables; tests the code only")
    parser.add_argument("--timing", action="store_true", help="seconds of each arm, no score")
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
    names = list(QUICK_DATASETS) if options.quick else list(stress_data.read_manifest())

    # One thread per process: the processes are the parallelism, and the answers of the boosted
    # trees do not depend on a thread count.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

    if options.timing:
        output.mkdir(parents=True, exist_ok=True)
        rows = timing(names, scale)
        with (output / "timing.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        described = {"scale": scale, "commit": _git("rev-parse", "HEAD"), "seed": TIMING_SEED}
        (output / "timing.json").write_text(json.dumps(described, indent=1) + "\n", "utf-8")
        return 0

    commit = _git("rev-parse", "HEAD")
    changed = uncommitted_changes()
    if not options.quick:
        if any((output / name).exists() for name in FILES.values()):
            print(f"error: {output} already holds results; move them first", file=sys.stderr)
            return 1
        if changed:
            print("error: uncommitted changes; commit before the full run", file=sys.stderr)
            return 1
        if options.checkpoint and options.checkpoint.resolve().is_relative_to(
            Path(_git("rev-parse", "--show-toplevel")).resolve()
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
    changed = changed or uncommitted_changes() or _git("rev-parse", "HEAD") != commit
    write(lines, output)  # before anything else that could fail
    described = {name: partition(name, scale) for name in names}
    (output / "partition.json").write_text(json.dumps(described, indent=1) + "\n", encoding="utf-8")
    (output / "run.json").write_text(
        json.dumps(provenance(scale, seconds, changed, options.jobs, commit, read), indent=1)
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(lines)} lines in {seconds:.1f} s -> {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
