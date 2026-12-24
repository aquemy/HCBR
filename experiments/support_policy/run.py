"""Run the study of PROTOCOL.md: support policy and number of epochs, by cross-validation.

    python experiments/support_policy/run.py              # the full run, about a quarter of an hour
    python experiments/support_policy/run.py --quick      # a test of the code path, never a result

Writes one line per (dataset, repetition, fold, order, arm) with the confusion counts on the
held-out part, and a JSON file that says what produced them. ``analyze.py`` turns them into the
verdict. The full run refuses to start from a tree with uncommitted changes, and to overwrite
results that are there. ``--quick`` runs on made-up tables and never reads a dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy
import sklearn
from sklearn.model_selection import StratifiedKFold

import hcbr
from hcbr import FeatureSetEncoder, HCBRClassifier, _core

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import fetch_data

HERE = Path(__file__).resolve().parent
DATASETS = ("adult", "breast", "heart", "mushrooms", "phishing", "skin", "splice")
POLICIES = ("all_cases", "same_class")
EPOCHS = (0, 1, 5, 20)
N_SPLITS = 10
#: The repetitions of the protocol: one seed is one assignment of the cases to ten folds.
SEEDS = {"noise": tuple(range(1000, 1020)), "decision": tuple(range(20))}
#: ``random``: the training cases of a fold in an order drawn for that fold, which is what the
#: decision is taken on. ``file``: in the order of the dataset file, for the record.
ORDERS = ("random", "file")
#: ``--quick`` has seeds and tables of its own, so that it never produces a number of the protocol.
QUICK_SEEDS = {"noise": (9000, 9001), "decision": (9100, 9101)}
QUICK_CASES = 300
FIELDS = (
    "scale",
    "dataset",
    "set",
    "seed",
    "fold",
    "order",
    "policy",
    "epochs",
    "n_train",
    "n_test",
    "tp",
    "fp",
    "fn",
    "tn",
)

Table = tuple[npt.NDArray[np.object_], npt.NDArray[np.int64]]
Counts = tuple[int, int, int, int]


def made_up(name: str) -> Table:
    """Return a made-up table for ``--quick``: a few columns of categories and a noisy label."""
    rng = np.random.default_rng([DATASETS.index(name), 77])
    cells = np.empty((QUICK_CASES, 5), dtype=object)
    for j, values in enumerate((3, 4, 2, 6, 3)):
        cells[:, j] = [str(v) for v in rng.integers(0, values, size=QUICK_CASES)]
    cells[rng.random(cells.shape) < 0.1] = None
    signal = (cells[:, 0] == "1").astype(int) + (cells[:, 3] == "2").astype(int)
    labels = ((signal + (rng.random(QUICK_CASES) < 0.2)) >= 1).astype(np.int64)
    return cells, labels


@cache
def dataset(name: str, scale: str) -> Table:
    """Return the cells and the 0/1 labels of a dataset: fetched, or made up when not ``full``."""
    if scale != "full":
        return made_up(name)
    table = fetch_data.load(name)
    cells = np.array(table.rows, dtype=object).reshape(len(table.rows), len(table.columns))
    return cells, np.array(table.labels, dtype=np.int64)


def confusion(truth: npt.NDArray[Any], predicted: npt.NDArray[Any]) -> Counts:
    """Return (tp, fp, fn, tn) with class 1 as the positive class."""
    tp = int(np.sum((predicted == 1) & (truth == 1)))
    fp = int(np.sum((predicted == 1) & (truth == 0)))
    fn = int(np.sum((predicted == 0) & (truth == 1)))
    tn = int(np.sum((predicted == 0) & (truth == 0)))
    if tp + fp + fn + tn != len(truth):
        raise ValueError("a label or a prediction is neither 0 nor 1")
    return tp, fp, fn, tn


def fold_counts(
    cells: npt.NDArray[np.object_],
    labels: npt.NDArray[np.int64],
    train: npt.NDArray[np.intp],
    test: npt.NDArray[np.intp],
) -> dict[tuple[str, int], Counts]:
    """Fit every arm on the training part and count its answers on the held-out part.

    The training cases are visited in the order of ``train``. The encoder is fitted on the
    training part alone; the arms share the encoded cases.
    """
    encoder = FeatureSetEncoder().fit(cells[train])
    cases_train = encoder.transform(cells[train])
    cases_test = encoder.transform(cells[test])
    counts = {}
    for policy in POLICIES:
        for epochs in EPOCHS:
            model = HCBRClassifier(support_policy=policy, epochs=epochs, random_state=0)
            model.fit(cases_train, labels[train])
            counts[policy, epochs] = confusion(labels[test], model.predict(cases_test))
    return counts


def training_orders(
    train: npt.NDArray[np.intp], seed: int, fold: int
) -> dict[str, npt.NDArray[np.intp]]:
    """Return the training cases of a fold in each order of :data:`ORDERS`.

    The random order depends on the repetition, the fold and the set of cases, not on the order
    in which the cases come in.
    """
    in_file_order = np.sort(train)
    return {
        "random": np.random.default_rng([seed, fold]).permutation(in_file_order),
        "file": in_file_order,
    }


def repetition(name: str, set_name: str, seed: int, scale: str) -> list[dict[str, Any]]:
    """Return the lines of one repetition: ten folds, both orders, every arm on each."""
    cells, labels = dataset(name, scale)
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    lines = []
    for fold, (train, test) in enumerate(folds.split(cells, labels)):
        for order, ordered in training_orders(train, seed, fold).items():
            counts = fold_counts(cells, labels, ordered, test)
            lines += [
                {
                    "scale": scale,
                    "dataset": name,
                    "set": set_name,
                    "seed": seed,
                    "fold": fold,
                    "order": order,
                    "policy": policy,
                    "epochs": epochs,
                    "n_train": len(train),
                    "n_test": len(test),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
                for (policy, epochs), (tp, fp, fn, tn) in counts.items()
            ]
    return lines


def _git(*arguments: str, directory: Path = HERE) -> str:
    done = subprocess.run(
        ["git", *arguments],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def uncommitted_changes(directory: Path = HERE) -> bool:
    """Say whether the tree differs from its commit: a changed file, or one git does not know."""
    return bool(_git("status", "--porcelain", directory=directory))


def provenance(scale: str, seconds: float, changed: bool) -> dict[str, Any]:
    """Say what produced the lines: sources, versions, machine, protocol constants.

    ``changed``: whether the tree had uncommitted changes when the run started or when its last
    fit was done, as seen before anything was written.
    """
    manifest = fetch_data.read_manifest()
    return {
        "scale": scale,
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": changed,
        "hcbr": hcbr.__version__,
        "extension_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "machine": platform.platform(),
        "seconds": round(seconds, 1),
        "datasets": {name: manifest["datasets"][name]["sha256"] for name in DATASETS},
        "policies": list(POLICIES),
        "epochs": list(EPOCHS),
        "orders": list(ORDERS),
        "n_splits": N_SPLITS,
        "seeds": {
            key: list(value) for key, value in (QUICK_SEEDS if scale == "quick" else SEEDS).items()
        },
    }


def main(arguments: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="test the code path; not a result")
    parser.add_argument("--output", type=Path, default=None, help="directory for the two files")
    options = parser.parse_args(arguments)

    changed = uncommitted_changes()
    scale = "quick" if options.quick else "full"
    seeds = QUICK_SEEDS if options.quick else SEEDS
    output = options.output or HERE / ("results-quick" if options.quick else "results")
    if not options.quick:
        try:
            fetch_data.fetch(DATASETS, check_only=True)
        except fetch_data.DataError as error:
            print(f"run: {error}", file=sys.stderr)
            return 1
        if (output / "folds.csv").exists():
            print(f"run: {output / 'folds.csv'} is there; a run is not made twice", file=sys.stderr)
            return 1
        if changed:
            print("run: the tree has uncommitted changes; commit them first", file=sys.stderr)
            return 1

    started = time.perf_counter()
    lines = []
    for name in DATASETS:
        for set_name, set_seeds in seeds.items():
            for seed in set_seeds:
                lines += repetition(name, set_name, seed, scale)
        print(f"{name}: done after {time.perf_counter() - started:.0f} s", flush=True)
    seconds = time.perf_counter() - started
    changed = changed or uncommitted_changes()  # before the results themselves are in the tree

    output.mkdir(parents=True, exist_ok=True)
    with (output / "folds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    with (output / "run.json").open("w", encoding="utf-8") as stream:
        json.dump(provenance(scale, seconds, changed), stream, indent=2)
        stream.write("\n")
    print(f"{len(lines)} lines in {seconds:.0f} s -> {output / 'folds.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
