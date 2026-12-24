"""Run the study of PROTOCOL.md: support policy and number of epochs, by cross-validation.

    python experiments/support_policy/run.py              # the full run, a few minutes
    python experiments/support_policy/run.py --quick      # a test of the code path, never a result

Writes one line per (dataset, repetition, fold, arm) with the confusion counts on the held-out
part, and a JSON file that says what produced them. ``analyze.py`` turns them into the verdict.
"""

from __future__ import annotations

import argparse
import csv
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
from hcbr import FeatureSetEncoder, HCBRClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import fetch_data

HERE = Path(__file__).resolve().parent
DATASETS = ("adult", "breast", "heart", "mushrooms", "phishing", "skin", "splice")
POLICIES = ("all_cases", "same_class")
EPOCHS = (0, 1, 5, 20)
N_SPLITS = 10
#: The repetitions of the protocol: one seed is one assignment of the cases to ten folds.
SEEDS = {"noise": tuple(range(1000, 1020)), "decision": tuple(range(20))}
#: ``--quick`` has seeds of its own, so that it never produces a number of the protocol.
QUICK_SEEDS = {"noise": (9000, 9001), "decision": (9100, 9101)}
QUICK_CASES = 400
FIELDS = (
    "scale",
    "dataset",
    "set",
    "seed",
    "fold",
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


@cache
def dataset(name: str, limit: int | None = None) -> Table:
    """Return the cells and the 0/1 labels of a fetched dataset.

    With ``limit``, a fixed random subset of that many cases, in the order of the file.
    """
    table = fetch_data.load(name)
    cells = np.array(table.rows, dtype=object).reshape(len(table.rows), len(table.columns))
    labels = np.array(table.labels, dtype=np.int64)
    if limit is not None and limit < len(labels):
        kept = np.sort(np.random.default_rng(0).choice(len(labels), size=limit, replace=False))
        cells, labels = cells[kept], labels[kept]
    return cells, labels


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

    The encoder is fitted on the training part alone; the arms share the encoded cases.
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


def repetition(
    name: str, set_name: str, seed: int, scale: str, limit: int | None
) -> list[dict[str, Any]]:
    """Return the lines of one repetition: ten folds, every arm on each."""
    cells, labels = dataset(name, limit)
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    lines = []
    for fold, (train, test) in enumerate(folds.split(cells, labels)):
        for (policy, epochs), (tp, fp, fn, tn) in fold_counts(cells, labels, train, test).items():
            lines.append(
                {
                    "scale": scale,
                    "dataset": name,
                    "set": set_name,
                    "seed": seed,
                    "fold": fold,
                    "policy": policy,
                    "epochs": epochs,
                    "n_train": len(train),
                    "n_test": len(test),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
            )
    return lines


def _git(*arguments: str) -> str:
    done = subprocess.run(
        ["git", *arguments],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def provenance(scale: str, seconds: float) -> dict[str, Any]:
    """Say what produced the lines: sources, versions, machine, protocol constants."""
    manifest = fetch_data.read_manifest()
    return {
        "scale": scale,
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "hcbr": hcbr.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "machine": platform.platform(),
        "seconds": round(seconds, 1),
        "datasets": {name: manifest["datasets"][name]["sha256"] for name in DATASETS},
        "policies": list(POLICIES),
        "epochs": list(EPOCHS),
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

    scale = "quick" if options.quick else "full"
    seeds = QUICK_SEEDS if options.quick else SEEDS
    limit = QUICK_CASES if options.quick else None
    output = options.output or HERE / ("results-quick" if options.quick else "results")
    try:
        fetch_data.fetch(DATASETS, check_only=True)
    except fetch_data.DataError as error:
        print(f"run: {error}", file=sys.stderr)
        return 1

    started = time.perf_counter()
    lines = []
    for name in DATASETS:
        for set_name, set_seeds in seeds.items():
            for seed in set_seeds:
                lines += repetition(name, set_name, seed, scale, limit)
        print(f"{name}: done after {time.perf_counter() - started:.0f} s", flush=True)
    seconds = time.perf_counter() - started

    output.mkdir(parents=True, exist_ok=True)
    with (output / "folds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    with (output / "run.json").open("w", encoding="utf-8") as stream:
        json.dump(provenance(scale, seconds), stream, indent=2)
        stream.write("\n")
    print(f"{len(lines)} lines in {seconds:.0f} s -> {output / 'folds.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
