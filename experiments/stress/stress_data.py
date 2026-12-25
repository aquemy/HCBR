"""The datasets of the stress benchmark: TabArena's binary classification datasets, from OpenML.

    python experiments/stress/stress_data.py            # download and check every dataset
    python experiments/stress/stress_data.py churn      # only these

``datasets.toml`` lists them. A dataset is downloaded once, checked against that list, and kept
under ``data/openml``, which git ignores.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.datasets import fetch_openml

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "datasets.toml"
CACHE = HERE.parents[1] / "data" / "openml"
REQUIRED = ("openml_id", "version", "target", "rows", "columns", "minority", "missing_cells")


class DataError(Exception):
    """A dataset is not the one the list describes."""


@dataclass(frozen=True)
class Dataset:
    """One dataset: its columns, and its labels with 1 for the less frequent class."""

    name: str
    frame: pd.DataFrame
    labels: npt.NDArray[np.int8]


def read_manifest(path: Path = MANIFEST) -> dict[str, dict[str, Any]]:
    """Return the datasets of the list, by name, in the order of the file."""
    with path.open("rb") as handle:
        manifest = tomllib.load(handle)
    datasets: dict[str, dict[str, Any]] = manifest.get("datasets", {})
    if not datasets:
        raise DataError(f"{path}: no dataset")
    for name, entry in datasets.items():
        for key in REQUIRED:
            if key not in entry:
                raise DataError(f"{path}: dataset {name!r} has no {key!r}")
    return datasets


def positive_label(target: pd.Series[Any]) -> Any:
    """Return the label of class 1: the less frequent one, or the last in order when tied."""
    counts = target.value_counts()
    if len(counts) != 2:
        raise DataError(f"expected two classes, found {len(counts)}")
    ordered = sorted(counts.index.tolist(), key=str)
    if counts[ordered[0]] < counts[ordered[1]]:
        return ordered[0]
    return ordered[1]


def build(name: str, entry: dict[str, Any], frame: pd.DataFrame, target: pd.Series[Any]) -> Dataset:
    """Check a downloaded table against its entry of the list and label it.

    Raises
    ------
    DataError
        When the target, the shape, the class counts or the number of missing cells differ.
    """
    if target.name != entry["target"]:
        raise DataError(f"{name}: target is {target.name!r}, expected {entry['target']!r}")
    if target.isna().any():
        raise DataError(f"{name}: the target has missing values")
    shape = (len(frame), frame.shape[1] + 1)
    if shape != (entry["rows"], entry["columns"]):
        raise DataError(
            f"{name}: {shape[0]} rows and {shape[1]} columns, "
            f"expected {entry['rows']} and {entry['columns']}"
        )
    labels = (target == positive_label(target)).to_numpy().astype(np.int8)
    if int(labels.sum()) != entry["minority"]:
        raise DataError(
            f"{name}: {int(labels.sum())} rows of the less frequent class, "
            f"expected {entry['minority']}"
        )
    missing = int(frame.isna().sum().sum())
    if missing != entry["missing_cells"]:
        raise DataError(f"{name}: {missing} missing cells, expected {entry['missing_cells']}")
    return Dataset(name, frame.reset_index(drop=True), labels)


def _download(entry: dict[str, Any], cache_dir: Path) -> tuple[pd.DataFrame, pd.Series[Any], Any]:
    bunch = fetch_openml(
        data_id=entry["openml_id"], as_frame=True, parser="auto", data_home=cache_dir
    )
    return bunch.data, bunch.target, bunch.details


def load(
    name: str,
    *,
    cache_dir: Path = CACHE,
    manifest: dict[str, dict[str, Any]] | None = None,
    download: Callable[
        [dict[str, Any], Path], tuple[pd.DataFrame, pd.Series[Any], Any]
    ] = _download,
) -> Dataset:
    """Return a dataset of the list, downloading it the first time.

    The checked table is kept next to the download, so that later calls do not parse it again.
    """
    entries = read_manifest() if manifest is None else manifest
    if name not in entries:
        raise DataError(f"unknown dataset {name!r}")
    entry = entries[name]
    kept = cache_dir / "checked" / f"{entry['openml_id']}-v{entry['version']}.pickle"
    if kept.exists():
        with kept.open("rb") as handle:
            frame, target = pickle.load(handle)
    else:
        frame, target, details = download(entry, cache_dir)
        found = (str(details["name"]), int(details["version"]))
        if found != (name, entry["version"]):
            raise DataError(
                f"OpenML {entry['openml_id']} is {found[0]!r} version {found[1]}, "
                f"expected {name!r} version {entry['version']}"
            )
    dataset = build(name, entry, frame, target)
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        with kept.open("wb") as handle:
            pickle.dump((frame, target), handle)
    return dataset


@lru_cache(maxsize=1)
def cached(name: str) -> Dataset:
    """Return a dataset of the list, keeping the last one read by the process.

    One and not all of them: a process of a run answers many repetitions of a dataset in a
    row, and thirty tables in each of several processes is memory the machine may not have.
    """
    return load(name)


def main(arguments: list[str] | None = None) -> int:
    """Download and check the datasets named, or all of them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="datasets of datasets.toml; all when none")
    options = parser.parse_args(arguments)
    manifest = read_manifest()
    try:
        for name in options.names or list(manifest):
            dataset = load(name, manifest=manifest)
            print(f"{name}: {len(dataset.labels)} rows, {int(dataset.labels.sum())} positive")
    except DataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
