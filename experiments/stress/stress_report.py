"""Turn the lines of ``stress_run.py`` into the report of PROTOCOL.md.

    python experiments/stress/stress_report.py

Reads ``results/``, checks that the lines are the run the protocol describes, and writes
``RESULTS.md``: every number of the report comes from here, none is typed by hand.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata

import stress_data
import stress_methods
import stress_run
import stress_synthetic

HERE = Path(__file__).resolve().parent
#: A difference is resolved when it is at least this many standard errors from zero...
Z_RESOLVED = 3.0
#: ...and at least this large, in area under the curve or in MCC.
SMALLEST_USEFUL = 0.01
METRICS = ("auc", "mcc")
#: The comparisons of the protocol on the datasets, in its order: first arm minus second arm.
PAIRS = (
    ("hcbr", "gbt"),
    ("hcbr", "rf"),
    ("hcbr", "lr_raw"),
    ("hcbr", "lr"),
    ("hcbr", "nb"),
    ("hcbr", "hcbr_0"),
    ("hcbr", "hcbr_raw"),
    ("hcbr_cv", "gbt"),
    ("hcbr_cv", "hcbr"),
    ("hcbr_cut", "hcbr"),
    ("hcbr_5", "hcbr"),
    ("hcbr_same", "hcbr"),
    ("hcbr_b4", "hcbr"),
    ("hcbr_b64", "hcbr"),
    ("lr", "lr_raw"),
)
#: The comparisons in MCC between arms whose cut is chosen the same way (amendment 1).
CUT_PAIRS = (("hcbr_cut", "gbt_cut"), ("hcbr_cut", "lr_cut"), ("hcbr_cut", "nb_cut"))
#: The differences given dataset by dataset: (first arm, second arm, metric).
PER_DATASET = (
    *((a, b, "auc") for a, b in PAIRS[:7]),
    ("hcbr_cut", "hcbr", "mcc"),
    *((a, b, "mcc") for a, b in CUT_PAIRS),
)
#: A cut is called misplaced (amendment 3) when the share of the cases answered class 1 and
#: the share of the training cases above the cut differ by more than this ratio...
MISPLACED_RATIO = 1.5
#: ...and by more than this.
MISPLACED_APART = 0.01
#: ...or when the arm answers one class only in at least this share of the folds.
ONE_CLASS_SHARE = 0.1
#: A fold answered with one class counts for that when the cut, had it carried over, left at
#: least this many of its cases on the other side.
ONE_CLASS_EXPECTED = 5
#: A dataset is unbalanced, for the prediction on the cut, below this share of its rarer class.
UNBALANCED = 0.2
Key = tuple[str, str, str]  # dataset or family, condition, arm
Values = dict[Key, dict[str, npt.NDArray[np.float64]]]


class ReportError(Exception):
    """The lines are not the run the protocol describes."""


@dataclass(frozen=True)
class Spec:
    """What a run must contain."""

    scale: str
    datasets: Mapping[str, tuple[int, int]]  # name -> rows, rows of class 1
    seeds: Mapping[str, tuple[int, ...]]
    synthetic_seeds: Mapping[str, tuple[int, ...]]
    sizes: stress_synthetic.Sizes


def full_spec() -> Spec:
    """Return what the full run of the protocol contains."""
    manifest = stress_data.read_manifest()
    return Spec(
        "full",
        {name: (entry["rows"], entry["minority"]) for name, entry in manifest.items()},
        stress_run.SEEDS,
        stress_run.SYNTHETIC_SEEDS,
        stress_synthetic.FULL,
    )


def quick_spec() -> Spec:
    """Return what ``stress_run.py --quick`` contains."""
    tables = {name: stress_run.made_up(name) for name in stress_run.QUICK_DATASETS}
    return Spec(
        "quick",
        {name: (len(t.labels), int(t.labels.sum())) for name, t in tables.items()},
        stress_run.QUICK_SEEDS,
        stress_run.QUICK_SEEDS,
        stress_synthetic.SMALL,
    )


def read(path: Path) -> list[dict[str, Any]]:
    """Read the lines of one part, with their numbers as numbers."""
    with lzma.open(path, "rt", encoding="utf-8", newline="") as handle:
        lines: list[dict[str, Any]] = list(csv.DictReader(handle))
    for entry in lines:
        for field in ("seed", "fold", "n_train", "n_test", "tp", "fp", "fn", "tn", "unconverged"):
            entry[field] = int(entry[field])
        entry["auc"] = float(entry["auc"])
    return lines


def _groups(
    lines: list[dict[str, Any]], spec: Spec, part: str
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for entry in lines:
        if entry["scale"] != spec.scale or entry["part"] != part:
            raise ReportError(f"a line of scale {entry['scale']!r} and part {entry['part']!r}")
        if entry["tp"] + entry["fp"] + entry["fn"] + entry["tn"] != entry["n_test"]:
            raise ReportError(f"counts do not add up to the cases held out: {entry}")
        if not 0.0 <= entry["auc"] <= 1.0:  # false for nan too
            raise ReportError(f"no area under the curve between 0 and 1: {entry}")
        groups[
            entry["dataset"], entry["condition"], entry["set"], entry["seed"], entry["fold"]
        ].append(entry)
    return groups


def _same_cases(group: list[dict[str, Any]], arms: Sequence[str], where: str) -> dict[str, Any]:
    """Check that a group holds each arm once, all on the same held-out cases."""
    found = Counter(entry["arm"] for entry in group)
    if found != Counter(arms):
        raise ReportError(
            f"{where}: arms {sorted(found.items())}, expected each of {list(arms)} once"
        )
    first = group[0]
    for entry in group:
        same = all(entry[f] == first[f] for f in ("n_train", "n_test"))
        if not same or entry["tp"] + entry["fn"] != first["tp"] + first["fn"]:
            raise ReportError(f"{where}: the arms did not answer the same cases")
    return first


def check_tabarena(lines: list[dict[str, Any]], spec: Spec) -> None:
    """Check that the lines are every dataset, repetition, fold and arm of the run, once each.

    The folds of a repetition must also hold every row of the dataset once.
    """
    groups = _groups(lines, spec, "tabarena")
    expected = {
        (name, "", set_name, seed, fold)
        for name in spec.datasets
        for set_name, seeds in spec.seeds.items()
        for seed in seeds
        for fold in range(stress_run.N_SPLITS)
    }
    if set(groups) != expected:
        raise ReportError(
            f"{len(set(groups) ^ expected)} folds missing or unexpected, such as "
            f"{sorted(set(groups) ^ expected, key=str)[:3]}"
        )
    held_out: dict[tuple[Any, ...], list[int]] = defaultdict(lambda: [0, 0])
    for key, group in groups.items():
        first = _same_cases(group, stress_methods.TABLE_ARMS, str(key))
        rows, rare = spec.datasets[key[0]]
        if first["n_train"] + first["n_test"] != rows:
            raise ReportError(f"{key}: {first['n_train']} + {first['n_test']} rows, not {rows}")
        # A stratified fold holds a third of each class, to within one row.
        positives = first["tp"] + first["fn"]
        for found, total in ((positives, rare), (first["n_test"] - positives, rows - rare)):
            if not total // stress_run.N_SPLITS <= found <= -(-total // stress_run.N_SPLITS):
                raise ReportError(f"{key}: a fold of {found} rows of a class of {total}")
        held_out[key[:4]][0] += first["n_test"]
        held_out[key[:4]][1] += first["tp"] + first["fn"]
    for key, (cases, positives) in held_out.items():
        if (cases, positives) != spec.datasets[key[0]]:
            raise ReportError(
                f"{key}: {cases} rows held out with {positives} of class 1, "
                f"expected {spec.datasets[key[0]]}"
            )


def check_synthetic(lines: list[dict[str, Any]], spec: Spec) -> None:
    """Check that the lines are every family, condition, sample and arm of the run, once each."""
    groups = _groups(lines, spec, "synthetic")
    expected = {
        (family, condition, set_name, seed, 0)
        for family in stress_synthetic.FAMILIES
        for condition in stress_synthetic.conditions(family, spec.sizes)
        for set_name, seeds in spec.synthetic_seeds.items()
        for seed in seeds
    }
    if set(groups) != expected:
        raise ReportError(
            f"{len(set(groups) ^ expected)} problems missing or unexpected, such as "
            f"{sorted(set(groups) ^ expected, key=str)[:3]}"
        )
    answered: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for key, group in groups.items():
        first = _same_cases(group, stress_run.synthetic_arms(key[0]), str(key))
        # The conditions of a family answer the same cases with the same labels, but for the
        # rule of `cut`, which changes with t.
        rule = key[1].split(",")[0] if key[0] == "cut" else ""
        answered[key[0], rule, key[2], key[3]].add(first["tp"] + first["fn"])
        dimension = key[0] == "dimension"
        sizes = (
            spec.sizes.dimension_train if dimension else spec.sizes.train,
            spec.sizes.dimension_test if dimension else spec.sizes.test,
        )
        if (first["n_train"], first["n_test"]) != sizes:
            raise ReportError(f"{key}: sizes {first['n_train']}, {first['n_test']}, not {sizes}")
    for key, counts in answered.items():
        if len(counts) != 1:
            raise ReportError(f"{key}: conditions of one sample with {sorted(counts)} of class 1")


def check_run(run: dict[str, Any], spec: Spec) -> None:
    """Check that the description of a run is that of the run the protocol describes."""
    if run["scale"] != spec.scale:
        raise ReportError(f"the run is of scale {run['scale']!r}, expected {spec.scale!r}")
    if spec.scale == "full" and run["uncommitted_changes"] is not False:
        raise ReportError("the run was not made from a clean commit")
    expected = {
        "datasets": list(spec.datasets),
        "families": list(stress_synthetic.FAMILIES),
        "table_arms": list(stress_methods.TABLE_ARMS),
        "set_arms": list(stress_methods.SET_ARMS),
        "n_splits": stress_run.N_SPLITS,
        "seeds": {k: list(v) for k, v in spec.seeds.items()},
        "synthetic_seeds": {k: list(v) for k, v in spec.synthetic_seeds.items()},
    }
    if spec.scale == "full":
        expected["datasets_list_sha256"] = hashlib.sha256(
            stress_data.MANIFEST.read_bytes()
        ).hexdigest()
    for field, value in expected.items():
        if run.get(field) != value:
            raise ReportError(f"the run was made with other {field} than those of this tree")


def metric(entry: dict[str, Any], name: str) -> float:
    """Return a metric of one line."""
    if name == "auc":
        return float(entry["auc"])
    return stress_methods.mcc(entry["tp"], entry["fp"], entry["fn"], entry["tn"])


def values(lines: list[dict[str, Any]], name: str, seeds: Mapping[str, tuple[int, ...]]) -> Values:
    """Return the value of each repetition, for each (dataset, condition, arm) and set of seeds.

    A value is the mean of the metric over the folds of the repetition; the values are in the
    order of the seeds.
    """
    folds: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for entry in lines:
        folds[
            entry["dataset"], entry["condition"], entry["arm"], entry["set"], entry["seed"]
        ].append(metric(entry, name))
    result: Values = defaultdict(dict)
    for dataset, condition, arm in {key[:3] for key in folds}:
        for set_name, set_seeds in seeds.items():
            result[dataset, condition, arm][set_name] = np.array(
                [np.mean(folds[dataset, condition, arm, set_name, seed]) for seed in set_seeds]
            )
    return result


@dataclass(frozen=True)
class Difference:
    """Hold a paired difference and what the rule of the protocol says of it.

    ``mean``: over the decision repetitions. ``sigma``: the standard deviation of the same
    difference over the noise repetitions.
    """

    mean: float
    sigma: float
    z: float
    resolved: bool

    @property
    def favours(self) -> int:
        """+1 when resolved for the first arm, -1 for the second, 0 when not resolved."""
        return 0 if not self.resolved else (1 if self.mean > 0 else -1)


def difference(noise: npt.NDArray[np.float64], decision: npt.NDArray[np.float64]) -> Difference:
    """Apply the rule of the protocol to the paired differences of the two sets of repetitions."""
    mean = float(np.mean(decision))
    sigma = float(np.std(noise, ddof=1))
    if sigma == 0:
        z = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    else:
        z = mean / (sigma / math.sqrt(len(decision)))
    return Difference(mean, sigma, z, abs(z) >= Z_RESOLVED and abs(mean) >= SMALLEST_USEFUL)


def compare(scores: Values, a: Key, b: Key) -> Difference:
    """Compare two (dataset, condition, arm) repetition by repetition: ``a`` minus ``b``."""
    return difference(
        scores[a]["noise"] - scores[b]["noise"], scores[a]["decision"] - scores[b]["decision"]
    )


def mean(scores: Values, key: Key) -> float:
    """Return the mean over the decision repetitions."""
    return float(np.mean(scores[key]["decision"]))


@dataclass(frozen=True)
class Prediction:
    """A prediction written in the protocol, and whether the run bore it out."""

    name: str
    statement: str
    held: bool
    found: str


def _count(differences: list[Difference], sign: int) -> int:
    return sum(d.favours == sign for d in differences)


def tabarena_predictions(scores: dict[str, Values], spec: Spec) -> list[Prediction]:
    """Evaluate the predictions of the protocol on the datasets."""
    names = list(spec.datasets)

    def over(metric_name: str, a: str, b: str, among: list[str]) -> list[Difference]:
        return [compare(scores[metric_name], (n, "", a), (n, "", b)) for n in among]

    unbalanced = [n for n in names if spec.datasets[n][1] / spec.datasets[n][0] < UNBALANCED]
    cases = [
        ("T1", "gbt", "hcbr", "auc", names, math.ceil(2 * len(names) / 3)),
        ("T2", "lr", "hcbr", "auc", names, math.ceil(len(names) / 2)),
        ("T3", "hcbr_cut", "hcbr", "mcc", unbalanced, math.ceil(len(unbalanced) / 2)),
        ("T4", "hcbr", "hcbr_raw", "auc", names, math.ceil(len(names) / 2)),
    ]
    result = []
    for name, a, b, metric_name, among, needed in cases:
        wins = _count(over(metric_name, a, b, among), 1)
        result.append(
            Prediction(
                name,
                f"`{a}` is resolved above `{b}` in {metric_name.upper()} on at least {needed} "
                f"of {len(among)} datasets",
                wins >= needed,
                f"{wins} of {len(among)}",
            )
        )
    return result


def synthetic_predictions(scores: Values) -> list[Prediction]:
    """Evaluate the predictions of the protocol on the made-up problems, in MCC."""

    def number(family: str, condition: str, arm: str) -> float:
        return mean(scores, (family, condition, arm))

    def pair(family: str, a: tuple[str, str], b: tuple[str, str]) -> Difference:
        return compare(scores, (family, *a), (family, *b))

    def said(d: Difference) -> str:
        return f"{d.mean:+.4f} ({'resolved' if d.resolved else 'not resolved'})"

    result = []
    encodings = ("encoding=set", "encoding=table")
    linear = [number("xor", e, arm) for e in encodings for arm in ("hcbr", "nb", "lr")]
    trees = [number("xor", e, "gbt") for e in encodings]
    result.append(
        Prediction(
            "S1",
            "on `xor`, `hcbr`, `nb` and `lr` stay within 0.1 of an MCC of 0 in both encodings, "
            "and `gbt` is above 0.9",
            all(abs(v) < 0.1 for v in linear) and all(v > 0.9 for v in trees),
            f"largest of the three in absolute value {max(abs(v) for v in linear):.4f}; "
            f"`gbt` at least {min(trees):.4f}",
        )
    )
    cuts = [
        pair("cut", (f"t={t},encoding=set", "hcbr_cut"), (f"t={t},encoding=set", "hcbr"))
        for t in (-3, 3)
    ]
    result.append(
        Prediction(
            "S2",
            "on `cut` with sets, at t = -3 and at t = 3, `hcbr_cut` is resolved above `hcbr`",
            all(d.favours == 1 for d in cuts),
            "; ".join(said(d) for d in cuts),
        )
    )
    tables = [
        pair("cut", (f"t={t},encoding=table", "hcbr"), (f"t={t},encoding=set", "hcbr"))
        for t in (-3, 3)
    ]
    result.append(
        Prediction(
            "S3",
            "on `cut`, at t = -3 and at t = 3, `hcbr` on the table encoding is resolved above "
            "`hcbr` on sets",
            all(d.favours == 1 for d in tables),
            "; ".join(said(d) for d in tables),
        )
    )
    last, none = f"kind=noise,copies={stress_synthetic.NOISE_COPIES[-1]}", "kind=noise,copies=0"
    hcbr_copies = pair("copies", (last, "hcbr"), (none, "hcbr"))
    lr_copies = pair("copies", (last, "lr"), (none, "lr"))
    result.append(
        Prediction(
            "S4",
            "on `copies`, writing a feature that decides nothing 100 times lowers `hcbr` by a "
            "resolved 0.05 or more, and moves `lr` by less than 0.02",
            hcbr_copies.favours == -1 and hcbr_copies.mean <= -0.05 and abs(lr_copies.mean) < 0.02,
            f"`hcbr` {said(hcbr_copies)}; `lr` {lr_copies.mean:+.4f}",
        )
    )
    orders = [
        pair("order", (f"order={o}", "hcbr"), ("order=shuffled", "hcbr"))
        for o in stress_synthetic.ORDERS[1:]
    ]
    result.append(
        Prediction(
            "S5",
            "on `order`, `hcbr` is a resolved 0.05 or more lower with class 0 first, and with "
            "class 1 first, than with the cases as drawn",
            all(d.favours == -1 and d.mean <= -0.05 for d in orders),
            "; ".join(said(d) for d in orders),
        )
    )
    worst = f"flipped={stress_synthetic.FLIPS[-1]}"
    noise = pair("label_noise", (worst, "hcbr_0"), (worst, "hcbr"))
    result.append(
        Prediction(
            "S6",
            "on `label_noise` with 30 % of the training labels flipped, `hcbr_0` is resolved "
            "above `hcbr`",
            noise.favours == 1,
            said(noise),
        )
    )
    return result


def same_answers(lines: list[dict[str, Any]], a: str, b: str) -> list[str]:
    """Return the datasets on which two arms have the same counts and score on every fold."""
    found: dict[tuple[Any, ...], dict[str, tuple[Any, ...]]] = defaultdict(dict)
    for e in lines:
        if e["arm"] in (a, b):
            found[e["dataset"], e["set"], e["seed"], e["fold"]][e["arm"]] = (
                e["tp"],
                e["fp"],
                e["fn"],
                e["tn"],
                e["auc"],
            )
    differ = {key[0] for key, arms in found.items() if arms.get(a) != arms.get(b)}
    return [name for name in dict.fromkeys(key[0] for key in found) if name not in differ]


def inner_share(entry: dict[str, Any]) -> float:
    """Return the share of the training cases above the cut of a line of an arm with a cut."""
    return float(entry["choice"].split("inner_share=")[1])


@dataclass(frozen=True)
class Cut:
    """Say where the cut of an arm fell on a dataset or a made-up problem.

    ``inner``: the share of the training cases above the cut, each scored by a fit that did not
    see it. ``answered``: the share of the cases answered class 1. Both are means over the
    folds of the decision repetitions. ``one_class``: the number of those ``folds`` in which
    the arm answered one class only. ``unexpected``: those of them in which the cut, had it
    carried over, left at least ``ONE_CLASS_EXPECTED`` cases on the other side.
    """

    inner: float
    answered: float
    one_class: int
    unexpected: int
    folds: int

    @property
    def misplaced(self) -> bool:
        """Apply the rule of amendment 3: the cut did not carry over to the final fit."""
        return (
            _apart(self.inner, self.answered)
            or _apart(1.0 - self.inner, 1.0 - self.answered)
            or self.unexpected >= ONE_CLASS_SHARE * self.folds
        )


def _apart(a: float, b: float) -> bool:
    low, high = sorted((a, b))
    return high - low > MISPLACED_APART and high > MISPLACED_RATIO * low


def _unexpected(entry: dict[str, Any]) -> bool:
    """Say whether a fold was answered with one class though the cut promised both."""
    above = entry["tp"] + entry["fp"]
    promised = inner_share(entry) * entry["n_test"]
    if above == 0:
        return bool(promised >= ONE_CLASS_EXPECTED)
    return bool(above == entry["n_test"] and entry["n_test"] - promised >= ONE_CLASS_EXPECTED)


def cuts(lines: list[dict[str, Any]]) -> dict[Key, Cut]:
    """Return where the cut of each arm with one fell, by (dataset or family, condition, arm)."""
    found: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    for e in lines:
        if e["set"] == "decision" and e["arm"] in stress_methods.CUT_ARMS:
            found[e["dataset"], e["condition"], e["arm"]].append(e)
    result = {}
    for key, folds in found.items():
        answered = [(e["tp"] + e["fp"]) / e["n_test"] for e in folds]
        result[key] = Cut(
            float(np.mean([inner_share(e) for e in folds])),
            float(np.mean(answered)),
            sum(a in (0.0, 1.0) for a in answered),
            sum(_unexpected(e) for e in folds),
            len(folds),
        )
    return result


def _cut_table(found: dict[Key, Cut], where: Sequence[tuple[str, str]]) -> list[str]:
    """Lay out where the cuts fell: one row per dataset or problem, one cell per arm."""
    cut_arms = list(stress_methods.CUT_ARMS)
    rows = []
    for dataset, condition in where:
        row: list[object] = [f"{dataset}, {condition}" if condition else dataset]
        for arm in cut_arms:
            cut = found[dataset, condition, arm]
            row.append(
                f"{cut.inner:.3f} / {cut.answered:.3f} / {cut.one_class} of {cut.folds}"
                + (" **misplaced**" if cut.misplaced else "")
            )
        rows.append(row)
    return _table(["", *(f"`{arm}`" for arm in cut_arms)], rows)


def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]], left: int = 1) -> list[str]:
    align = ["---"] * left + ["---:"] * (len(header) - left)
    return [_row(header), _row(align), *(_row(r) for r in rows), ""]


def _most(counted: tuple[str, int]) -> tuple[int, str]:
    return (-counted[1], counted[0])


def _z(d: Difference) -> str:
    return f"{d.z:+.1f}" if math.isfinite(d.z) else ("+inf" if d.z > 0 else "-inf")


def _ranks(scores: Values, names: list[str], arms: Sequence[str]) -> npt.NDArray[np.float64]:
    """Mean over the datasets of the rank of each arm, 1 for the best."""
    table = np.array([[mean(scores, (n, "", arm)) for arm in arms] for n in names])
    ranks: npt.NDArray[np.float64] = rankdata(-table, axis=1).mean(axis=0)
    return ranks


def _tabarena_sections(
    lines: list[dict[str, Any]], spec: Spec, partition: dict[str, Any]
) -> list[str]:
    names, arms = list(spec.datasets), stress_methods.TABLE_ARMS
    scores = {m: values(lines, m, spec.seeds) for m in METRICS}
    where_cut = cuts(lines)
    out = ["## Datasets", "", "### Predictions", ""]
    out += _table(
        ["prediction", "statement", "found", "held"],
        [
            [p.name, p.statement, p.found, "yes" if p.held else "no"]
            for p in tabarena_predictions(scores, spec)
        ],
        left=4,
    )
    out += [
        "Arms that are one and the same on a dataset, where its columns of numbers have too few "
        "distinct values for the number of intervals to matter. No difference between them can "
        "be resolved there, which bears on T4:",
        "",
    ]
    for other in ("hcbr_raw", "hcbr_b64", "hcbr_b4"):
        same = same_answers(lines, "hcbr", other)
        out.append(
            f"- `hcbr` and `{other}` gave the same answers and scores on every fold of "
            f"{len(same)} datasets: {', '.join(same) or 'none'}."
        )
    cut_arms = stress_methods.CUT_ARMS
    ranked = {
        "auc": [arm for arm in arms if arm not in cut_arms],  # a cut does not change the area
        "mcc": list(arms),
    }
    out += [
        "",
        "### Every arm, over the datasets",
        "",
        "In MCC an arm answers where it cuts. The arms named `_cut` choose their cut on the "
        "training rows; the others cut where their library does (`hcbr`: a support of 0). The "
        f"rank in MCC is among the {len(ranked['mcc'])} arms, and sets arms with a chosen cut "
        "next to arms without. An arm with a cut has the scores, and so the AUC, of the arm it "
        f"cuts: the rank in AUC is among the {len(ranked['auc'])} others.",
        "",
    ]
    rows = []
    for arm in arms:
        row: list[object] = [f"`{arm}`"]
        for m in METRICS:
            means = [mean(scores[m], (n, "", arm)) for n in names]
            if arm in ranked[m]:
                rank = f"{_ranks(scores[m], names, ranked[m])[ranked[m].index(arm)]:.2f}"
            else:
                rank = f"as `{cut_arms[arm]}`"
            row += [f"{np.mean(means):.4f}", f"{np.median(means):.4f}", rank]
        rows.append(row)
    out += _table(
        ["arm", "AUC mean", "AUC median", "AUC rank", "MCC mean", "MCC median", "MCC rank"], rows
    )
    for m in METRICS:
        out += [f"### Comparisons, {m.upper()}", ""]
        if m == "mcc":
            out += [
                "Between HCBR and another method, the comparisons of like with like are the last "
                "three, between arms that choose their cut the same way. `hcbr` minus `gbt`, "
                "`rf`, `lr_raw`, `lr` or `nb` sets a support cut at 0 against a probability cut "
                "at one half, and describes where each cuts as much as how each ranks.",
                "",
            ]
        rows = []
        for a, b in (*PAIRS, *CUT_PAIRS) if m == "mcc" else PAIRS:
            ds = [compare(scores[m], (n, "", a), (n, "", b)) for n in names]
            rows.append(
                [
                    f"`{a}` - `{b}`",
                    _count(ds, 1),
                    _count(ds, -1),
                    _count(ds, 0),
                    f"{np.mean([d.mean for d in ds]):+.4f}",
                    f"{np.median([d.mean for d in ds]):+.4f}",
                ]
            )
        header = [
            "difference",
            "resolved for the first",
            "for the second",
            "not resolved",
            "mean",
            "median",
        ]
        out += _table(header, rows)
        if m == "mcc":
            out += [
                "The same three comparisons on the datasets where the cut of neither arm is "
                'misplaced, by the rule under "Where the cuts fell":',
                "",
            ]
            rows = []
            for a, b in CUT_PAIRS:
                kept = [
                    n
                    for n in names
                    if not (where_cut[n, "", a].misplaced or where_cut[n, "", b].misplaced)
                ]
                ds = [compare(scores[m], (n, "", a), (n, "", b)) for n in kept]
                rows.append(
                    [
                        f"`{a}` - `{b}`",
                        len(kept),
                        _count(ds, 1),
                        _count(ds, -1),
                        _count(ds, 0),
                        f"{np.mean([d.mean for d in ds]):+.4f}" if ds else "-",
                        f"{np.median([d.mean for d in ds]):+.4f}" if ds else "-",
                    ]
                )
            out += _table([header[0], "datasets", *header[1:]], rows)
    for m in METRICS:
        out += [f"### {m.upper()} of each arm on each dataset", ""]
        out += _table(
            ["dataset", *(f"`{arm}`" for arm in arms)],
            [[n, *(f"{mean(scores[m], (n, '', arm)):.4f}" for arm in arms)] for n in names],
        )
    for a, b, m in PER_DATASET:
        out += [f"### `{a}` - `{b}` on each dataset, {m.upper()}", ""]
        rows = []
        for n in names:
            d = compare(scores[m], (n, "", a), (n, "", b))
            rows.append(
                [
                    n,
                    f"{d.mean:+.4f}",
                    f"{d.sigma:.4f}",
                    _z(d),
                    {1: f"yes, `{a}`", -1: f"yes, `{b}`", 0: "no"}[d.favours],
                ]
            )
        out += _table(["dataset", "mean", "sigma", "z", "resolved"], rows)
    out += [
        "### Share of the cases answered class 1",
        "",
        "Mean over the decision repetitions and their folds, next to the share of class 1. A "
        "cut that is misplaced shows here: it is chosen on fits on nine tenths of the training "
        "rows and applied to a fit on all of them, whose scores can be on another scale.",
        "",
    ]
    shown = [arm for cut, base in cut_arms.items() for arm in (base, cut)]
    answered: dict[tuple[str, str], list[float]] = defaultdict(list)
    for e in (e for e in lines if e["set"] == "decision" and e["arm"] in shown):
        answered[e["dataset"], e["arm"]].append((e["tp"] + e["fp"]) / e["n_test"])
    out += _table(
        ["dataset", "class 1", *(f"`{arm}`" for arm in shown)],
        [
            [
                n,
                f"{spec.datasets[n][1] / spec.datasets[n][0]:.3f}",
                *(f"{np.mean(answered[n, arm]):.3f}" for arm in shown),
            ]
            for n in names
        ],
    )
    out += [
        "### Where the cuts fell",
        "",
        "For each arm with a cut: the share of the training rows above its cut, each row scored "
        "by a fit that did not see it; the share of the held-out rows it answers class 1; and "
        "the folds, of those of the decision repetitions, in which it answered one class only. "
        "When the first two differ widely the cut did not carry over to the fit on all the "
        "training rows, and the MCC of the arm on that dataset says so and little else. A cut "
        f"is marked misplaced when the two shares differ by more than {MISPLACED_APART:g} and "
        f"the larger is more than {MISPLACED_RATIO:g} times the smaller; or when the same holds "
        "of the shares below the cut and answered class 0; or when, in at least "
        f"{ONE_CLASS_SHARE:.0%} of the folds, the arm answered one class only though the cut, "
        f"had it carried over, left at least {ONE_CLASS_EXPECTED} rows of the fold on the other "
        "side.",
        "",
    ]
    out += _cut_table(where_cut, [(n, "") for n in names])
    out += ["### Penalties chosen on each dataset", ""]
    penalties = []
    for n in names:
        row = [n]
        for arm in ("lr", "lr_raw"):
            chosen = Counter(
                e["choice"].removeprefix("alpha=")
                for e in lines
                if (e["dataset"], e["arm"], e["set"]) == (n, arm, "decision")
            )
            row.append(", ".join(f"{k} ({v})" for k, v in sorted(chosen.items(), key=_most)))
        penalties.append(row)
    out += _table(["dataset", "`lr`", "`lr_raw`"], penalties, left=3)
    out += ["### Settings chosen", ""]
    for arm in ("hcbr_cv", "lr", "lr_raw"):  # `lr_cut` chooses the penalty `lr` chooses
        chosen = Counter(e["choice"] for e in lines if e["arm"] == arm and e["set"] == "decision")
        out.append(
            f"- `{arm}`: "
            + ", ".join(f"{k} ({v})" for k, v in sorted(chosen.items(), key=lambda t: -t[1]))
        )
    unconverged = Counter({e["arm"]: 0 for e in lines})
    for e in lines:
        unconverged[e["arm"]] += e["unconverged"]
    late = {arm: count for arm, count in unconverged.items() if count}
    out += ["", f"Fits that stopped at their iteration limit: {late or 'none'}.", ""]
    out += ["### The partition HCBR builds on each dataset", ""]
    out += _table(
        ["dataset", "cases", "features", "elements", "elements of one feature", "largest element"],
        [
            [
                n,
                p["cases"],
                p["features"],
                p["elements"],
                f"{p['single_feature_elements'] / p['elements']:.1%}",
                p["largest_element"],
            ]
            for n, p in partition.items()
        ],
    )
    return out


def _synthetic_sections(lines: list[dict[str, Any]], spec: Spec) -> list[str]:
    scores = {m: values(lines, m, spec.synthetic_seeds) for m in METRICS}
    out = ["## Made-up problems", "", "### Predictions", ""]
    out += _table(
        ["prediction", "statement", "found", "held"],
        [
            [p.name, p.statement, p.found, "yes" if p.held else "no"]
            for p in synthetic_predictions(scores["mcc"])
        ],
        left=4,
    )
    positives: dict[tuple[str, str], list[float]] = defaultdict(list)
    for e in (e for e in lines if e["set"] == "decision"):
        positives[e["dataset"], e["condition"]].append((e["tp"] + e["fn"]) / e["n_test"])
    for family in stress_synthetic.FAMILIES:
        arms = stress_run.synthetic_arms(family)
        for m in ("mcc", "auc"):
            out += [f"### `{family}`, {m.upper()}", ""]
            rows = [
                [
                    condition,
                    f"{np.mean(positives[family, condition]):.3f}",
                    *(f"{mean(scores[m], (family, condition, arm)):.4f}" for arm in arms),
                ]
                for condition in stress_synthetic.conditions(family, spec.sizes)
            ]
            out += _table(["condition", "class 1", *(f"`{arm}`" for arm in arms)], rows)
    out += [
        "### Where the cuts fell on the made-up problems",
        "",
        "As for the datasets: training cases above the cut, cases answered class 1, and the "
        "samples of the decision repetitions in which the arm answered one class only.",
        "",
    ]
    out += _cut_table(
        cuts(lines),
        [
            (family, condition)
            for family in stress_synthetic.FAMILIES
            for condition in stress_synthetic.conditions(family, spec.sizes)
        ],
    )
    out += ["### Penalties `lr` chose on the made-up problems", ""]
    for family in stress_synthetic.FAMILIES:
        chosen = Counter(
            e["choice"]
            for e in lines
            if e["dataset"] == family and e["arm"] == "lr" and e["set"] == "decision"
        )
        out.append(
            f"- `{family}`: "
            + ", ".join(f"{k} ({v})" for k, v in sorted(chosen.items(), key=lambda t: -t[1]))
        )
    out.append("")
    return out


def _timing_section(path: Path, names: Sequence[str], run: dict[str, Any]) -> list[str]:
    about = path.with_suffix(".json")
    if not about.exists():
        raise ReportError("the seconds come without the commit they were measured at")
    described = json.loads(about.read_text(encoding="utf-8"))
    if (described["scale"], described["commit"]) != (run["scale"], run["commit"]):
        raise ReportError("the seconds were not measured at the commit of the run")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    timed = {(r["dataset"], r["arm"]) for r in rows}
    if timed != {(n, arm) for n in names for arm in stress_methods.TABLE_ARMS}:
        raise ReportError("the seconds are not those of the datasets and arms of the run")
    by: dict[str, dict[str, str]] = defaultdict(dict)
    sizes = {}
    for r in rows:
        by[r["dataset"]][r["arm"]] = r["seconds"]
        sizes[r["dataset"]] = r["n_train"]
    out = [
        "## Seconds",
        "",
        "One split of each dataset, one arm after the other, one thread: fitting and answering, "
        f"with the choices an arm makes on its training rows. Seed {described['seed']}, at the "
        "commit of the run. No score is kept from this pass.",
        "",
        "The seconds do not cover the same work in every arm. Turning the table into sets of "
        "features is counted for `hcbr_raw`, `hcbr_b4` and `hcbr_b64`, which each encode their "
        "own sets, and not for the arms that read the sets of the default intervals (`hcbr`, "
        "`hcbr_0`, `hcbr_5`, `hcbr_same`, `hcbr_cut`, `nb`, `nb_cut`, `lr`, `lr_cut`) nor for "
        "`hcbr_cv`, which finds its three encodings already made. `lr_raw`, `rf`, `gbt` and "
        "`gbt_cut` are counted with their own preparation of the columns. To compare `hcbr` with "
        "those, read `hcbr_b4` or `hcbr_b64`: the same algorithm with its encoding counted.",
        "",
    ]
    out += _table(
        ["dataset", "training rows", *(f"`{arm}`" for arm in arms)],
        [[n, sizes[n], *(f"{float(by[n][arm]):.2f}" for arm in arms)] for n in by],
    )
    return out


def report(results: Path, spec: Spec, complete: bool = True) -> str:
    """Check the results of a run and return its report."""
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    check_run(run, spec)
    tabarena = read(results / stress_run.FILES["tabarena"])
    synthetic = read(results / stress_run.FILES["synthetic"])
    if complete:
        check_tabarena(tabarena, spec)
        check_synthetic(synthetic, spec)
    partition = json.loads((results / "partition.json").read_text(encoding="utf-8"))
    if list(partition) != list(spec.datasets):
        raise ReportError("the partitions described are not those of the datasets of the run")
    out = [
        "# Stress benchmark: results",
        "",
        "Written by `stress_report.py` from `results/`. Not edited by hand. The protocol is in "
        "[PROTOCOL.md](PROTOCOL.md); what the numbers allow one to say is in "
        "[README.md](README.md).",
        "",
        f"- Commit of the run: `{run['commit']}`, uncommitted changes: "
        f"{str(run['uncommitted_changes']).lower()}",
        f"- hcbr {run['hcbr']} (extension SHA-256 `{run['extension_sha256']}`), "
        f"Python {run['python']}, NumPy {run['numpy']}, SciPy {run['scipy']}, "
        f"pandas {run['pandas']}, "
        f"scikit-learn {run['scikit_learn']}, LightGBM {run['lightgbm']}",
        f"- {run['machine']}, {run['jobs']} processes, {run['seconds']} s, "
        f"{run.get('repetitions_read_from_a_checkpoint', 0)} repetitions read from a checkpoint "
        "of an earlier start at the same commit",
        f"- {len(tabarena)} lines on {len(spec.datasets)} datasets, {len(synthetic)} lines on "
        "made-up problems",
        "",
        "A value is the mean over the decision repetitions. A difference is resolved when its mean "
        f"over the decision repetitions is at least {SMALLEST_USEFUL} and at least {Z_RESOLVED:g} "
        "standard errors from zero, with the standard deviation of the same difference over the "
        "noise repetitions.",
        "",
    ]
    out += _tabarena_sections(tabarena, spec, partition)
    out += _synthetic_sections(synthetic, spec)
    if (results / "timing.csv").exists():
        out += _timing_section(results / "timing.csv", list(spec.datasets), run)
    return "\n".join(out).rstrip("\n") + "\n"


def main(arguments: list[str] | None = None) -> int:
    """Write the report of the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE / "RESULTS.md")
    parser.add_argument("--quick", action="store_true", help="the results of a --quick run")
    options = parser.parse_args(arguments)
    try:
        text = report(options.results, quick_spec() if options.quick else full_spec())
    except ReportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    options.output.write_text(text, encoding="utf-8")
    print(f"report -> {options.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
