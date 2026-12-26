"""Turn the lines of ``ladder_run.py`` into the report of PROTOCOL.md.

    python experiments/order_ladder/ladder_report.py

Reads ``results/``, checks that the lines are the run the protocol describes, and writes
``RESULTS.md``: every number of the report comes from here, none is typed by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import ladder_kernel
import ladder_methods
import ladder_run
import stress_data
import stress_report
import stress_run
import stress_synthetic
from stress_report import Difference, Prediction, ReportError, Values

HERE = Path(__file__).resolve().parent
STRESS_RESULTS = HERE.parent / "stress" / "results"
#: The counted read and the solved read the predictions are about.
COUNTED = "tw_kvA"
SOLVED = "tw_kvA_ridge"
#: Below this, a gap between two bars is no gap, and a prediction about closing it is void.
SMALLEST_GAP = 0.005
#: Datasets on which, in the stress benchmark, the boosted trees were at least 0.02 of area
#: under the curve above the better of the two logistic regressions.
HEAVY = (
    "churn",
    "customer_satisfaction_in_airline",
    "hazelnut-spread-contaminant-detection",
    "in_vehicle_coupon_recommendation",
    "jm1",
    "online_shoppers_intention",
    "polish_companies_bankruptcy",
)
#: Datasets on which they were at most 0.005 above it, or below.
ENOUGH = (
    "APSFailure",
    "Amazon_employee_access",
    "Diabetes130US",
    "E-CommereShippingData",
    "Fitness_Club",
    "HR_Analytics_Job_Change_of_Data_Scientists",
    "Is-this-a-good-customer",
    "NATICUSdroid",
    "bank-marketing",
    "blood-transfusion-service-center",
    "coil2000_insurance_policies",
    "credit-g",
    "credit_card_clients_default",
    "diabetes",
    "heloc",
    "kddcup09_appetency",
    "qsar-biodeg",
    "seismic-bumps",
)
#: The better of the two logistic regressions on each interaction-heavy dataset, in the stress
#: benchmark: the bar a read has to leave behind there.
LINEAR = {
    "churn": "lr",
    "customer_satisfaction_in_airline": "lr",
    "hazelnut-spread-contaminant-detection": "lr_raw",
    "in_vehicle_coupon_recommendation": "lr",
    "jm1": "lr",
    "online_shoppers_intention": "lr",
    "polish_companies_bankruptcy": "lr_raw",
}
Seeds = Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class Spec:
    """What a run must contain: its scale, the rows of each dataset, its seeds and its groups."""

    scale: str
    rows: Mapping[str, int]
    seeds: Seeds
    synthetic_seeds: Seeds
    sizes: stress_synthetic.Sizes
    heavy: tuple[str, ...]
    enough: tuple[str, ...]
    linear: Mapping[str, str]

    @property
    def all_stored(self) -> list[str]:
        """Return the datasets whose training rows are all stored by a counted read."""
        return [
            name
            for name, rows in self.rows.items()
            if rows - rows // stress_run.N_SPLITS <= ladder_methods.MEMORY
        ]

    @property
    def few_rows(self) -> list[str]:
        """Return the datasets whose training rows are all stored by a solved read."""
        return [
            name
            for name, rows in self.rows.items()
            if rows - rows // stress_run.N_SPLITS <= ladder_methods.SMALL
        ]


def full_spec() -> Spec:
    """Return what the full run of the protocol contains."""
    manifest = stress_data.read_manifest()
    return Spec(
        "full",
        {name: entry["rows"] for name, entry in manifest.items()},
        ladder_run.SEEDS,
        ladder_run.SYNTHETIC_SEEDS,
        stress_synthetic.FULL,
        HEAVY,
        ENOUGH,
        LINEAR,
    )


def quick_spec() -> Spec:
    """Return what ``ladder_run.py --quick`` contains; its groups of datasets mean nothing."""
    names = stress_run.QUICK_DATASETS
    return Spec(
        "quick",
        {name: len(stress_run.made_up(name).labels) for name in names},
        stress_run.QUICK_SEEDS,
        stress_run.QUICK_SEEDS,
        stress_synthetic.SMALL,
        names[:1],
        names[1:],
        dict.fromkeys(names[:1], "lr"),
    )


def conditions(family: str) -> list[str]:
    """Return the conditions of a family of made-up problems."""
    return [p.condition for p in stress_synthetic.problems(family, 0, stress_synthetic.SMALL)]


def check(lines: list[dict[str, Any]], spec: Spec, part: str) -> None:
    """Check that the lines of one part are those of the run the protocol describes."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for entry in lines:
        if entry["scale"] != spec.scale or entry["part"] != part:
            raise ReportError(f"a line of scale {entry['scale']!r} and part {entry['part']!r}")
        if entry["tp"] + entry["fp"] + entry["fn"] + entry["tn"] != entry["n_test"]:
            raise ReportError(f"counts do not add up to the cases held out: {entry}")
        if not 0.0 <= entry["auc"] <= 1.0:  # false for nan too
            raise ReportError(f"no area under the curve: {entry}")
        groups[
            entry["dataset"], entry["condition"], entry["set"], entry["seed"], entry["fold"]
        ].append(entry)

    table = part == "tabarena"
    seeds = spec.seeds if table else spec.synthetic_seeds
    arms = ladder_methods.TABLE_ARMS if table else ladder_methods.SET_ARMS
    found: dict[tuple[str, str, int], list[tuple[str, int, dict[str, Any]]]] = defaultdict(list)
    for (name, condition, set_name, seed, fold), group in groups.items():
        first = stress_report._same_cases(
            group, arms, f"{name} {condition} seed {seed} fold {fold}"
        )
        found[name, set_name, seed].append((condition, fold, first))
    expected = {
        (name, set_name, seed)
        for name in (spec.rows if table else ladder_run.FAMILIES)
        for set_name, set_seeds in seeds.items()
        for seed in set_seeds
    }
    if set(found) != expected:
        odd = sorted(set(found) ^ expected)[:3]
        raise ReportError(f"the repetitions are not those of the protocol, for example {odd}")
    for (name, _, seed), held in found.items():
        where = f"{name}, seed {seed}"
        if table:
            if sorted(fold for _, fold, _ in held) != list(range(stress_run.N_SPLITS)):
                raise ReportError(f"{where}: folds {sorted(fold for _, fold, _ in held)}")
            if sum(first["n_test"] for _, _, first in held) != spec.rows[name]:
                raise ReportError(f"{where}: the folds do not hold every row once")
            if any(first["n_train"] + first["n_test"] != spec.rows[name] for _, _, first in held):
                raise ReportError(f"{where}: a fold does not use every row")
        else:
            if sorted(condition for condition, _, _ in held) != sorted(conditions(name)):
                raise ReportError(f"{where}: conditions {sorted(c for c, _, _ in held)}")
            sizes = (spec.sizes.train, spec.sizes.test)
            if any((first["n_train"], first["n_test"]) != sizes for _, _, first in held):
                raise ReportError(f"{where}: not {sizes} cases to learn from and to answer")


def check_run(described: dict[str, Any], spec: Spec) -> None:
    """Check that the record of the run is that of the run the protocol describes."""
    expected = {
        "scale": spec.scale,
        "table_arms": list(ladder_methods.TABLE_ARMS),
        "set_arms": list(ladder_methods.SET_ARMS),
        "families": list(ladder_run.FAMILIES),
        "datasets": list(spec.rows),
        "seeds": {k: list(v) for k, v in spec.seeds.items()},
        "synthetic_seeds": {k: list(v) for k, v in spec.synthetic_seeds.items()},
        "n_splits": stress_run.N_SPLITS,
        "memory": ladder_methods.MEMORY,
        "small": ladder_methods.SMALL,
        "sample": ladder_methods.SAMPLE,
        "settings_of_the_tuned_trees": ladder_methods.CONFIGS,
        "rhos": list(ladder_kernel.RHOS),
        "neighbours": list(ladder_kernel.NEIGHBOURS),
        "rhos_of_the_solved_reads": list(ladder_methods.RIDGE_RHOS),
        "penalties": list(ladder_methods.PENALTIES),
    }
    if spec.scale == "full":
        expected["uncommitted_changes"] = False
        expected["datasets_list_sha256"] = hashlib.sha256(
            stress_data.MANIFEST.read_bytes()
        ).hexdigest()
    for field, value in expected.items():
        if field not in described or described[field] != value:
            found = described.get(field, "missing")
            raise ReportError(f"run.json: {field} is {found!r}, not {value!r}")
    for field in ("commit", "seconds", "jobs"):
        if field not in described:
            raise ReportError(f"run.json: no {field}")


def reproduced(lines: list[dict[str, Any]], theirs: list[dict[str, Any]]) -> tuple[int, int]:
    """Count the lines that the stress benchmark also wrote, and those that are the same there.

    A line is the same when its counts, its area under the curve and its choice are.
    """
    fields = ("tp", "fp", "fn", "tn", "auc", "choice", "n_train", "n_test")
    there = {
        (e["dataset"], e["condition"], e["set"], e["seed"], e["fold"], e["arm"]): e for e in theirs
    }
    shared = same = 0
    for entry in lines:
        key = (
            entry["dataset"],
            entry["condition"],
            entry["set"],
            entry["seed"],
            entry["fold"],
            entry["arm"],
        )
        if key in there:
            shared += 1
            same += all(entry[f] == there[key][f] for f in fields)
    return shared, same


def check_reproduced(
    lines: list[dict[str, Any]], theirs: list[dict[str, Any]], bars: Sequence[str]
) -> int:
    """Check that every line of a bar of the stress benchmark is the line it wrote; count them."""
    expected = sum(entry["arm"] in bars for entry in lines)
    shared, same = reproduced(lines, theirs)
    if shared != expected or same != shared:
        raise ReportError(
            f"of {expected} lines of the arms of the stress benchmark, it wrote {shared} "
            f"and {same} are the same there"
        )
    return same


def over(scores: Values, names: Sequence[str], arm: str) -> dict[str, npt.NDArray[np.float64]]:
    """Return, for each set of seeds, the mean over ``names`` of an arm at each repetition."""
    return {
        set_name: np.mean([scores[name, "", arm][set_name] for name in names], axis=0)
        for set_name in ("noise", "decision")
    }


def gap(scores: Values, names: Sequence[str], a: str, b: str, less: float = 1.0) -> Difference:
    """Compare two arms on the mean over ``names``: ``a`` minus ``less`` times ``b``."""
    first, second = over(scores, names, a), over(scores, names, b)
    return stress_report.difference(
        first["noise"] - less * second["noise"], first["decision"] - less * second["decision"]
    )


def _shown(d: Difference) -> str:
    return f"{d.mean:+.4f} (z {stress_report._z(d)})"


def _above(d: Difference, least: float) -> bool:
    """Say whether a difference is at least ``least`` and at least 3 standard errors above 0."""
    return d.mean >= least and d.z >= stress_report.Z_RESOLVED


def closed(
    scores: Values,
    names: Sequence[str],
    arm: str,
    low: Mapping[str, str],
    high: str,
    base: Mapping[str, str] | None = None,
) -> tuple[Difference, float, float]:
    """Set what an arm gains over a low bar against what a high bar gains over its base.

    ``low``: the low bar of each dataset of ``names``; ``base``: that of the high bar, the same
    if not given, in which case the gap is the one from the low bar to the high one. Returns
    the margin by which the arm gains more than half of the gap, the gap, and the share of it
    the arm gains; no share when there is no gap.
    """
    base = low if base is None else base
    sets = ("noise", "decision")
    risen = {
        s: np.mean([scores[n, "", arm][s] - scores[n, "", low[n]][s] for n in names], axis=0)
        for s in sets
    }
    gap_ = {
        s: np.mean([scores[n, "", high][s] - scores[n, "", base[n]][s] for n in names], axis=0)
        for s in sets
    }
    margin = stress_report.difference(*(risen[s] - 0.5 * gap_[s] for s in sets))
    whole = float(np.mean(gap_["decision"]))
    share = float(np.mean(risen["decision"])) / whole if whole >= SMALLEST_GAP else float("nan")
    return margin, whole, share


def _closed(margin: Difference, whole: float, share: float) -> str:
    if whole < SMALLEST_GAP:
        return f"no gap to close: {whole:+.4f}"
    return f"{share:.0%} of a gap of {whole:+.4f}; margin {_shown(margin)}"


def table_predictions(scores: Values, spec: Spec) -> list[Prediction]:
    """Return the predictions of the protocol on the datasets, each with what was found."""
    everything = list(spec.rows)
    pairs = gap(scores, spec.heavy, "t_kv2_ridge", "t_kv1_ridge")
    no_loss = gap(scores, spec.enough, "t_kv2_ridge", "t_kv1_ridge")
    ladder, ladder_gap, ladder_share = closed(
        scores,
        spec.heavy,
        "t_kvA_ridge",
        dict.fromkeys(spec.heavy, "t_kv1_ridge"),
        "gbt_tuned_3k",
        dict.fromkeys(spec.heavy, "gbt_add_3k"),
    )
    cells = gap(scores, everything, "t_kvA_ridge", "s_kvA_ridge")
    solving = gap(scores, everything, SOLVED, "tw_kvA_3k")
    steep = gap(scores, everything, COUNTED, "tw_kv1")
    neighbours = gap(scores, everything, COUNTED, "tw_knn")
    hcbr = gap(scores, everything, COUNTED, "hcbr")
    enough = gap(scores, spec.enough, COUNTED, "lr")
    reach, reach_gap, reach_share = closed(scores, spec.heavy, COUNTED, spec.linear, "gbt_tuned")
    trees = gap(scores, everything, COUNTED, "gbt")
    same_rows = gap(scores, everything, SOLVED, "gbt_3k")
    return [
        Prediction(
            "L1",
            "interaction-heavy: t_kv2_ridge is at least 0.01 above t_kv1_ridge, by 3 standard "
            "errors",
            _above(pairs, 0.01),
            _shown(pairs),
        ),
        Prediction(
            "L2",
            "linear-enough: t_kv2_ridge is at most 0.005 below t_kv1_ridge",
            no_loss.mean >= -0.005,
            _shown(no_loss),
        ),
        Prediction(
            "L3",
            "interaction-heavy: t_kvA_ridge gains over t_kv1_ridge at least half of what "
            "gbt_tuned_3k gains over gbt_add_3k",
            ladder_gap >= SMALLEST_GAP and ladder.mean >= 0,
            _closed(ladder, ladder_gap, ladder_share),
        ),
        Prediction(
            "L4",
            "all: t_kvA_ridge is at least 0.005 above s_kvA_ridge",
            cells.mean >= 0.005,
            _shown(cells),
        ),
        Prediction(
            "L5",
            f"all: {SOLVED} is at least 0.005 above tw_kvA_3k, by 3 standard errors",
            _above(solving, 0.005),
            _shown(solving),
        ),
        Prediction(
            "C1",
            f"all: {COUNTED} is at least 0.02 above tw_kv1, by 3 standard errors",
            _above(steep, 0.02),
            _shown(steep),
        ),
        Prediction(
            "C2",
            f"all: {COUNTED} is at least 0.01 above tw_knn, by 3 standard errors",
            _above(neighbours, 0.01),
            _shown(neighbours),
        ),
        Prediction(
            "B1",
            f"all: {COUNTED} is at least 0.02 above hcbr, by 3 standard errors",
            _above(hcbr, 0.02),
            _shown(hcbr),
        ),
        Prediction(
            "B2",
            f"linear-enough: {COUNTED} is at most 0.005 below lr",
            enough.mean >= -0.005,
            _shown(enough),
        ),
        Prediction(
            "B3",
            f"interaction-heavy: {COUNTED} closes at least half of the gap from the better "
            "logistic regression to gbt_tuned",
            reach_gap >= SMALLEST_GAP and reach.mean >= 0,
            _closed(reach, reach_gap, reach_share),
        ),
        Prediction(
            "B4",
            f"all: {COUNTED} is at most 0.01 below gbt",
            trees.mean >= -0.01,
            _shown(trees),
        ),
        Prediction(
            "B5",
            f"all: {SOLVED} is at most 0.01 below gbt_3k",
            same_rows.mean >= -0.01,
            _shown(same_rows),
        ),
    ]


def _mean(scores: Values, family: str, condition: str, arm: str) -> float:
    return stress_report.mean(scores, (family, condition, arm))


def synthetic_predictions(scores: Values) -> list[Prediction]:
    """Return the predictions of the protocol on the made-up problems."""
    table, noisy = "encoding=table", "flipped=0.3"

    def xor(arm: str) -> float:
        return _mean(scores, "xor", table, arm)

    def flipped(a: str, b: str) -> Difference:
        return stress_report.compare(scores, ("label_noise", noisy, a), ("label_noise", noisy, b))

    return [
        Prediction(
            "M1",
            "exclusive or, table encoding: s_kv1_ridge is between 0.45 and 0.55, s_kv2_ridge at "
            "least 0.90",
            0.45 <= xor("s_kv1_ridge") <= 0.55 and xor("s_kv2_ridge") >= 0.90,
            f"s_kv1_ridge {xor('s_kv1_ridge'):.4f}, s_kv2_ridge {xor('s_kv2_ridge'):.4f}",
        ),
        Prediction(
            "M2",
            "exclusive or, table encoding: s_kv2 is below 0.60 and s_kvA at least 0.70",
            xor("s_kv2") < 0.60 and xor("s_kvA") >= 0.70,
            f"s_kv2 {xor('s_kv2'):.4f}, s_kvA {xor('s_kvA'):.4f}",
        ),
        Prediction(
            "M3",
            "exclusive or, table encoding: s_kvA is at least 0.05 below s_kv2_ridge",
            xor("s_kvA") <= xor("s_kv2_ridge") - 0.05,
            f"s_kvA {xor('s_kvA'):.4f}, s_kv2_ridge {xor('s_kv2_ridge'):.4f}",
        ),
        Prediction(
            "M4",
            "30 % of the labels flipped: s_kvA is at most 0.01 below s_kv1",
            flipped("s_kvA", "s_kv1").mean >= -0.01,
            _shown(flipped("s_kvA", "s_kv1")),
        ),
        Prediction(
            "M5",
            "30 % of the labels flipped: s_kv2_ridge is at most 0.02 below s_kv1_ridge",
            flipped("s_kv2_ridge", "s_kv1_ridge").mean >= -0.02,
            _shown(flipped("s_kv2_ridge", "s_kv1_ridge")),
        ),
        Prediction(
            "M6",
            "30 % of the labels flipped: s_kvA is at least 0.05 above hcbr",
            flipped("s_kvA", "hcbr").mean >= 0.05,
            _shown(flipped("s_kvA", "hcbr")),
        ),
    ]


def _table(header: Sequence[str], rows: Sequence[Sequence[object]], left: int = 1) -> list[str]:
    return stress_report._table(header, rows, left)


def _predictions(found: list[Prediction]) -> list[str]:
    return _table(
        ["prediction", "statement", "found", "held"],
        [[p.name, p.statement, p.found, "yes" if p.held else "no"] for p in found],
        left=3,
    )


def _choices(lines: list[dict[str, Any]], name: str, arm: str, field: str) -> str:
    """Return the median of what an arm chose on the folds of the decision repetitions."""
    chosen = [
        float(entry["choice"].split(f"{field}=")[1].split(",")[0])
        for entry in lines
        if entry["arm"] == arm and entry["dataset"] == name and entry["set"] == "decision"
    ]
    return f"{statistics.median(chosen):g}" if chosen else ""


def _differences(
    scores: Values, groups: Sequence[tuple[str, Sequence[str]]], pairs: Sequence[tuple[str, str]]
) -> list[str]:
    return _table(
        ["first arm", "second arm", *(f"{name} ({len(names)})" for name, names in groups)],
        [[a, b, *(_shown(gap(scores, names, a, b)) for _, names in groups)] for a, b in pairs],
        left=2,
    )


def across(scores: Values, names: Sequence[str], a: str, b: str) -> tuple[float, float, int, int]:
    """Describe ``a`` minus ``b`` dataset by dataset, on the decision repetitions.

    Returns the mean and the median over ``names`` of the difference of a dataset, and how many
    datasets are above and below 0.
    """
    each = np.array(
        [
            stress_report.mean(scores, (name, "", a)) - stress_report.mean(scores, (name, "", b))
            for name in names
        ]
    )
    return (
        float(each.mean()),
        float(np.median(each)),
        int((each > 0).sum()),
        int((each < 0).sum()),
    )


#: The differences given dataset by dataset: the ladder, then the solved read without and with
#: the weights of the columns against each bar, then the counted read.
ACROSS: tuple[tuple[str, str], ...] = (
    ("t_kv2_ridge", "t_kv1_ridge"),
    ("t_kvA_ridge", "t_kv2_ridge"),
    ("t_kvA_ridge", "t_kv1_ridge"),
    ("gbt_tuned_3k", "gbt_add_3k"),
    ("t_kvA_ridge", "s_kvA_ridge"),
    ("t_kvA_ridge", "t_kvA_3k"),
    (SOLVED, "t_kvA_ridge"),
    ("t_kvA_ridge", "lr_3k"),
    ("t_kvA_ridge", "gbt_3k"),
    ("t_kvA_ridge", "gbt_tuned_3k"),
    (SOLVED, "gbt_3k"),
    (SOLVED, "gbt_tuned_3k"),
    ("t_kvA_ridge", "lr"),
    ("t_kvA_ridge", "gbt"),
    ("t_kvA_ridge", "gbt_tuned"),
    ("t_kvA_ridge", "cat"),
    (SOLVED, "gbt_tuned"),
    (SOLVED, "cat"),
    (COUNTED, "hcbr"),
    (COUNTED, "tw_knn"),
    (COUNTED, "lr"),
    (COUNTED, "lr_10k"),
    (COUNTED, "gbt"),
    (COUNTED, "gbt_tuned"),
)


def _across_section(scores: Values, spec: Spec) -> list[str]:
    everything = list(spec.rows)
    few = spec.few_rows
    groups: list[tuple[str, Sequence[str]]] = [
        ("all", everything),
        ("interaction-heavy", spec.heavy),
        (f"at most {ladder_methods.SMALL} training rows", few),
        ("more training rows", [name for name in everything if name not in few]),
    ]
    groups = [group for group in groups if group[1]]

    def cell(names: Sequence[str], a: str, b: str) -> str:
        mean, median, up, down = across(scores, names, a, b)
        return f"{mean:+.4f}, {median:+.4f}, {up}/{down}"

    out = [
        "### Across the datasets",
        "",
        "Not in the protocol: added after the results were seen, on the advice of their review. "
        "The z of the tables above measures how a mean over these datasets moves when their "
        "rows are shuffled and split again; it says nothing of other datasets. Here each "
        "dataset counts once: first arm minus second arm on the decision repetitions, as the "
        "mean over the datasets, their median, and the number of datasets above 0 and below. "
        f"With at most {ladder_methods.SMALL} training rows, every arm sees the same rows; "
        f"with more, an arm named `_3k` and a solved read keep {ladder_methods.SMALL} of them, "
        f"and the weights of the columns of `{SOLVED}` are fitted on the classes of all.",
        "",
    ]
    out += _table(
        ["first arm", "second arm", *(f"{name} ({len(names)})" for name, names in groups)],
        [[a, b, *(cell(names, a, b) for _, names in groups)] for a, b in ACROSS],
        left=2,
    )
    return out


def _table_sections(lines: list[dict[str, Any]], spec: Spec) -> list[str]:
    auc = stress_report.values(lines, "auc", spec.seeds)
    mcc = stress_report.values(lines, "mcc", spec.seeds)
    everything = list(spec.rows)
    between = [n for n in everything if n not in spec.heavy and n not in spec.enough]
    groups: list[tuple[str, Sequence[str]]] = [
        ("all", everything),
        ("interaction-heavy", spec.heavy),
        ("linear-enough", spec.enough),
    ]
    if between:
        groups.append(("between", between))
    stored = spec.all_stored
    sampled = [name for name in everything if name not in stored]
    if stored and sampled:
        groups.append(("all rows stored", stored))
    out = ["## Datasets", "", "### Predictions", ""]
    out += _predictions(table_predictions(auc, spec))
    out += [
        "### Mean over the datasets",
        "",
        "Area under the ROC curve on the held-out rows: the mean over the datasets of a group, "
        "then over the decision repetitions. The last column is the same for the MCC, on all "
        "the datasets. The MCC of a solved read is taken where its regression crosses 0, which "
        "under a steep profile answers the more frequent class everywhere: read its area.",
        "",
        f"A counted read stores at most {ladder_methods.MEMORY} training rows: a sample of them "
        f"on {len(sampled)} datasets"
        + (f" ({', '.join(sampled)})" if sampled else "")
        + f", and all of them on the {len(stored)} others, the group `all rows stored`. The "
        "arms named `_10k` are fitted on those rows only. A solved read, and the arms named "
        f"`_3k`, use at most the first {ladder_methods.SMALL}.",
        "",
    ]
    out += _table(
        ["arm", *(f"{name} ({len(names)})" for name, names in groups), "MCC, all"],
        [
            [
                arm,
                *(f"{np.mean(over(auc, names, arm)['decision']):.4f}" for _, names in groups),
                f"{np.mean(over(mcc, everything, arm)['decision']):.4f}",
            ]
            for arm in ladder_methods.TABLE_ARMS
        ],
    )
    out += [
        "### The ladder of the solved reads",
        "",
        "First arm minus second arm: mean over the datasets of the group and the decision "
        "repetitions, with its z from the noise repetitions. All these arms store the same "
        f"rows, at most {ladder_methods.SMALL}.",
        "",
    ]
    out += _differences(
        auc,
        groups,
        [
            ("t_kv2_ridge", "t_kv1_ridge"),
            ("t_kv3_ridge", "t_kv1_ridge"),
            ("t_kvA_ridge", "t_kv1_ridge"),
            ("t_kvA_ridge", "t_kv2_ridge"),
            ("s_kv2_ridge", "s_kv1_ridge"),
            ("s_kvA_ridge", "s_kv1_ridge"),
            ("tw_kvA_ridge", "tw_kv1_ridge"),
            ("gbt_tuned_3k", "gbt_add_3k"),
            ("gbt_tuned_3k", "gbt_3k"),
            ("t_kv1_ridge", "s_kv1_ridge"),
            ("t_kvA_ridge", "s_kvA_ridge"),
            ("tw_kvA_ridge", "t_kvA_ridge"),
            ("t_kv1_ridge", "lr_3k"),
            ("t_kv1_ridge", "gbt_add_3k"),
            ("s_kvA_ridge", "s_kvA_3k"),
            ("t_kvA_ridge", "t_kvA_3k"),
            ("tw_kvA_ridge", "tw_kvA_3k"),
            ("tw_kvA_ridge", "lr_3k"),
            ("tw_kvA_ridge", "gbt_3k"),
            ("tw_kvA_ridge", "gbt_tuned_3k"),
            ("gbt_add_3k", "lr_3k"),
        ],
    )
    out += ["### The counted reads", "", "Each profile minus `kv1` on the same cells.", ""]
    out += _differences(
        auc,
        groups,
        [
            (f"{family}_{profile}", f"{family}_kv1")
            for family in ladder_kernel.FAMILIES
            for profile in ("kv2", "kv3", "kvA", "knn")
        ],
    )
    out += ["### Against the bars", "", f"`{COUNTED}` minus each bar.", ""]
    out += _differences(
        auc,
        groups,
        [
            (COUNTED, bar)
            for bar in (
                "hcbr",
                "hcbr_cv",
                "nb",
                "lr",
                "lr_10k",
                "lr_raw",
                "tw_knn",
                "gbt_add",
                "gbt",
                "gbt_10k",
                "gbt_tuned",
                "cat",
            )
        ],
    )
    out += [
        "The trees themselves: what interactions add to them, and what tuning does.",
        "",
    ]
    out += _differences(
        auc, groups, [("gbt_tuned", "gbt_add"), ("gbt_tuned", "gbt"), ("cat", "gbt_tuned")]
    )
    out += [
        "### Dataset by dataset",
        "",
        "Area under the curve, mean over the decision repetitions. `group`: H interaction-heavy, "
        "L linear-enough. `stored`: whether a counted read stores every training row. The "
        f"last three columns: the median of the `rho` that `{COUNTED}` and `{SOLVED}` chose on "
        f"the folds, and of the penalty of `{SOLVED}`.",
        "",
    ]
    arms = (
        "hcbr",
        "lr",
        "t_kv1_ridge",
        "t_kv2_ridge",
        "t_kvA_ridge",
        SOLVED,
        "gbt_add_3k",
        "gbt_3k",
        "gbt_tuned_3k",
        "tw_kv1",
        COUNTED,
        "gbt_add",
        "gbt",
        "gbt_tuned",
        "cat",
    )
    out += _table(
        ["dataset", "group", "stored", *arms, "rho, counted", "rho, solved", "penalty"],
        [
            [
                name,
                "H" if name in spec.heavy else "L" if name in spec.enough else "",
                "all" if name in stored else "sample",
                *(f"{stress_report.mean(auc, (name, '', arm)):.4f}" for arm in arms),
                _choices(lines, name, COUNTED, "rho"),
                _choices(lines, name, SOLVED, "rho"),
                _choices(lines, name, SOLVED, "penalty"),
            ]
            for name in everything
        ],
        left=3,
    )
    out += _across_section(auc, spec)
    return out


def _synthetic_sections(lines: list[dict[str, Any]], spec: Spec) -> list[str]:
    auc = stress_report.values(lines, "auc", spec.synthetic_seeds)
    out = ["## Made-up problems", "", "### Predictions", ""]
    out += _predictions(synthetic_predictions(auc))
    out += [
        "### Every condition",
        "",
        "Area under the curve on the cases to answer, mean over the decision repetitions.",
        "",
    ]
    arms = (
        "hcbr",
        "hcbr_0",
        "lr",
        "s_kv1",
        "s_kv2",
        "s_kvA",
        "s_knn",
        "sw_kvA",
        "s_kv1_ridge",
        "s_kv2_ridge",
        "s_kv3_ridge",
        "s_kvA_ridge",
        "sw_kvA_ridge",
        "gbt",
    )
    found = sorted({(e["dataset"], e["condition"]) for e in lines})
    out += _table(
        ["family", "condition", *arms],
        [
            [family, condition, *(f"{_mean(auc, family, condition, arm):.4f}" for arm in arms)]
            for family, condition in found
        ],
        left=2,
    )
    return out


def report(results: Path, spec: Spec, stress_results: Path | None = STRESS_RESULTS) -> str:
    """Return the report of the results in ``results``.

    ``stress_results``: where the lines of the stress benchmark are, to check those of its
    arms against; None not to, as for a quick run, whose seeds it did not run.
    """
    table = stress_report.read(results / stress_run.FILES["tabarena"])
    made_up = stress_report.read(results / stress_run.FILES["synthetic"])
    check(table, spec, "tabarena")
    check(made_up, spec, "synthetic")
    described = json.loads((results / "run.json").read_text(encoding="utf-8"))
    check_run(described, spec)
    out = [
        "# Results: order ladder",
        "",
        "Written by `ladder_report.py` from the files of `results/`. PROTOCOL.md says what was "
        "run and what was predicted before the run.",
        "",
        f"- Run at commit `{described['commit']}`"
        + (", **with uncommitted changes**" if described["uncommitted_changes"] else "")
        + f", {described['seconds'] / 3600:.1f} hours on {described['jobs']} processes.",
        f"- {len(table)} lines on the datasets and {len(made_up)} on the made-up problems.",
    ]
    if stress_results is not None:
        for part, lines, bars in (
            ("tabarena", table, ladder_methods.TABLE_BARS),
            ("synthetic", made_up, ladder_methods.SET_BARS),
        ):
            theirs = stress_report.read(stress_results / stress_run.FILES[part])
            same = check_reproduced(lines, theirs, bars)
            out.append(
                f"- The {same} lines of the arms of the stress benchmark in the part `{part}` "
                "are the lines it wrote."
            )
    out += ["", *_table_sections(table, spec), *_synthetic_sections(made_up, spec)]
    return "\n".join(out).rstrip("\n") + "\n"


def main(arguments: list[str] | None = None) -> int:
    """Write the report of the results."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE / "RESULTS.md")
    parser.add_argument("--quick", action="store_true", help="the results of a --quick run")
    options = parser.parse_args(arguments)
    try:
        if options.quick:
            text = report(options.results, quick_spec(), None)
        else:
            text = report(options.results, full_spec())
    except ReportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    options.output.write_text(text, encoding="utf-8")
    print(f"report -> {options.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
