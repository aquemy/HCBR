"""Turn the lines of ``ladder_run.py`` into the report of PROTOCOL.md.

    python experiments/order_ladder/ladder_report.py

Reads ``results/``, checks that the lines are the run the protocol describes, and writes
``RESULTS.md``: every number of the report comes from here, none is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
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
#: The vote the predictions are about, and the same cells read at one order.
PRIMARY = "tw_kvA"
FIRST_ORDER = "tw_kv1"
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
#: The arms of the tables of the report, in their order.
SHOWN = (
    "hcbr",
    "hcbr_cv",
    "nb",
    "lr",
    "lr_raw",
    *ladder_methods.TABLE_VOTES,
    "gbt",
    "gbt_tuned",
    "cat",
)
Seeds = Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class Spec:
    """What a run must contain: its scale, the rows of each dataset, and its seeds."""

    scale: str
    rows: Mapping[str, int]
    seeds: Seeds
    synthetic_seeds: Seeds
    sizes: stress_synthetic.Sizes
    heavy: tuple[str, ...]
    enough: tuple[str, ...]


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
    )


def solved(spec: Spec) -> tuple[str, ...]:
    """Return the datasets small enough for the solved strengths: every fold of them is."""
    largest_fold = {name: rows - rows // stress_run.N_SPLITS for name, rows in spec.rows.items()}
    return tuple(n for n, rows in largest_fold.items() if rows <= ladder_methods.RIDGE_ROWS)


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
    names = list(spec.rows) if table else list(ladder_run.FAMILIES)
    expected: Counter[tuple[str, str, int]] = Counter()
    for (name, _, set_name, seed, fold), group in groups.items():
        if name not in names or seed not in seeds.get(set_name, ()):
            raise ReportError(f"a line of {name!r}, set {set_name!r}, seed {seed}")
        arms = list(ladder_methods.TABLE_ARMS if table else ladder_methods.SET_ARMS)
        if table and name not in solved(spec):
            arms.remove(ladder_methods.RIDGE)
        stress_report._same_cases(group, arms, f"{name} seed {seed} fold {fold}")
        expected[name, set_name, seed] += 1
    for name in names:
        for set_name, set_seeds in seeds.items():
            for seed in set_seeds:
                found = expected[name, set_name, seed]
                if (table and found != stress_run.N_SPLITS) or found == 0:
                    raise ReportError(f"{name}, seed {seed}: {found} groups of lines")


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


def _at_least(d: Difference, least: float, resolved: bool) -> bool:
    return d.mean >= least and (not resolved or d.z >= stress_report.Z_RESOLVED)


def table_predictions(scores: Values, spec: Spec) -> list[Prediction]:
    """Return the predictions of the protocol on the datasets, each with what was found."""
    everything = list(spec.rows)
    small = solved(spec)
    ladder = gap(scores, spec.heavy, PRIMARY, FIRST_ORDER)
    above_lr = over(scores, spec.heavy, PRIMARY)
    lr, trees = over(scores, spec.heavy, "lr"), over(scores, spec.heavy, "gbt_tuned")
    closed = stress_report.difference(
        *((above_lr[s] - lr[s]) - 0.5 * (trees[s] - lr[s]) for s in ("noise", "decision"))
    )
    to_close = float(np.mean(trees["decision"] - lr["decision"]))
    share = float(np.mean(above_lr["decision"] - lr["decision"])) / to_close if to_close else 0.0
    enough = gap(scores, spec.enough, PRIMARY, "lr")
    neighbours = gap(scores, everything, PRIMARY, "tw_knn")
    hcbr = gap(scores, everything, PRIMARY, "hcbr")
    default_trees = gap(scores, everything, PRIMARY, "gbt")
    thermometer = gap(scores, everything, "t_kvA", "s_kvA")
    weighted = gap(scores, everything, PRIMARY, "t_kvA")
    found = [
        Prediction(
            "T1",
            f"interaction-heavy datasets: {PRIMARY} is at least 0.02 above {FIRST_ORDER}, resolved",
            _at_least(ladder, 0.02, True),
            _shown(ladder),
        ),
        Prediction(
            "T2",
            f"interaction-heavy datasets: {PRIMARY} closes at least half of the gap from lr to "
            "gbt_tuned",
            closed.mean >= 0,
            f"{share:.0%} of a gap of {to_close:+.4f}; margin {_shown(closed)}",
        ),
        Prediction(
            "T3",
            f"linear-enough datasets: {PRIMARY} is at most 0.005 below lr",
            enough.mean >= -0.005,
            _shown(enough),
        ),
        Prediction(
            "T4",
            f"all datasets: {PRIMARY} is at least 0.01 above tw_knn, resolved",
            _at_least(neighbours, 0.01, True),
            _shown(neighbours),
        ),
        Prediction(
            "T5",
            f"all datasets: {PRIMARY} is at least 0.02 above hcbr, resolved",
            _at_least(hcbr, 0.02, True),
            _shown(hcbr),
        ),
        Prediction(
            "T6",
            f"all datasets: {PRIMARY} is at most 0.01 below gbt",
            default_trees.mean >= -0.01,
            _shown(default_trees),
        ),
        Prediction(
            "T8",
            "all datasets: t_kvA is at least 0.005 above s_kvA",
            thermometer.mean >= 0.005,
            _shown(thermometer),
        ),
        Prediction(
            "T9",
            f"all datasets: {PRIMARY} is not below t_kvA",
            weighted.mean >= 0,
            _shown(weighted),
        ),
    ]
    if small:
        ridge = gap(scores, small, ladder_methods.RIDGE, PRIMARY)
        found.insert(
            6,
            Prediction(
                "T7",
                f"datasets of at most {ladder_methods.RIDGE_ROWS} training rows: "
                f"{ladder_methods.RIDGE} is at least 0.005 above {PRIMARY}, resolved",
                _at_least(ridge, 0.005, True),
                _shown(ridge),
            ),
        )
    return found


def _mean(scores: Values, family: str, condition: str, arm: str) -> float:
    return stress_report.mean(scores, (family, condition, arm))


def synthetic_predictions(scores: Values) -> list[Prediction]:
    """Return the predictions of the protocol on the made-up problems."""
    table, sets = "encoding=table", "encoding=set"
    first, low = (
        _mean(scores, "xor", table, "s_kv1"),
        [_mean(scores, "xor", table, arm) for arm in ("s_kv2", "s_kv3")],
    )
    every = _mean(scores, "xor", table, "s_kvA")
    trees = _mean(scores, "xor", table, "gbt")
    on_sets = _mean(scores, "xor", sets, "s_kvA")
    noisy = "flipped=0.3"
    order = stress_report.compare(
        scores, ("label_noise", noisy, "s_kvA"), ("label_noise", noisy, "s_kv1")
    )
    trained = stress_report.compare(
        scores, ("label_noise", noisy, "s_kvA"), ("label_noise", noisy, "hcbr")
    )
    return [
        Prediction(
            "M1",
            "exclusive or, table encoding: s_kv1 is between 0.45 and 0.55, s_kvA at least 0.70",
            0.45 <= first <= 0.55 and every >= 0.70,
            f"s_kv1 {first:.4f}, s_kvA {every:.4f}",
        ),
        Prediction(
            "M2",
            "exclusive or, table encoding: s_kv2 and s_kv3 are below 0.60",
            max(low) < 0.60,
            f"s_kv2 {low[0]:.4f}, s_kv3 {low[1]:.4f}",
        ),
        Prediction(
            "M3",
            "exclusive or, set encoding: s_kvA is at least 0.60",
            on_sets >= 0.60,
            f"{on_sets:.4f}",
        ),
        Prediction(
            "M4",
            "exclusive or, table encoding: s_kvA is at least 0.05 below gbt",
            every <= trees - 0.05,
            f"s_kvA {every:.4f}, gbt {trees:.4f}",
        ),
        Prediction(
            "M5",
            "30 % of the labels flipped: s_kvA is at most 0.01 below s_kv1",
            order.mean >= -0.01,
            _shown(order),
        ),
        Prediction(
            "M6",
            "30 % of the labels flipped: s_kvA is at least 0.05 above hcbr",
            trained.mean >= 0.05,
            _shown(trained),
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


def _choices(lines: list[dict[str, Any]], names: Sequence[str], arm: str) -> str:
    """Return the median of the ``rho`` an arm chose on the folds of the decision repetitions."""
    chosen = [
        float(entry["choice"].split("rho=")[1].split(",")[0])
        for entry in lines
        if entry["arm"] == arm and entry["dataset"] in names and entry["set"] == "decision"
    ]
    return f"{statistics.median(chosen):g}" if chosen else ""


def _table_sections(lines: list[dict[str, Any]], spec: Spec) -> list[str]:
    auc = stress_report.values(lines, "auc", spec.seeds)
    mcc = stress_report.values(lines, "mcc", spec.seeds)
    everything = list(spec.rows)
    between = [n for n in everything if n not in spec.heavy and n not in spec.enough]
    groups = [
        ("all", everything),
        ("interaction-heavy", spec.heavy),
        ("linear-enough", spec.enough),
    ]
    if between:
        groups.append(("between", between))
    out = ["## Datasets", "", "### Predictions", ""]
    out += _predictions(table_predictions(auc, spec))
    out += [
        "### Mean over the datasets",
        "",
        "Area under the ROC curve on the held-out rows: the mean over the datasets of a group, "
        "then over the decision repetitions. The last column is the same for the MCC, on all "
        "the datasets.",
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
            for arm in SHOWN
        ],
    )
    out += [
        "### The ladder",
        "",
        "Each profile minus the profile of one order on the same cells: mean over the datasets "
        "of the group and the decision repetitions, with its z from the noise repetitions.",
        "",
    ]
    rows = [
        [
            f"{family}_{profile}",
            *(
                _shown(gap(auc, names, f"{family}_{profile}", f"{family}_kv1"))
                for _, names in groups
            ),
        ]
        for family in ladder_kernel.FAMILIES
        for profile in ("kv2", "kv3", "kvA", "knn")
    ]
    out += _table(["arm", *(name for name, _ in groups)], rows)
    out += [
        "### Against the bars",
        "",
        f"`{PRIMARY}` minus each bar, the same way.",
        "",
    ]
    out += _table(
        ["bar", *(name for name, _ in groups)],
        [
            [bar, *(_shown(gap(auc, names, PRIMARY, bar)) for _, names in groups)]
            for bar in (
                "hcbr",
                "hcbr_cv",
                "nb",
                "lr",
                "lr_raw",
                "tw_knn",
                "gbt",
                "gbt_tuned",
                "cat",
            )
        ],
    )
    small = solved(spec)
    if small:
        out += [
            "### Solved strengths",
            "",
            f"On the {len(small)} datasets of at most {ladder_methods.RIDGE_ROWS} training rows.",
            "",
        ]
        out += _table(
            ["dataset", PRIMARY, ladder_methods.RIDGE, "difference"],
            [
                [
                    name,
                    f"{stress_report.mean(auc, (name, '', PRIMARY)):.4f}",
                    f"{stress_report.mean(auc, (name, '', ladder_methods.RIDGE)):.4f}",
                    _shown(gap(auc, [name], ladder_methods.RIDGE, PRIMARY)),
                ]
                for name in small
            ],
        )
    out += [
        "### Dataset by dataset",
        "",
        "Area under the curve, mean over the decision repetitions. `rho`: the median of what "
        f"`{PRIMARY}` chose on their folds. `group`: H interaction-heavy, L linear-enough.",
        "",
    ]
    arms = ("hcbr", "lr", "lr_raw", FIRST_ORDER, PRIMARY, "tw_knn", "gbt", "gbt_tuned", "cat")
    out += _table(
        ["dataset", "group", *arms, "rho"],
        [
            [
                name,
                "H" if name in spec.heavy else "L" if name in spec.enough else "",
                *(f"{stress_report.mean(auc, (name, '', arm)):.4f}" for arm in arms),
                _choices(lines, [name], PRIMARY),
            ]
            for name in everything
        ],
        left=2,
    )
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
        "nb",
        "lr",
        "s_kv1",
        "s_kv2",
        "s_kv3",
        "s_kvA",
        "s_knn",
        "sw_kvA",
        "gbt",
    )
    conditions = sorted({(e["dataset"], e["condition"]) for e in lines})
    out += _table(
        ["family", "condition", *arms],
        [
            [family, condition, *(f"{_mean(auc, family, condition, arm):.4f}" for arm in arms)]
            for family, condition in conditions
        ],
        left=2,
    )
    return out


def report(results: Path, spec: Spec, stress_results: Path | None = STRESS_RESULTS) -> str:
    """Return the report of the results in ``results``."""
    table = stress_report.read(results / stress_run.FILES["tabarena"])
    made_up = stress_report.read(results / stress_run.FILES["synthetic"])
    check(table, spec, "tabarena")
    check(made_up, spec, "synthetic")
    described = json.loads((results / "run.json").read_text(encoding="utf-8"))
    if described["scale"] != spec.scale:
        raise ReportError(f"the run is of scale {described['scale']!r}")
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
    if stress_results is not None and spec.scale == "full":
        for part, lines in (("tabarena", table), ("synthetic", made_up)):
            theirs = stress_report.read(stress_results / stress_run.FILES[part])
            shared, same = reproduced(lines, theirs)
            out.append(
                f"- Of the lines of the part `{part}`, {shared} are of an arm, a seed and a fold "
                f"that the stress benchmark also ran: {same} are the same there."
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
        text = report(options.results, quick_spec() if options.quick else full_spec())
    except ReportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    options.output.write_text(text, encoding="utf-8")
    print(f"report -> {options.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
