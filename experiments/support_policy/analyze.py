"""Turn the lines of ``run.py`` into the verdict of PROTOCOL.md.

    python experiments/support_policy/analyze.py          # results/folds.csv.xz -> RESULTS.md

Every number of the report and the decision are computed here from the rule of the protocol;
nothing in the report is written by hand. A run that is not the complete run of the protocol is
refused, unless ``--allow-incomplete``, which marks the report as not being a result and puts it
next to the lines it was made from.
"""

from __future__ import annotations

import argparse
import csv
import json
import lzma
import math
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
DATASETS = ("adult", "breast", "heart", "mushrooms", "phishing", "skin", "splice")
POLICIES = ("all_cases", "same_class")
EPOCHS = (0, 1, 5, 20)
ORDERS = ("random", "file")
N_SPLITS = 10
SEEDS = {"noise": tuple(range(1000, 1020)), "decision": tuple(range(20))}
#: A difference counts on a dataset when it is at least this many standard errors from zero...
Z_RESOLVED = 3.0
#: ...and at least this large in MCC.
SMALLEST_USEFUL = 0.01
#: One arm is preferred when it wins on at least this many more datasets than the other.
WINS_MARGIN = 3
#: What the run or this analysis did otherwise than the protocol says, each with its reason.
DEVIATIONS: tuple[str, ...] = ()

Arm = tuple[str, int]
#: The arms, in the order that says which is chosen at equal merit.
ARMS: tuple[Arm, ...] = tuple((policy, epochs) for policy in POLICIES for epochs in EPOCHS)
#: ``values[set][dataset][arm]`` is the value of each repetition, in the order of the seeds.
Values = dict[str, dict[str, dict[Arm, npt.NDArray[np.float64]]]]


class StudyError(Exception):
    """The lines are not those of a complete run of the protocol."""


def mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    """Matthews correlation coefficient, 0 where it is undefined."""
    product = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    if product == 0.0:
        return 0.0
    return (float(tp) * float(tn) - float(fp) * float(fn)) / math.sqrt(product)


def accuracy(tp: int, fp: int, fn: int, tn: int) -> float:
    """Share of the cases answered correctly."""
    return (tp + tn) / (tp + fp + fn + tn)


def manifest_cases() -> dict[str, int]:
    """Return the number of cases the manifest gives for each dataset."""
    with (HERE.parents[1] / "data" / "manifest.toml").open("rb") as stream:
        datasets = tomllib.load(stream)["datasets"]
    return {name: int(datasets[name]["cases"]) for name in DATASETS}


def folds_file(results: Path) -> Path:
    """Return the file of lines in a directory of results: as ``run.py`` wrote it, or compressed."""
    plain = results / "folds.csv"
    return plain if plain.exists() else results / "folds.csv.xz"


def read_folds(path: Path) -> list[dict[str, Any]]:
    """Read the lines ``run.py`` wrote, with numbers as numbers; ``.xz`` files are decompressed."""
    opener: Any = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        lines: list[dict[str, Any]] = list(csv.DictReader(stream))
    for line in lines:
        for key in ("seed", "fold", "epochs", "n_train", "n_test", "tp", "fp", "fn", "tn"):
            line[key] = int(line[key])
    return lines


def repetitions(
    lines: list[dict[str, Any]],
    order: str,
    seeds: dict[str, tuple[int, ...]] | None = SEEDS,
    cases: dict[str, int] | None = None,
) -> tuple[Values, Values]:
    """Return the MCC and the accuracy of each repetition of one order: the mean over its folds.

    With ``seeds``, raise :class:`StudyError` unless the lines of that order are exactly one
    line per dataset, seed of each set, fold and arm of the protocol. With None, take the seeds
    that are there, which must be two per set at least. With ``cases``, also raise unless
    every repetition holds out that many cases of its dataset, each fold training on the rest.
    """
    if {line["order"] for line in lines} - set(ORDERS):
        raise StudyError("a line has an order that is not one of the protocol")
    folds: dict[tuple[str, str, int, str, int], dict[int, tuple[float, float]]] = defaultdict(dict)
    held_out: dict[tuple[str, str, int, str, int], int] = defaultdict(int)
    for line in lines:
        if line["order"] != order:
            continue
        key = (line["set"], line["dataset"], line["seed"], line["policy"], line["epochs"])
        if line["fold"] in folds[key]:
            raise StudyError(f"fold {line['fold']} appears twice for {key}")
        counts = (line["tp"], line["fp"], line["fn"], line["tn"])
        if sum(counts) != line["n_test"]:
            raise StudyError(f"the counts of {key} fold {line['fold']} do not add up")
        if cases is not None and line["n_train"] + line["n_test"] != cases[line["dataset"]]:
            raise StudyError(f"{key} fold {line['fold']} is not a fold of {line['dataset']}")
        held_out[key] += line["n_test"]
        folds[key][line["fold"]] = (mcc(*counts), accuracy(*counts))

    if seeds is None:
        seeds = {
            set_name: tuple(sorted({key[2] for key in folds if key[0] == set_name}))
            for set_name in SEEDS
        }
        if min(len(set_seeds) for set_seeds in seeds.values()) < 2:
            raise StudyError("fewer than two repetitions in a set")
    expected = {
        (set_name, name, seed, policy, epochs)
        for set_name, set_seeds in seeds.items()
        for name in DATASETS
        for seed in set_seeds
        for policy in POLICIES
        for epochs in EPOCHS
    }
    if set(folds) != expected:
        missing, extra = len(expected - set(folds)), len(set(folds) - expected)
        raise StudyError(
            f"not the run of the protocol ({order} order): {missing} repetitions missing, "
            f"{extra} unexpected"
        )
    for key, by_fold in folds.items():
        if sorted(by_fold) != list(range(N_SPLITS)):
            raise StudyError(f"{key} has folds {sorted(by_fold)}")
        if cases is not None and held_out[key] != cases[key[1]]:
            raise StudyError(f"{key} holds out {held_out[key]} cases, not {cases[key[1]]}")

    scores: Values = {}
    accuracies: Values = {}
    for set_name, set_seeds in seeds.items():
        scores[set_name] = {name: {} for name in DATASETS}
        accuracies[set_name] = {name: {} for name in DATASETS}
        for name in DATASETS:
            for policy in POLICIES:
                for epochs in EPOCHS:
                    per_seed = [
                        np.mean(
                            [
                                folds[set_name, name, seed, policy, epochs][fold]
                                for fold in range(N_SPLITS)
                            ],
                            axis=0,
                        )
                        for seed in set_seeds
                    ]
                    scores[set_name][name][policy, epochs] = np.array([m for m, _ in per_seed])
                    accuracies[set_name][name][policy, epochs] = np.array([a for _, a in per_seed])
    return scores, accuracies


@dataclass(frozen=True)
class Difference:
    """A minus B on one dataset."""

    mean: float  #: over the repetitions of the decision set
    sigma: float  #: standard deviation over the repetitions of the noise set
    z: float  #: mean divided by its standard error; infinite when sigma is 0 and mean is not
    resolved: bool


@dataclass(frozen=True)
class Comparison:
    """A against B over the datasets."""

    a: str
    b: str
    datasets: dict[str, Difference]
    wins_a: int
    wins_b: int
    macro: float  #: mean over the datasets of the mean difference
    preferred: str | None  #: ``a``, ``b`` or None


def difference(noise: npt.NDArray[np.float64], decision: npt.NDArray[np.float64]) -> Difference:
    """Apply the rule of the protocol to the paired differences of one dataset."""
    mean = float(np.mean(decision))
    sigma = float(np.std(noise, ddof=1))
    if sigma == 0.0:
        z = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    else:
        z = mean / (sigma / math.sqrt(len(decision)))
    resolved = abs(mean) >= SMALLEST_USEFUL and abs(z) >= Z_RESOLVED
    return Difference(mean=mean, sigma=sigma, z=z, resolved=resolved)


def compare(
    a: str,
    b: str,
    noise: dict[str, npt.NDArray[np.float64]],
    decision: dict[str, npt.NDArray[np.float64]],
) -> Comparison:
    """Compare A with B from their paired differences (A minus B) on each dataset."""
    datasets = {name: difference(noise[name], decision[name]) for name in noise}
    wins_a = sum(d.resolved and d.mean > 0 for d in datasets.values())
    wins_b = sum(d.resolved and d.mean < 0 for d in datasets.values())
    macro = float(np.mean([d.mean for d in datasets.values()]))
    preferred = None
    if wins_a - wins_b >= WINS_MARGIN and macro >= SMALLEST_USEFUL:
        preferred = a
    elif wins_b - wins_a >= WINS_MARGIN and macro <= -SMALLEST_USEFUL:
        preferred = b
    return Comparison(a, b, datasets, wins_a, wins_b, macro, preferred)


def _paired(scores: Values, set_name: str, a: list[Arm], b: list[Arm]) -> dict[str, Any]:
    """Per dataset and repetition: the mean of arms ``a`` minus the mean of arms ``b``."""
    return {
        name: np.mean([arms[arm] for arm in a], axis=0) - np.mean([arms[arm] for arm in b], axis=0)
        for name, arms in scores[set_name].items()
    }


def compare_arms(
    scores: Values, a: list[Arm], b: list[Arm], label_a: str, label_b: str
) -> Comparison:
    """Compare the mean of arms ``a`` with the mean of arms ``b``."""
    return compare(
        label_a, label_b, _paired(scores, "noise", a, b), _paired(scores, "decision", a, b)
    )


def epochs_label(epochs: int) -> str:
    """Name a level: ``1 epoch``, ``5 epochs``."""
    return f"{epochs} epoch" if epochs == 1 else f"{epochs} epochs"


def arm_label(arm: Arm) -> str:
    """Name an arm: ``all_cases, 1 epoch``."""
    return f"{arm[0]}, {epochs_label(arm[1])}"


@dataclass(frozen=True)
class Decision:
    """The defaults and what they were decided on."""

    policy: str
    epochs: int
    #: Every pair of arms (first, second), the first before the second in :data:`ARMS`.
    comparisons: dict[tuple[Arm, Arm], Comparison]
    #: For each arm, the arms that are preferred to it.
    dominated_by: dict[Arm, list[Arm]]

    @property
    def arm(self) -> Arm:
        """The arm of the defaults."""
        return (self.policy, self.epochs)


def decide(scores: Values) -> Decision:
    """Apply the decision of the protocol: the first arm that no other arm is preferred to."""
    comparisons = {
        (a, b): compare_arms(scores, [a], [b], arm_label(a), arm_label(b))
        for i, a in enumerate(ARMS)
        for b in ARMS[i + 1 :]
    }
    dominated_by: dict[Arm, list[Arm]] = {arm: [] for arm in ARMS}
    for (a, b), comparison in comparisons.items():
        if comparison.preferred == arm_label(a):
            dominated_by[b].append(a)
        elif comparison.preferred == arm_label(b):
            dominated_by[a].append(b)
    for arm in ARMS:
        if not dominated_by[arm]:
            return Decision(arm[0], arm[1], comparisons, dominated_by)
    raise AssertionError("unreachable: the arm with the highest mean is never dominated")


def _number(value: float) -> str:
    return f"{value:+.4f}"


def _comparison_table(comparison: Comparison) -> list[str]:
    out = [
        f"| dataset | {comparison.a} minus {comparison.b} | sigma | z | resolved |",
        "|---|---:|---:|---:|---|",
    ]
    for name, d in comparison.datasets.items():
        z = f"{d.z:+.1f}" if math.isfinite(d.z) else ("+inf" if d.z > 0 else "-inf")
        verdict = "no"
        if d.resolved:
            verdict = f"yes, {comparison.a if d.mean > 0 else comparison.b}"
        out.append(f"| {name} | {_number(d.mean)} | {d.sigma:.4f} | {z} | {verdict} |")
    preferred = comparison.preferred or "neither"
    out += [
        "",
        f"Resolved for {comparison.a}: {comparison.wins_a}. Resolved for {comparison.b}: "
        f"{comparison.wins_b}. Mean difference over the datasets: {_number(comparison.macro)}. "
        f"Preferred: **{preferred}**.",
        "",
    ]
    return out


def _arm_table(values: Values) -> list[str]:
    out = [
        "| dataset | " + " | ".join(f"{p}, {e}" for p in POLICIES for e in EPOCHS) + " |",
        "|---|" + "---:|" * (len(POLICIES) * len(EPOCHS)),
    ]
    for name in DATASETS:
        cells = [
            f"{np.mean(values['decision'][name][p, e]):.4f} "
            f"({np.std(values['decision'][name][p, e], ddof=1):.4f})"
            for p in POLICIES
            for e in EPOCHS
        ]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    means = [
        f"{np.mean([np.mean(values['decision'][name][p, e]) for name in DATASETS]):.4f}"
        for p in POLICIES
        for e in EPOCHS
    ]
    return [*out, "| **mean** | " + " | ".join(means) + " |", ""]


def report(
    by_order: dict[str, tuple[Values, Values]],
    run: dict[str, Any],
    *,
    complete: bool,
    source: str = "results/folds.csv",
) -> str:
    """Write the report: the defaults, the comparisons behind them and the tables."""
    scores, accuracies = by_order["random"]
    decision = decide(scores)
    free = [arm for arm in ARMS if not decision.dominated_by[arm]]
    repetitions_per_set = len(next(iter(scores["decision"][DATASETS[0]].values())))
    out = ["# Results: support policy and number of epochs", ""]
    if not complete:
        out += [
            "> **This is not a result.** It comes from a run that is not the run of the protocol",
            "> and only shows that the code works. Nothing below may be quoted.",
            "",
        ]
    out += [
        f"Written by `analyze.py` from `{source}`; nothing here is edited by hand. The question,",
        "the procedure and the rule applied below are in [PROTOCOL.md](PROTOCOL.md), which was",
        "committed before the run.",
        "",
        f"Run: commit `{run.get('commit', 'unknown')}`"
        f"{' with uncommitted changes' if run.get('uncommitted_changes') else ''}, hcbr "
        f"{run.get('hcbr')} (extension SHA-256 `{run.get('extension_sha256')}`), "
        f"Python {run.get('python')}, NumPy {run.get('numpy')}, SciPy {run.get('scipy')}, "
        f"scikit-learn {run.get('scikit_learn')}, {run.get('machine')}; {run.get('seconds')} s. "
        f"{repetitions_per_set} repetitions per set.",
        "",
        "Unless a heading says otherwise, the training cases of a fold are in a random order,",
        "drawn anew for each fold of each repetition.",
        "",
        "## Decision",
        "",
        f'**Defaults: `support_policy="{decision.policy}"`, `epochs={decision.epochs}`.**',
        "",
        "Arms that no other arm is preferred to, in the order of the protocol; the defaults are",
        "the first: " + "; ".join(f"`{arm_label(arm)}`" for arm in free) + ".",
        "",
        "The MCC of these defaults is not an estimate of performance on new data: the defaults",
        "were chosen on these folds.",
        "",
        "Deviations from the protocol: " + ("; ".join(DEVIATIONS) if DEVIATIONS else "none") + ".",
        "",
        "## Every pair of arms",
        "",
        "Differences are A minus B in MCC. `resolved` counts the datasets on which the",
        "difference is resolved in favour of each arm.",
        "",
        "| A | B | resolved for A | resolved for B | mean difference | preferred |",
        "|---|---|---:|---:|---:|---|",
    ]
    out += [
        f"| {c.a} | {c.b} | {c.wins_a} | {c.wins_b} | {_number(c.macro)} | "
        f"{c.preferred or 'neither'} |"
        for c in decision.comparisons.values()
    ]
    out += ["", "## The defaults against each other arm", ""]
    for pair, comparison in decision.comparisons.items():
        if decision.arm in pair:
            out += [
                f"### {comparison.a} against {comparison.b}",
                "",
                *_comparison_table(comparison),
            ]
    out += ["## The two policies at the same level", ""]
    for level in EPOCHS:
        comparison = decision.comparisons[("all_cases", level), ("same_class", level)]
        out += [f"### {epochs_label(level)}", "", *_comparison_table(comparison)]
    for title, values in (("MCC", scores), ("Accuracy", accuracies)):
        out += [
            f"## {title} of each arm",
            "",
            "Mean over the repetitions of the decision set, with the standard deviation over",
            "those repetitions in brackets. Columns: policy, epochs.",
            "",
            *_arm_table(values),
        ]
    file_scores, file_accuracies = by_order["file"]
    out += [
        "## Training cases in the order of the file, for the record",
        "",
        "The same folds, with the training cases of each fold in the order of the dataset file.",
        "These numbers decide nothing: an order that is the same in every repetition is not",
        "sampled, so its effect cannot be told from that of the arms.",
        "",
        "### MCC of each arm, order of the file",
        "",
        *_arm_table(file_scores),
        "### Accuracy of each arm, order of the file",
        "",
        *_arm_table(file_accuracies),
        "### MCC in the order of the file minus MCC in random orders",
        "",
        "Mean over the repetitions of the decision set.",
        "",
        "| dataset | " + " | ".join(f"{p}, {e}" for p in POLICIES for e in EPOCHS) + " |",
        "|---|" + "---:|" * (len(POLICIES) * len(EPOCHS)),
    ]
    for name in DATASETS:
        cells = [
            _number(
                float(
                    np.mean(file_scores["decision"][name][p, e])
                    - np.mean(scores["decision"][name][p, e])
                )
            )
            for p in POLICIES
            for e in EPOCHS
        ]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def main(arguments: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=None, help="where the report goes")
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="report a run that is not the protocol's"
    )
    options = parser.parse_args(arguments)
    try:
        source = folds_file(options.results)
        lines = read_folds(source)
        run = json.loads((options.results / "run.json").read_text(encoding="utf-8"))
        complete = run.get("scale") == "full" and all(line["scale"] == "full" for line in lines)
        if not complete and not options.allow_incomplete:
            raise StudyError("these lines are not marked as the full run of the protocol")
        if complete and run.get("uncommitted_changes") is not False:
            raise StudyError("the run was not made from a tree without uncommitted changes")
        seeds = SEEDS if complete else None
        cases = manifest_cases() if complete else None
        by_order = {order: repetitions(lines, order, seeds, cases) for order in ORDERS}
    except (StudyError, OSError) as error:
        print(f"analyze: {error}", file=sys.stderr)
        return 1
    output = options.output or (HERE / "RESULTS.md" if complete else options.results / "RESULTS.md")
    text = report(by_order, run, complete=complete, source=f"{options.results.name}/{source.name}")
    output.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    print(f"report -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
