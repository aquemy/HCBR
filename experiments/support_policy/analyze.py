"""Turn the lines of ``run.py`` into the verdict of PROTOCOL.md.

    python experiments/support_policy/analyze.py          # results/folds.csv -> RESULTS.md

Every number of the report and both decisions are computed here from the rule of the protocol;
nothing in the report is written by hand. A run that is not the complete run of the protocol is
refused, unless ``--allow-incomplete``, which marks the report as not being a result.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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
N_SPLITS = 10
SEEDS = {"noise": tuple(range(1000, 1020)), "decision": tuple(range(20))}
#: A difference counts on a dataset when it is at least this many standard errors from zero...
Z_RESOLVED = 3.0
#: ...and at least this large in MCC.
SMALLEST_USEFUL = 0.01
#: One arm is preferred when it wins on at least this many more datasets than the other.
WINS_MARGIN = 3

Arm = tuple[str, int]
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


def read_folds(path: Path) -> list[dict[str, Any]]:
    """Read the lines ``run.py`` wrote, with numbers as numbers."""
    with path.open(newline="", encoding="utf-8") as stream:
        lines: list[dict[str, Any]] = list(csv.DictReader(stream))
    for line in lines:
        for key in ("seed", "fold", "epochs", "n_train", "n_test", "tp", "fp", "fn", "tn"):
            line[key] = int(line[key])
    return lines


def repetitions(
    lines: list[dict[str, Any]], seeds: dict[str, tuple[int, ...]] | None = SEEDS
) -> tuple[Values, Values]:
    """Return the MCC and the accuracy of each repetition: the mean over its ten folds.

    With ``seeds``, raise :class:`StudyError` unless the lines are exactly one line per dataset,
    seed of each set, fold and arm of the protocol. With None, take the seeds that are there.
    """
    folds: dict[tuple[str, str, int, str, int], dict[int, tuple[float, float]]] = defaultdict(dict)
    for line in lines:
        key = (line["set"], line["dataset"], line["seed"], line["policy"], line["epochs"])
        if line["fold"] in folds[key]:
            raise StudyError(f"fold {line['fold']} appears twice for {key}")
        counts = (line["tp"], line["fp"], line["fn"], line["tn"])
        if sum(counts) != line["n_test"]:
            raise StudyError(f"the counts of {key} fold {line['fold']} do not add up")
        folds[key][line["fold"]] = (mcc(*counts), accuracy(*counts))

    if seeds is None:
        seeds = {
            set_name: tuple(sorted({key[2] for key in folds if key[0] == set_name}))
            for set_name in SEEDS
        }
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
            f"not the run of the protocol: {missing} repetitions missing, {extra} unexpected"
        )
    for key, by_fold in folds.items():
        if sorted(by_fold) != list(range(N_SPLITS)):
            raise StudyError(f"{key} has folds {sorted(by_fold)}")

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


def decide_policy(scores: Values) -> tuple[str, Comparison]:
    """Step 1 of the protocol: ``same_class`` only if it is preferred, else ``all_cases``."""
    comparison = compare_arms(
        scores,
        [("same_class", epochs) for epochs in EPOCHS],
        [("all_cases", epochs) for epochs in EPOCHS],
        "same_class",
        "all_cases",
    )
    return ("same_class" if comparison.preferred == "same_class" else "all_cases"), comparison


def best_epochs(scores: Values, policy: str) -> int:
    """Return the level with the highest mean MCC over the datasets (the smaller if equal)."""
    means = {
        epochs: float(
            np.mean([np.mean(arms[policy, epochs]) for arms in scores["decision"].values()])
        )
        for epochs in EPOCHS
    }
    return max(EPOCHS, key=lambda epochs: (means[epochs], -epochs))


def decide_epochs(scores: Values, policy: str) -> tuple[int, int, dict[int, Comparison]]:
    """Step 2 of the protocol: the smallest level that the best level is not preferred to.

    Returns the default, the best level, and the comparison of the best level with each other.
    """
    best = best_epochs(scores, policy)
    comparisons = {
        epochs: compare_arms(
            scores, [(policy, best)], [(policy, epochs)], f"{best} epochs", f"{epochs} epochs"
        )
        for epochs in EPOCHS
        if epochs != best
    }
    for epochs in EPOCHS:
        if epochs == best or comparisons[epochs].preferred != f"{best} epochs":
            return epochs, best, comparisons
    raise AssertionError("unreachable: the best level is not preferred to itself")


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


def report(scores: Values, accuracies: Values, run: dict[str, Any], *, complete: bool) -> str:
    """Write the report: the tables, the comparisons and the two decisions."""
    policy, policy_comparison = decide_policy(scores)
    epochs, best, epoch_comparisons = decide_epochs(scores, policy)
    repetitions_per_set = len(next(iter(scores["decision"]["adult"].values())))
    out = ["# Results: support policy and number of epochs", ""]
    if not complete:
        out += [
            "> **This is not a result.** It comes from a run that is not the run of the protocol",
            "> and only shows that the code works. Nothing below may be quoted.",
            "",
        ]
    out += [
        "Written by `analyze.py` from `results/folds.csv`; nothing here is edited by hand. The",
        "question, the procedure and the rule applied below are in [PROTOCOL.md](PROTOCOL.md),",
        "which was committed before the run.",
        "",
        f"Run: commit `{run.get('commit', 'unknown')}`"
        f"{' with uncommitted changes' if run.get('uncommitted_changes') else ''}, hcbr "
        f"{run.get('hcbr')}, Python {run.get('python')}, NumPy {run.get('numpy')}, scikit-learn "
        f"{run.get('scikit_learn')}, {run.get('machine')}; {run.get('seconds')} s. "
        f"{repetitions_per_set} repetitions per set.",
        "",
        "## Decisions",
        "",
        f"1. **Support policy: `{policy}`.** "
        + (
            "`same_class` is preferred to `all_cases` by the rule of the protocol."
            if policy == "same_class"
            else (
                "`all_cases` is preferred to `same_class` by the rule of the protocol."
                if policy_comparison.preferred == "all_cases"
                else "Neither policy is preferred to the other by the rule of the protocol, "
                "and the protocol keeps `all_cases` in that case."
            )
        ),
        f"2. **Epochs: {epochs}.** Under `{policy}`, {best} epochs has the highest mean MCC over "
        f"the datasets; {epochs} is the smallest level it is not preferred to.",
        "",
        "The MCC of these defaults is not an estimate of performance on new data: the defaults",
        "were chosen on these folds.",
        "",
        "## Policy: `same_class` minus `all_cases`, averaged over the four epoch levels",
        "",
        *_comparison_table(policy_comparison),
        "## Policy at each epoch level",
        "",
    ]
    for level in EPOCHS:
        out += [f"### {level} epochs", ""]
        out += _comparison_table(
            compare_arms(
                scores, [("same_class", level)], [("all_cases", level)], "same_class", "all_cases"
            )
        )
    out += [f"## Epochs under `{policy}`: the best level against each other level", ""]
    for comparison in epoch_comparisons.values():
        out += [f"### {comparison.a} against {comparison.b}", "", *_comparison_table(comparison)]
    other = next(p for p in POLICIES if p != policy)
    out += [f"## Epochs under `{other}`, for the record", ""]
    for comparison in decide_epochs(scores, other)[2].values():
        out += [f"### {comparison.a} against {comparison.b}", "", *_comparison_table(comparison)]

    for title, values in (("MCC", scores), ("Accuracy", accuracies)):
        out += [
            f"## {title} of each arm",
            "",
            "Mean over the repetitions of the decision set, with the standard deviation over",
            "those repetitions in brackets.",
            "",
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
        out += ["| **mean** | " + " | ".join(means) + " |", ""]
    return "\n".join(out)


def main(arguments: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=None, help="default: RESULTS.md here")
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="report a run that is not the protocol's"
    )
    options = parser.parse_args(arguments)
    try:
        lines = read_folds(options.results / "folds.csv")
        run = json.loads((options.results / "run.json").read_text(encoding="utf-8"))
        complete = run.get("scale") == "full" and all(line["scale"] == "full" for line in lines)
        if options.allow_incomplete:
            scores, accuracies = repetitions(lines, seeds=None)
            complete = False
        elif not complete:
            raise StudyError("these lines are not marked as the full run of the protocol")
        else:
            scores, accuracies = repetitions(lines)
    except (StudyError, OSError) as error:
        print(f"analyze: {error}", file=sys.stderr)
        return 1
    default = HERE / ("RESULTS.md" if complete else "results-quick/RESULTS.md")
    output = options.output or default
    output.write_text(report(scores, accuracies, run, complete=complete) + "\n", encoding="utf-8")
    print(f"report -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
