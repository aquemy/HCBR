"""The runner and the analysis of ``experiments/support_policy``. No dataset is needed."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from hcbr import HCBRClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "support_policy"))

import analyze
import run


def table(cases: int = 240, seed: int = 0) -> tuple[Any, Any]:
    """Return a small table with missing cells, text and a label that depends on two columns."""
    rng = np.random.default_rng(seed)
    cells = np.empty((cases, 5), dtype=object)
    for j, values in enumerate((3, 4, 2, 6, 3)):
        cells[:, j] = [str(v) for v in rng.integers(0, values, size=cases)]
    cells[rng.random((cases, 5)) < 0.1] = None
    signal = (cells[:, 0] == "1").astype(int) + (cells[:, 3] == "2").astype(int)
    labels = ((signal + (rng.random(cases) < 0.2)) >= 1).astype(np.int64)
    return cells, labels


# ---------------------------------------------------------------------------- the runner


def test_the_constants_of_the_runner_and_of_the_analysis_are_those_of_the_protocol() -> None:
    assert run.DATASETS == analyze.DATASETS
    assert run.POLICIES == analyze.POLICIES == ("all_cases", "same_class")
    assert run.EPOCHS == analyze.EPOCHS == (0, 1, 5, 20)
    assert run.N_SPLITS == analyze.N_SPLITS == 10
    assert run.SEEDS == analyze.SEEDS
    assert run.SEEDS["noise"] == tuple(range(1000, 1020))
    assert run.SEEDS["decision"] == tuple(range(20))
    assert not set(run.SEEDS["noise"]) & set(run.SEEDS["decision"])
    protocol_seeds = set(run.SEEDS["noise"]) | set(run.SEEDS["decision"])
    for seeds in run.QUICK_SEEDS.values():
        assert not set(seeds) & protocol_seeds


def test_confusion_counts() -> None:
    truth = np.array([1, 1, 1, 0, 0, 0, 0])
    predicted = np.array([1, 0, 1, 1, 0, 0, 0])
    assert run.confusion(truth, predicted) == (2, 1, 1, 3)
    with pytest.raises(ValueError, match="neither 0 nor 1"):
        run.confusion(truth, np.array([1, 0, 1, 2, 0, 0, 0]))


def test_each_arm_gives_what_the_classifier_gives_on_the_raw_table() -> None:
    cells, labels = table()
    train, test = next(
        StratifiedKFold(n_splits=4, shuffle=True, random_state=3).split(cells, labels)
    )
    counts = run.fold_counts(cells, labels, train, test)
    assert list(counts) == [(p, e) for p in run.POLICIES for e in run.EPOCHS]
    for (policy, epochs), got in counts.items():
        model = HCBRClassifier(support_policy=policy, epochs=epochs, random_state=0)
        predicted = model.fit(cells[train], labels[train]).predict(cells[test])
        assert got == run.confusion(labels[test], predicted), (policy, epochs)
    # The arms are not all the same model, or the comparison would be empty.
    assert len(set(counts.values())) > 1


def test_a_repetition_tests_every_case_once_per_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    cells, labels = table()
    monkeypatch.setattr(run, "dataset", lambda name, limit=None: (cells, labels))
    lines = run.repetition("toy", "decision", 7, "quick", None)
    assert len(lines) == run.N_SPLITS * len(run.POLICIES) * len(run.EPOCHS)
    assert set(lines[0]) == set(run.FIELDS)
    for policy in run.POLICIES:
        for epochs in run.EPOCHS:
            arm = [line for line in lines if (line["policy"], line["epochs"]) == (policy, epochs)]
            assert [line["fold"] for line in arm] == list(range(run.N_SPLITS))
            assert sum(line["n_test"] for line in arm) == len(labels)
            assert sum(line["tp"] + line["fn"] for line in arm) == int(labels.sum())
            assert all(line["n_train"] + line["n_test"] == len(labels) for line in arm)
    # Same seed, same lines; another seed, other folds.
    assert run.repetition("toy", "decision", 7, "quick", None) == lines
    assert run.repetition("toy", "decision", 8, "quick", None) != lines


# ---------------------------------------------------------------------------- the analysis


def test_mcc_is_the_usual_one_and_zero_where_undefined() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        truth = rng.integers(0, 2, size=60)
        predicted = np.where(rng.random(60) < 0.7, truth, 1 - truth)
        counts = run.confusion(truth, predicted)
        assert analyze.mcc(*counts) == pytest.approx(matthews_corrcoef(truth, predicted), abs=1e-12)
        assert analyze.accuracy(*counts) == pytest.approx(np.mean(truth == predicted))
    assert analyze.mcc(5, 0, 0, 0) == 0.0  # one class only
    assert analyze.mcc(3, 4, 0, 0) == 0.0  # one answer only
    assert analyze.mcc(0, 0, 0, 0) == 0.0
    # Counts of the size of the largest dataset do not overflow.
    assert analyze.mcc(50_000, 0, 0, 195_000) == pytest.approx(1.0)


def lines_for(
    value: Any, seeds: dict[str, tuple[int, ...]] = analyze.SEEDS
) -> list[dict[str, Any]]:
    """Return complete lines; ``value(set, dataset, seed, policy, epochs)`` gives tp of 100."""
    out = []
    for set_name, set_seeds in seeds.items():
        for name in analyze.DATASETS:
            for seed in set_seeds:
                for policy in analyze.POLICIES:
                    for epochs in analyze.EPOCHS:
                        tp = value(set_name, name, seed, policy, epochs)
                        out += [
                            {
                                "scale": "full",
                                "dataset": name,
                                "set": set_name,
                                "seed": seed,
                                "fold": fold,
                                "policy": policy,
                                "epochs": epochs,
                                "n_train": 1800,
                                "n_test": 200,
                                "tp": tp,
                                "fp": 0,
                                "fn": 100 - tp,
                                "tn": 100,
                            }
                            for fold in range(analyze.N_SPLITS)
                        ]
    return out


def test_a_repetition_is_the_mean_of_its_folds() -> None:
    lines = lines_for(lambda *_: 80)
    lines[0]["tp"], lines[0]["fn"] = 100, 0  # one fold of the first repetition is perfect
    scores, accuracies = analyze.repetitions(lines)
    usual = analyze.mcc(80, 0, 20, 100)
    first = scores["noise"]["adult"]["all_cases", 0]
    assert first.shape == (20,)
    assert first[0] == pytest.approx((9 * usual + 1.0) / 10)
    assert first[1] == pytest.approx(usual)
    assert accuracies["noise"]["adult"]["all_cases", 0][0] == pytest.approx((9 * 0.9 + 1.0) / 10)
    assert accuracies["decision"]["skin"]["same_class", 20][5] == pytest.approx(0.9)


def test_lines_that_are_not_the_run_of_the_protocol_are_refused() -> None:
    lines = lines_for(lambda *_: 80)
    kept = [
        line
        for line in lines
        if not (
            line["dataset"] == "skin"
            and line["set"] == "decision"
            and line["seed"] < 10
            and line["policy"] == "all_cases"
        )
    ]
    with pytest.raises(analyze.StudyError, match="40 repetitions missing, 0 unexpected"):
        analyze.repetitions(kept)
    with pytest.raises(analyze.StudyError, match="appears twice"):
        analyze.repetitions([*lines, lines[0]])
    with pytest.raises(analyze.StudyError, match="has folds"):
        analyze.repetitions(lines[1:])
    broken = [dict(line) for line in lines]
    broken[5]["tn"] += 1
    with pytest.raises(analyze.StudyError, match="do not add up"):
        analyze.repetitions(broken)
    with pytest.raises(analyze.StudyError, match="unexpected"):
        analyze.repetitions(lines, seeds={"noise": (1000,), "decision": (0,)})
    # Without the seeds of the protocol, whatever is there is taken.
    few = {"noise": (9000, 9001), "decision": (9100, 9101)}
    scores, _ = analyze.repetitions(lines_for(lambda *_: 80, few), seeds=None)
    assert scores["decision"]["heart"]["all_cases", 5].shape == (2,)


def test_the_rule_for_one_dataset() -> None:
    noise = np.array([0.02, -0.02] * 10)  # sigma about 0.0205, standard error about 0.0046
    sigma = float(np.std(noise, ddof=1))
    large = analyze.difference(noise, np.full(20, 0.05))
    assert large.mean == pytest.approx(0.05)
    assert large.sigma == pytest.approx(sigma)
    assert large.z == pytest.approx(0.05 / (sigma / math.sqrt(20)))
    assert large.resolved
    # Sigma comes from the noise set alone: a decision set with no spread does not shrink it.
    assert analyze.difference(noise, np.full(20, 0.012)).z == pytest.approx(
        0.012 / (sigma / math.sqrt(20))
    )
    assert not analyze.difference(noise, np.full(20, 0.012)).resolved  # z about 2.6
    # Precisely measured but too small to matter.
    tiny = analyze.difference(noise / 100, np.full(20, 0.009))
    assert abs(tiny.z) > 3
    assert not tiny.resolved
    assert analyze.difference(noise, np.full(20, -0.05)).resolved
    # No noise at all: the size alone decides.
    assert analyze.difference(np.zeros(20), np.full(20, 0.01)).resolved
    assert analyze.difference(np.zeros(20), np.full(20, 0.01)).z == math.inf
    assert not analyze.difference(np.zeros(20), np.full(20, 0.0099)).resolved
    assert analyze.difference(np.zeros(20), np.zeros(20)).z == 0.0


def differences(means: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
    noise = {name: np.array([0.004, -0.004] * 10) for name in analyze.DATASETS}
    decision = {name: np.full(20, mean) for name, mean in zip(analyze.DATASETS, means, strict=True)}
    return noise, decision


@pytest.mark.parametrize(
    ("means", "wins_a", "wins_b", "preferred"),
    [
        ([0.05, 0.05, 0.05, 0, 0, 0, 0], 3, 0, "a"),
        ([0.05, 0.05, 0, 0, 0, 0, 0], 2, 0, None),  # two datasets are not enough
        ([0.05, 0.05, 0.05, 0.05, -0.05, 0, 0], 4, 1, "a"),
        ([0.05, 0.05, 0.05, 0.05, -0.05, -0.05, 0], 4, 2, None),  # a margin of two
        ([0.02, 0.02, 0.02, -0.005, -0.005, -0.005, -0.005], 3, 0, None),  # macro below 0.01
        ([-0.05, -0.05, -0.05, 0, 0, 0, 0], 0, 3, "b"),
        ([0.05, 0.05, 0.05, -0.3, 0, 0, 0], 3, 1, None),  # wins but loses on average
        ([0, 0, 0, 0, 0, 0, 0], 0, 0, None),
    ],
)
def test_the_rule_over_the_datasets(
    means: list[float], wins_a: int, wins_b: int, preferred: str | None
) -> None:
    comparison = analyze.compare("a", "b", *differences(means))
    assert (comparison.wins_a, comparison.wins_b) == (wins_a, wins_b)
    assert comparison.macro == pytest.approx(sum(means) / 7)
    assert comparison.preferred == preferred


def scores_from(value: Any) -> analyze.Values:
    """``value(dataset, policy, epochs)`` is the MCC of every repetition of the decision set.

    The noise set adds a spread that differs from arm to arm, so that no paired difference has
    a standard deviation of zero.
    """
    jitter = np.array([0.004, -0.004] * 10)

    def spread(policy: str, epochs: int) -> Any:
        return jitter * (1 + analyze.EPOCHS.index(epochs) + 5 * analyze.POLICIES.index(policy))

    return {
        set_name: {
            name: {
                (policy, epochs): np.full(20, float(value(name, policy, epochs)))
                + (spread(policy, epochs) if set_name == "noise" else 0.0)
                for policy in analyze.POLICIES
                for epochs in analyze.EPOCHS
            }
            for name in analyze.DATASETS
        }
        for set_name in ("noise", "decision")
    }


def test_same_class_becomes_the_default_only_when_it_is_preferred() -> None:
    better = scores_from(lambda name, policy, epochs: 0.5 + 0.05 * (policy == "same_class"))
    policy, comparison = analyze.decide_policy(better)
    assert policy == "same_class"
    assert comparison.wins_a == 7
    worse = scores_from(lambda name, policy, epochs: 0.5 - 0.05 * (policy == "same_class"))
    policy, comparison = analyze.decide_policy(worse)
    assert (policy, comparison.preferred) == ("all_cases", "all_cases")
    equal = scores_from(lambda name, policy, epochs: 0.5)
    policy, comparison = analyze.decide_policy(equal)
    assert (policy, comparison.preferred) == ("all_cases", None)
    # Better on two datasets only: unresolved, so the default stays.
    partly = scores_from(
        lambda name, policy, epochs: (
            0.5 + 0.2 * (policy == "same_class" and name in ("adult", "skin"))
        )
    )
    assert analyze.decide_policy(partly)[0] == "all_cases"
    # The difference is averaged over the epoch levels: +0.08 at one level is +0.02 on average.
    one_level = scores_from(
        lambda name, policy, epochs: 0.5 + 0.08 * (policy == "same_class" and epochs == 20)
    )
    policy, comparison = analyze.decide_policy(one_level)
    assert comparison.macro == pytest.approx(0.02)
    assert policy == "same_class"


def test_the_default_number_of_epochs_is_the_smallest_that_is_not_worse() -> None:
    by_level = {0: 0.40, 1: 0.50, 5: 0.503, 20: 0.506}
    scores = scores_from(lambda name, policy, epochs: by_level[epochs])
    default, best, comparisons = analyze.decide_epochs(scores, "all_cases")
    assert best == 20
    assert comparisons[0].preferred == "20 epochs"  # 0.11 better everywhere
    assert comparisons[1].preferred is None  # 0.006 better: measured, but too small to count
    assert default == 1
    flat = scores_from(lambda name, policy, epochs: 0.5)
    assert analyze.decide_epochs(flat, "all_cases")[:2] == (0, 0)  # equal: the smaller level
    harmful = scores_from(lambda name, policy, epochs: 0.6 - 0.01 * epochs)
    assert analyze.decide_epochs(harmful, "same_class")[:2] == (0, 0)
    needed = scores_from(lambda name, policy, epochs: {0: 0.3, 1: 0.4, 5: 0.5, 20: 0.6}[epochs])
    assert analyze.decide_epochs(needed, "all_cases")[:2] == (20, 20)
    # The other policy does not enter the choice.
    mixed = scores_from(
        lambda name, policy, epochs: (
            by_level[epochs] if policy == "all_cases" else 0.9 - 0.02 * epochs
        )
    )
    assert analyze.decide_epochs(mixed, "all_cases")[0] == 1
    assert analyze.decide_epochs(mixed, "same_class")[0] == 0


def test_the_report_states_the_decisions_and_marks_what_is_not_a_result() -> None:
    scores, accuracies = analyze.repetitions(
        lines_for(lambda s, n, seed, p, e: 80 + (e > 0) * 10 + seed % 3)
    )
    run_info = {"commit": "abc", "hcbr": "0", "seconds": 1}
    text = analyze.report(scores, accuracies, run_info, complete=True)
    assert "**Support policy: `all_cases`.** Neither policy is preferred" in text
    assert "**Epochs: 1.**" in text
    assert "not a result" not in text
    assert text.count("| adult |") == 4 + 1 + 3 + 3 + 2
    assert "**This is not a result.**" in analyze.report(
        scores, accuracies, run_info, complete=False
    )
