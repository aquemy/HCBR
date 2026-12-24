"""The runner and the analysis of ``experiments/support_policy``. No dataset is needed."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from hcbr import FeatureSetEncoder, HCBRClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "support_policy"))

import analyze
import run

ARMS = [(policy, epochs) for policy in analyze.POLICIES for epochs in analyze.EPOCHS]


# ---------------------------------------------------------------------------- the runner


def test_the_constants_of_the_runner_and_of_the_analysis_are_those_of_the_protocol() -> None:
    assert run.DATASETS == analyze.DATASETS
    assert run.POLICIES == analyze.POLICIES == ("all_cases", "same_class")
    assert run.EPOCHS == analyze.EPOCHS == (0, 1, 5, 20)
    assert run.ORDERS == analyze.ORDERS == ("random", "file")
    assert run.N_SPLITS == analyze.N_SPLITS == 10
    assert run.SEEDS == analyze.SEEDS
    assert run.SEEDS["noise"] == tuple(range(1000, 1020))
    assert run.SEEDS["decision"] == tuple(range(20))
    protocol_seeds = set(run.SEEDS["noise"]) | set(run.SEEDS["decision"])
    assert len(protocol_seeds) == 40
    for seeds in run.QUICK_SEEDS.values():
        assert not set(seeds) & protocol_seeds
    assert (analyze.Z_RESOLVED, analyze.SMALLEST_USEFUL, analyze.WINS_MARGIN) == (3.0, 0.01, 3)


def test_confusion_counts() -> None:
    truth = np.array([1, 1, 1, 0, 0, 0, 0])
    predicted = np.array([1, 0, 1, 1, 0, 0, 0])
    assert run.confusion(truth, predicted) == (2, 1, 1, 3)
    with pytest.raises(ValueError, match="neither 0 nor 1"):
        run.confusion(truth, np.array([1, 0, 1, 2, 0, 0, 0]))


def test_each_arm_gives_what_the_classifier_gives_on_the_raw_table() -> None:
    cells, labels = run.made_up("heart")
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=3)
    train, test = next(folds.split(cells, labels))
    train = np.random.default_rng(5).permutation(train)
    counts = run.fold_counts(cells, labels, train, test)
    assert list(counts) == ARMS
    for (policy, epochs), got in counts.items():
        model = HCBRClassifier(support_policy=policy, epochs=epochs, random_state=0)
        predicted = model.fit(cells[train], labels[train]).predict(cells[test])
        assert got == run.confusion(labels[test], predicted), (policy, epochs)
    # The arms are not all the same model, or the comparison would be empty.
    assert len(set(counts.values())) > 1


def test_the_models_see_the_training_part_only_in_the_order_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells, labels = run.made_up("skin")
    cells = cells.copy()
    cells[:, 0] = [f"case {i}" for i in range(len(cells))]  # a column that names the case
    train = np.array([7, 3, 150, 42, 9, 200, 11, 1, 90, 60, 4, 250, 30, 2, 5, 6])
    test = np.array([0, 8, 10, 12, 13, 14])
    seen: dict[str, Any] = {"encoder": [], "models": []}

    class Encoder(FeatureSetEncoder):  # type: ignore[misc]
        def fit(self, X: Any, y: Any = None) -> Any:
            seen["encoder"].append([row[0] for row in X])
            return super().fit(X, y)

    class Classifier(HCBRClassifier):  # type: ignore[misc]
        def fit(self, X: Any, y: Any) -> Any:
            seen["models"].append((self.get_params(), X.shape[0], list(y)))
            return super().fit(X, y)

    monkeypatch.setattr(run, "FeatureSetEncoder", Encoder)
    monkeypatch.setattr(run, "HCBRClassifier", Classifier)
    run.fold_counts(cells, labels, train, test)

    # One encoder, fitted on the training cases and on nothing else, in the order given.
    assert seen["encoder"] == [[f"case {i}" for i in train]]
    assert len(seen["models"]) == len(ARMS)
    defaults = HCBRClassifier().get_params()
    for (policy, epochs), (params, rows, y) in zip(ARMS, seen["models"], strict=True):
        assert rows == len(train)
        assert y == list(labels[train])  # the labels follow the order of the cases
        expected = defaults | {"support_policy": policy, "epochs": epochs, "random_state": 0}
        assert params == expected  # everything else is the default of the classifier


def test_training_orders() -> None:
    train = np.arange(0, 400, 2)
    first = run.training_orders(train[::-1].copy(), seed=4, fold=2)
    assert list(first) == list(run.ORDERS)
    assert list(first["file"]) == list(train)  # ascending: the order of the file
    assert sorted(first["random"]) == list(train)
    assert list(first["random"]) != list(train)
    # The order is a function of the repetition and of the fold, and of nothing else.
    assert list(run.training_orders(train, 4, 2)["random"]) == list(first["random"])
    others = [(5, 2), (4, 3), (1004, 2), (2, 4)]
    for seed, fold in others:
        assert list(run.training_orders(train, seed, fold)["random"]) != list(first["random"])


def test_a_repetition(monkeypatch: pytest.MonkeyPatch) -> None:
    cells, labels = run.made_up("adult")
    calls: list[tuple[list[int], list[int]]] = []
    real = run.fold_counts

    def spy(cells: Any, labels: Any, train: Any, test: Any) -> Any:
        calls.append((list(train), list(test)))
        return real(cells, labels, train, test)

    monkeypatch.setattr(run, "fold_counts", spy)
    lines = run.repetition("adult", "decision", 7, "quick")
    assert len(lines) == run.N_SPLITS * len(run.ORDERS) * len(ARMS)
    assert set(lines[0]) == set(run.FIELDS)
    assert {line["scale"] for line in lines} == {"quick"}
    for order in run.ORDERS:
        for policy, epochs in ARMS:
            arm = [
                line
                for line in lines
                if (line["order"], line["policy"], line["epochs"]) == (order, policy, epochs)
            ]
            assert [line["fold"] for line in arm] == list(range(run.N_SPLITS))
            assert sum(line["n_test"] for line in arm) == len(labels)  # every case tested once
            assert sum(line["tp"] + line["fn"] for line in arm) == int(labels.sum())
            assert all(line["n_train"] + line["n_test"] == len(labels) for line in arm)

    # The folds are those of the protocol: stratified, shuffled, seeded by the repetition.
    expected = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=7).split(cells, labels))
    assert len(calls) == 2 * run.N_SPLITS
    share = labels.mean()
    for fold, (train, test) in enumerate(expected):
        random_call, file_call = calls[2 * fold], calls[2 * fold + 1]
        assert random_call[1] == file_call[1] == list(test)  # both orders, the same held-out part
        assert file_call[0] == list(train) == sorted(train)
        assert random_call[0] == list(run.training_orders(train, 7, fold)["random"])
        assert not set(random_call[0]) & set(test)
        assert abs(labels[test].mean() - share) < 1.5 / len(test)  # stratified
    # 0 epochs does not depend on the order; training does.
    by_key = {
        (line["fold"], line["order"], line["policy"], line["epochs"]): (
            line["tp"],
            line["fp"],
            line["fn"],
            line["tn"],
        )
        for line in lines
    }
    for fold in range(run.N_SPLITS):
        for policy in run.POLICIES:
            assert by_key[fold, "random", policy, 0] == by_key[fold, "file", policy, 0]
    assert any(
        by_key[fold, "random", policy, epochs] != by_key[fold, "file", policy, epochs]
        for fold in range(run.N_SPLITS)
        for policy, epochs in ARMS
    )


def test_repetitions_are_reproducible_and_differ_from_one_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = run.repetition("breast", "decision", 7, "quick")
    assert run.repetition("breast", "decision", 7, "quick") == lines

    held_out: list[list[int]] = []
    real = run.fold_counts

    def spy(cells: Any, labels: Any, train: Any, test: Any) -> Any:
        held_out.append(list(test))
        return real(cells, labels, train, test)

    monkeypatch.setattr(run, "fold_counts", spy)
    cells, labels = run.made_up("breast")

    def folds_of(seed: int) -> list[list[int]]:
        held_out.clear()
        run.repetition("breast", "decision", seed, "quick")
        return held_out[::2]  # one entry per fold: the two orders share the held-out part

    # Each seed has the folds scikit-learn gives for that very seed, so a seed of the noise set
    # never repeats the folds of a seed of the decision set.
    for seed in (7, 8, 1007):
        expected = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        assert folds_of(seed) == [list(test) for _, test in expected.split(cells, labels)]
    assert folds_of(7) != folds_of(8)
    assert folds_of(7) != folds_of(1007)


def test_made_up_tables_are_not_datasets() -> None:
    cells, labels = run.dataset("skin", "quick")
    assert cells.shape == (run.QUICK_CASES, 5)
    assert 0 < labels.sum() < len(labels)
    assert not np.array_equal(cells, run.dataset("heart", "quick")[0])


def test_the_command_runs_end_to_end_on_made_up_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_dataset(*_: Any, **__: Any) -> Any:
        raise AssertionError("--quick read a dataset")

    monkeypatch.setattr(run.fetch_data, "load", no_dataset)
    monkeypatch.setattr(run.fetch_data, "fetch", no_dataset)
    assert run.main(["--quick", "--output", str(tmp_path)]) == 0
    info = json.loads((tmp_path / "run.json").read_text())
    assert info["scale"] == "quick"
    assert info["seeds"] == {"noise": [9000, 9001], "decision": [9100, 9101]}
    assert len(info["extension_sha256"]) == 64
    assert (info["policies"], info["epochs"], info["orders"]) == (
        ["all_cases", "same_class"],
        [0, 1, 5, 20],
        ["random", "file"],
    )
    lines = analyze.read_folds(tmp_path / "folds.csv")
    assert len(lines) == 7 * 4 * 10 * 2 * 8
    assert {(line["set"], line["seed"]) for line in lines} == {
        ("noise", 9000),
        ("noise", 9001),
        ("decision", 9100),
        ("decision", 9101),
    }

    # The analysis refuses it as a result, and reports it only when told to, marked as such.
    assert analyze.main(["--results", str(tmp_path)]) == 1
    assert "not marked as the full run" in capsys.readouterr().err
    assert not (tmp_path / "RESULTS.md").exists()
    assert analyze.main(["--results", str(tmp_path), "--allow-incomplete"]) == 0
    text = (tmp_path / "RESULTS.md").read_text()
    assert "**This is not a result.**" in text
    assert "**Defaults: `support_policy=" in text

    # Lines that claim to be the full run but are not are refused too.
    (tmp_path / "run.json").write_text(json.dumps(info | {"scale": "full"}))
    content = (tmp_path / "folds.csv").read_text().replace("quick,", "full,")
    (tmp_path / "folds.csv").write_text(content)
    (tmp_path / "RESULTS.md").unlink()
    assert analyze.main(["--results", str(tmp_path)]) == 1
    assert "not the run of the protocol" in capsys.readouterr().err
    assert not (tmp_path / "RESULTS.md").exists()


def test_the_full_run_refuses_a_changed_tree_and_results_that_are_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def must_not_run(*_: Any, **__: Any) -> Any:
        raise AssertionError("the run started")

    monkeypatch.setattr(run, "repetition", must_not_run)
    monkeypatch.setattr(run.fetch_data, "fetch", lambda *_, **__: [])
    monkeypatch.setattr(run, "uncommitted_changes", lambda: True)
    assert run.main(["--output", str(tmp_path)]) == 1
    assert "uncommitted changes" in capsys.readouterr().err
    monkeypatch.setattr(run, "uncommitted_changes", lambda: False)
    (tmp_path / "folds.csv").write_text("")
    assert run.main(["--output", str(tmp_path)]) == 1
    assert "not made twice" in capsys.readouterr().err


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
    value: Any, seeds: dict[str, tuple[int, ...]] = analyze.SEEDS, order: str = "random"
) -> list[dict[str, Any]]:
    """Return complete lines of one order; ``value(set, dataset, seed, policy, epochs)`` is tp."""
    return [
        {
            "scale": "full",
            "dataset": name,
            "set": set_name,
            "seed": seed,
            "fold": fold,
            "order": order,
            "policy": policy,
            "epochs": epochs,
            "n_train": 1800,
            "n_test": 200,
            "tp": value(set_name, name, seed, policy, epochs),
            "fp": 0,
            "fn": 100 - value(set_name, name, seed, policy, epochs),
            "tn": 100,
        }
        for set_name, set_seeds in seeds.items()
        for name in analyze.DATASETS
        for seed in set_seeds
        for policy, epochs in ARMS
        for fold in range(analyze.N_SPLITS)
    ]


def test_a_repetition_is_the_mean_of_its_folds_and_orders_are_kept_apart() -> None:
    lines = lines_for(lambda *_: 80) + lines_for(lambda *_: 60, order="file")
    lines[0]["tp"], lines[0]["fn"] = 100, 0  # one fold of the first repetition is perfect
    scores, accuracies = analyze.repetitions(lines, "random")
    usual = analyze.mcc(80, 0, 20, 100)
    first = scores["noise"]["adult"]["all_cases", 0]
    assert first.shape == (20,)
    assert first[0] == pytest.approx((9 * usual + 1.0) / 10)
    assert first[1] == pytest.approx(usual)
    assert accuracies["noise"]["adult"]["all_cases", 0][0] == pytest.approx((9 * 0.9 + 1.0) / 10)
    assert accuracies["decision"]["skin"]["same_class", 20][5] == pytest.approx(0.9)
    by_file, _ = analyze.repetitions(lines, "file")
    assert by_file["noise"]["adult"]["all_cases", 0][0] == pytest.approx(
        analyze.mcc(60, 0, 40, 100)
    )


def test_the_value_of_a_seed_goes_to_its_set_and_its_place() -> None:
    lines = lines_for(lambda set_name, name, seed, policy, epochs: 50 + seed % 1000)
    scores, _ = analyze.repetitions(lines, "random")
    for set_name, first in (("noise", 1000), ("decision", 0)):
        got = scores[set_name]["heart"]["same_class", 5]
        assert list(got) == pytest.approx(
            [analyze.mcc(50 + s - first, 0, 50 - s + first, 100) for s in analyze.SEEDS[set_name]]
        )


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
        analyze.repetitions(kept, "random")
    with pytest.raises(analyze.StudyError, match="repetitions missing"):
        analyze.repetitions(lines, "file")  # that order was not run at all
    with pytest.raises(analyze.StudyError, match="appears twice"):
        analyze.repetitions([*lines, lines[0]], "random")
    with pytest.raises(analyze.StudyError, match="has folds"):
        analyze.repetitions(lines[1:], "random")
    broken = [dict(line) for line in lines]
    broken[5]["tn"] += 1
    with pytest.raises(analyze.StudyError, match="do not add up"):
        analyze.repetitions(broken, "random")
    with pytest.raises(analyze.StudyError, match="unexpected"):
        analyze.repetitions(lines, "random", seeds={"noise": (1000,), "decision": (0,)})
    with pytest.raises(analyze.StudyError, match="an order that is not"):
        analyze.repetitions([*lines, lines[0] | {"order": "sorted"}], "random")
    # The seeds of one set under the name of the other.
    swapped = [
        line | {"set": "noise" if line["set"] == "decision" else "decision"} for line in lines
    ]
    with pytest.raises(analyze.StudyError, match="repetitions missing"):
        analyze.repetitions(swapped, "random")
    # Without the seeds of the protocol, whatever is there is taken, if there is enough of it.
    few = {"noise": (9000, 9001), "decision": (9100, 9101)}
    scores, _ = analyze.repetitions(lines_for(lambda *_: 80, few), "random", seeds=None)
    assert scores["decision"]["heart"]["all_cases", 5].shape == (2,)
    one = {"noise": (9000,), "decision": (9100, 9101)}
    with pytest.raises(analyze.StudyError, match="fewer than two"):
        analyze.repetitions(lines_for(lambda *_: 80, one), "random", seeds=None)


def test_the_rule_for_one_dataset() -> None:
    noise = np.array([0.02, -0.02] * 10)  # sigma about 0.0205, standard error about 0.0046
    sigma = float(np.std(noise, ddof=1))
    large = analyze.difference(noise, np.full(20, 0.05))
    assert large.mean == pytest.approx(0.05)
    assert large.sigma == pytest.approx(sigma)
    assert large.z == pytest.approx(0.05 / (sigma / math.sqrt(20)))
    assert large.resolved
    # Sigma comes from the noise set alone and the mean from the decision set alone: a wide
    # decision set does not hide a difference, and a shifted noise set does not create one.
    wide = np.array([0.55, -0.45] * 10)
    assert analyze.difference(noise, wide).mean == pytest.approx(0.05)
    assert analyze.difference(noise, wide).sigma == pytest.approx(sigma)
    assert analyze.difference(noise, wide).resolved
    shifted = analyze.difference(noise + 0.3, np.zeros(20))
    assert (shifted.mean, shifted.resolved) == (0.0, False)
    assert shifted.sigma == pytest.approx(sigma)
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


def scores_from(value: Any, noise_value: Any = None) -> analyze.Values:
    """``value(dataset, policy, epochs)`` is the mean MCC of the decision set.

    The two sets are made unlike each other, so that using one for the other shows: the
    decision set is spread widely around its mean, with the same spread in every arm, so that
    paired differences keep their mean; the noise set has the means of ``noise_value`` (default:
    all equal) and a small spread that differs from arm to arm.
    """
    jitter = np.array([0.004, -0.004] * 10)
    wide = np.linspace(-0.2, 0.2, 20)

    def spread(policy: str, epochs: int) -> Any:
        return jitter * (1 + analyze.EPOCHS.index(epochs) + 5 * analyze.POLICIES.index(policy))

    return {
        "noise": {
            name: {
                (policy, epochs): (
                    0.5 if noise_value is None else noise_value(name, policy, epochs)
                )
                + spread(policy, epochs)
                for policy, epochs in ARMS
            }
            for name in analyze.DATASETS
        },
        "decision": {
            name: {
                (policy, epochs): float(value(name, policy, epochs)) + wide
                for policy, epochs in ARMS
            }
            for name in analyze.DATASETS
        },
    }


def by_level(levels: dict[int, float], other: dict[int, float] | None = None) -> Any:
    """Scores that depend on the level only: ``levels`` for all_cases, ``other`` for same_class."""
    other = levels if other is None else other
    return lambda name, policy, epochs: (levels if policy == "all_cases" else other)[epochs]


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ({0: 0.40, 1: 0.50, 5: 0.503, 20: 0.506}, 1),  # 1 beats 0; nothing larger beats 1
        ({0: 0.5, 1: 0.5, 5: 0.5, 20: 0.5}, 0),  # no difference: the smallest
        ({0: 0.6, 1: 0.59, 5: 0.55, 20: 0.4}, 0),  # training harms
        ({0: 0.3, 1: 0.4, 5: 0.5, 20: 0.6}, 20),  # every step helps
        ({0: 0.5, 1: 0.3, 5: 0.6, 20: 0.6}, 5),  # 5 beats 0 and 1; 20 adds nothing
        ({0: 0.5, 1: 0.3, 5: 0.505, 20: 0.508}, 0),  # 1 is worse, and nothing beats 0 by enough
        ({0: 0.40, 1: 0.409, 5: 0.418, 20: 0.427}, 5),  # steps of 0.009: only the larger gaps count
    ],
)
def test_the_level_of_a_policy_is_the_smallest_that_no_larger_level_beats(
    levels: dict[int, float], expected: int
) -> None:
    scores = scores_from(by_level(levels))
    comparisons = analyze.compare_levels(scores, "all_cases")
    assert sorted(comparisons) == [(1, 0), (5, 0), (5, 1), (20, 0), (20, 1), (20, 5)]
    assert analyze.level_of(comparisons) == expected
    for (larger, smaller), comparison in comparisons.items():
        assert (comparison.a, comparison.b) == (
            analyze.epochs_label(larger),
            analyze.epochs_label(smaller),
        )
        assert comparison.macro == pytest.approx(levels[larger] - levels[smaller])


def test_a_level_is_not_skipped_because_the_best_one_fails_to_beat_it() -> None:
    # 1 epoch beats 0 on three datasets. 20 epochs has the highest mean, but against 0 it wins
    # on three and loses on one: not preferred. The level is 1 all the same, not 0.
    def value(name: str, policy: str, epochs: int) -> float:
        i = analyze.DATASETS.index(name)
        if epochs == 0:
            return 0.5
        if epochs == 20:
            return 0.5 + (0.2 if i < 3 else -0.05 if i == 3 else 0.0)
        return 0.5 + (0.05 if i < 3 else 0.0)

    comparisons = analyze.compare_levels(scores_from(value), "all_cases")
    assert comparisons[1, 0].preferred == "1 epoch"
    assert (comparisons[20, 0].wins_a, comparisons[20, 0].wins_b) == (3, 1)
    assert comparisons[20, 0].preferred is None
    assert analyze.level_of(comparisons) == 1


def test_the_policies_are_compared_at_their_own_levels() -> None:
    # all_cases is best untrained (0.60); same_class is better at every trained level and worse
    # untrained. On the average of the levels same_class is ahead, yet no arm beats all_cases
    # untrained, so the defaults must be all_cases and 0.
    all_cases = {0: 0.60, 1: 0.40, 5: 0.40, 20: 0.40}
    same_class = {0: 0.55, 1: 0.45, 5: 0.45, 20: 0.45}
    decision = analyze.decide(scores_from(by_level(all_cases, same_class)))
    assert decision.levels == {"all_cases": 0, "same_class": 0}
    assert decision.policies.macro == pytest.approx(-0.05)
    assert decision.policies.preferred == "all_cases"
    assert (decision.policy, decision.epochs) == ("all_cases", 0)

    # Each policy with a level of its own: same_class needs 5 epochs and is then well ahead.
    all_cases = {0: 0.50, 1: 0.50, 5: 0.50, 20: 0.50}
    same_class = {0: 0.30, 1: 0.40, 5: 0.60, 20: 0.60}
    decision = analyze.decide(scores_from(by_level(all_cases, same_class)))
    assert decision.levels == {"all_cases": 0, "same_class": 5}
    assert decision.policies.macro == pytest.approx(0.10)
    assert (decision.policy, decision.epochs) == ("same_class", 5)


def test_all_cases_stays_unless_same_class_is_preferred() -> None:
    equal = analyze.decide(scores_from(by_level({0: 0.5, 1: 0.6, 5: 0.6, 20: 0.6})))
    assert (equal.policy, equal.epochs, equal.policies.preferred) == ("all_cases", 1, None)

    # Better on two datasets only: unresolved over the datasets, so the default stays.
    def partly(name: str, policy: str, epochs: int) -> float:
        return 0.5 + 0.2 * (policy == "same_class" and name in ("adult", "skin"))

    decision = analyze.decide(scores_from(partly))
    assert (decision.policy, decision.policies.wins_a, decision.policies.preferred) == (
        "all_cases",
        2,
        None,
    )
    # Ahead by less than what counts.
    slightly = analyze.decide(
        scores_from(lambda name, policy, epochs: 0.5 + 0.009 * (policy == "same_class"))
    )
    assert (slightly.policy, slightly.policies.preferred) == ("all_cases", None)


def test_the_decision_reads_its_means_in_the_decision_set_only() -> None:
    # The noise set says the opposite of the decision set, as loudly as it can.
    decision_set = by_level({0: 0.3, 1: 0.6, 5: 0.6, 20: 0.6}, {0: 0.3, 1: 0.7, 5: 0.7, 20: 0.7})
    noise_set = by_level({0: 0.9, 1: 0.2, 5: 0.2, 20: 0.2}, {0: 0.1, 1: 0.0, 5: 0.0, 20: 0.0})
    decision = analyze.decide(scores_from(decision_set, noise_set))
    assert decision.levels == {"all_cases": 1, "same_class": 1}
    assert decision.policies.macro == pytest.approx(0.1)
    assert (decision.policy, decision.epochs) == ("same_class", 1)
    # And sigma in the noise set only: the decision set is spread by 0.12, the noise set by
    # 0.02 at most, which is what the comparison reports.
    assert decision.policies.datasets["adult"].sigma == pytest.approx(
        float(np.std(np.array([0.004, -0.004] * 10) * 5, ddof=1))
    )


def test_the_report_states_the_decisions_and_marks_what_is_not_a_result() -> None:
    def tp(set_name: str, name: str, seed: int, policy: str, epochs: int) -> int:
        return 80 + (epochs > 0) * 10 + seed % 3

    random = analyze.repetitions(lines_for(tp), "random")
    by_file = analyze.repetitions(lines_for(lambda *_: 70, order="file"), "file")
    run_info = {"commit": "abc", "hcbr": "0", "seconds": 1, "extension_sha256": "f" * 64}
    text = analyze.report({"random": random, "file": by_file}, run_info, complete=True)
    assert "1 epoch under `all_cases`; 1 epoch under `same_class`." in text
    assert "Neither policy, each at its level, is preferred to the other" in text
    assert '**Defaults: `support_policy="all_cases"`, `epochs=1`.**' in text
    assert "1 epochs" not in text
    assert "not a result" not in text
    # One line per dataset in: the policy comparison, 6 level comparisons per policy, the
    # policies at 4 levels and on average, two tables per arm, two tables for the file order.
    assert text.count("| adult |") == 1 + 12 + 5 + 2 + 2
    marked = analyze.report({"random": random, "file": by_file}, run_info, complete=False)
    assert "**This is not a result.**" in marked
