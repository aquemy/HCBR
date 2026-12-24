"""The runner and the analysis of ``experiments/support_policy``. No dataset is needed."""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from hcbr import FeatureSetEncoder, HCBRClassifier, _core

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "support_policy"))

import analyze
import run

ARMS = [(policy, epochs) for policy in analyze.POLICIES for epochs in analyze.EPOCHS]


def test_the_arms_are_in_the_order_of_the_protocol() -> None:
    assert list(analyze.ARMS) == ARMS
    assert ARMS == [
        ("all_cases", 0),
        ("all_cases", 1),
        ("all_cases", 5),
        ("all_cases", 20),
        ("same_class", 0),
        ("same_class", 1),
        ("same_class", 5),
        ("same_class", 20),
    ]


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
    # The generator is the one the protocol names.
    assert list(first["random"]) == list(np.random.default_rng([4, 2]).permutation(train))
    # The order is a function of the repetition and of the fold, and of nothing else.
    assert list(run.training_orders(train, 4, 2)["random"]) == list(first["random"])
    others = [(5, 2), (4, 3), (1004, 2), (2, 4)]
    for seed, fold in others:
        assert list(run.training_orders(train, seed, fold)["random"]) != list(first["random"])


def test_a_repetition(monkeypatch: pytest.MonkeyPatch) -> None:
    cells, labels = run.made_up("adult")
    calls: list[tuple[list[int], list[int]]] = []
    real = run.fold_counts

    returned: list[Any] = []

    def spy(cells: Any, labels: Any, train: Any, test: Any) -> Any:
        calls.append((list(train), list(test)))
        returned.append(real(cells, labels, train, test))
        return returned[-1]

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
    # A line carries the counts of the call made with the order it names.
    for fold in range(run.N_SPLITS):
        for policy, epochs in ARMS:
            assert by_key[fold, "random", policy, epochs] == returned[2 * fold][policy, epochs]
            assert by_key[fold, "file", policy, epochs] == returned[2 * fold + 1][policy, epochs]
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


def test_the_full_run_reads_the_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def load(name: str) -> Any:
        asked.append(name)
        return run.fetch_data.Table(
            columns=["1", "2"], rows=[["a", None], ["b", "c"], ["a", "c"]], labels=[1, 0, 1]
        )

    monkeypatch.setattr(run.fetch_data, "load", load)
    run.dataset.cache_clear()
    try:
        cells, labels = run.dataset("heart", "full")
    finally:
        run.dataset.cache_clear()
    assert asked == ["heart"]
    assert cells.tolist() == [["a", None], ["b", "c"], ["a", "c"]]
    assert cells.dtype == object
    assert labels.tolist() == [1, 0, 1]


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
    assert info["extension_sha256"] == hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest()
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
    relabelled = info | {"scale": "full", "uncommitted_changes": False}
    (tmp_path / "run.json").write_text(json.dumps(relabelled))
    content = (tmp_path / "folds.csv").read_text().replace("quick,", "full,")
    (tmp_path / "folds.csv").write_text(content)
    (tmp_path / "RESULTS.md").unlink()
    assert analyze.main(["--results", str(tmp_path)]) == 1
    assert "is not a fold of adult" in capsys.readouterr().err  # made-up tables, not the datasets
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


def git(directory: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *arguments],
        cwd=directory,
        check=True,
        capture_output=True,
    )


def test_the_state_of_the_tree_is_read_from_git(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "kept.txt").write_text("a")
    (tmp_path / ".gitignore").write_text("ignored/\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "first")
    assert not run.uncommitted_changes(tmp_path)
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "x").write_text("x")
    assert not run.uncommitted_changes(tmp_path)  # what git ignores does not count
    (tmp_path / "new.txt").write_text("b")
    assert run.uncommitted_changes(tmp_path)  # a file git does not know
    (tmp_path / "new.txt").unlink()
    (tmp_path / "kept.txt").write_text("changed")
    assert run.uncommitted_changes(tmp_path)  # a tracked file that differs


def test_the_full_run_records_the_tree_as_it_was_before_its_own_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "results"
    states = iter([False, False])  # clean at the start, clean when the last fit is done

    def state() -> bool:
        # The results of the run are in the tree once written: looking then would say "changed".
        return output.exists() or next(states)

    monkeypatch.setattr(run, "uncommitted_changes", state)
    monkeypatch.setattr(run.fetch_data, "fetch", lambda *_, **__: [])
    monkeypatch.setattr(run, "repetition", lambda *_: [dict.fromkeys(run.FIELDS, 0)])
    assert run.main(["--output", str(output)]) == 0
    info = json.loads((output / "run.json").read_text())
    assert (info["scale"], info["uncommitted_changes"]) == ("full", False)
    assert info["seeds"] == {"noise": list(range(1000, 1020)), "decision": list(range(20))}
    assert next(states, "used up") == "used up"  # looked exactly twice

    # A tree that changed while the run was going is recorded as such.
    changed = tmp_path / "changed"
    states = iter([False, True])
    monkeypatch.setattr(run, "uncommitted_changes", lambda: changed.exists() or next(states))
    assert run.main(["--output", str(changed)]) == 0
    assert json.loads((changed / "run.json").read_text())["uncommitted_changes"] is True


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


CASES = dict.fromkeys(analyze.DATASETS, 2000)  # what the made-up lines below hold out


def lines_for(
    value: Any, seeds: dict[str, tuple[int, ...]] = analyze.SEEDS, order: str = "random"
) -> list[dict[str, Any]]:
    """Return complete lines of one order; ``value(set, dataset, seed, policy, epochs)`` is tp.

    Each fold holds out 200 cases of 2,000, half of them positive.
    """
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
    # Lines that are not made from the datasets of the manifest.
    analyze.repetitions(lines, "random", cases=CASES)
    with pytest.raises(analyze.StudyError, match="is not a fold of heart"):
        analyze.repetitions(lines, "random", cases=CASES | {"heart": 270})
    short = [
        line | {"n_train": 1801, "n_test": 199, "tn": 99}
        if (line["dataset"], line["seed"], line["fold"]) == ("skin", 3, 9)
        else line
        for line in lines
    ]
    with pytest.raises(analyze.StudyError, match="holds out 1999 cases, not 2000"):
        analyze.repetitions(short, "random", cases=CASES)
    assert set(analyze.manifest_cases()) == set(analyze.DATASETS)
    assert analyze.manifest_cases()["heart"] == 270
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
        ([-0.02, -0.02, -0.02, 0.005, 0.005, 0.005, 0.005], 0, 3, None),  # macro above -0.01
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


#: The spread of the noise set in :func:`scores_from`, before the factor of each arm (1 to 9).
#: Small enough for a difference of 0.01 between any two arms to be resolved.
JITTER = np.array([0.0005, -0.0005] * 10)


def scores_from(value: Any, noise_value: Any = None) -> analyze.Values:
    """``value(dataset, policy, epochs)`` is the mean MCC of the decision set.

    The two sets are made unlike each other, so that using one for the other shows: the
    decision set is spread widely around its mean, with the same spread in every arm, so that
    paired differences keep their mean; the noise set has the means of ``noise_value`` (default:
    all equal) and a small spread that differs from arm to arm.
    """
    jitter = JITTER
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
    ("all_cases", "same_class", "expected"),
    [
        # No difference anywhere: the first arm of the order.
        ({0: 0.5, 1: 0.5, 5: 0.5, 20: 0.5}, None, ("all_cases", 0)),
        # 1 epoch beats 0; larger levels add less than what counts.
        ({0: 0.40, 1: 0.50, 5: 0.503, 20: 0.506}, None, ("all_cases", 1)),
        ({0: 0.6, 1: 0.585, 5: 0.55, 20: 0.4}, None, ("all_cases", 0)),  # training harms
        ({0: 0.3, 1: 0.4, 5: 0.5, 20: 0.6}, None, ("all_cases", 20)),  # every step helps
        ({0: 0.5, 1: 0.3, 5: 0.6, 20: 0.6}, None, ("all_cases", 5)),
        # Steps of 0.009 are each too small; 0 loses to 5 and 20, 1 loses to 20, 5 to nothing.
        ({0: 0.40, 1: 0.409, 5: 0.418, 20: 0.427}, None, ("all_cases", 5)),
        # same_class ahead by less than what counts: all_cases stays.
        (
            {0: 0.5, 1: 0.5, 5: 0.5, 20: 0.5},
            {0: 0.509, 1: 0.509, 5: 0.509, 20: 0.509},
            ("all_cases", 0),
        ),
        # same_class ahead at every level: every all_cases arm is dominated.
        ({0: 0.5, 1: 0.5, 5: 0.5, 20: 0.5}, {0: 0.6, 1: 0.6, 5: 0.6, 20: 0.6}, ("same_class", 0)),
        # same_class wins only once trained for long; all_cases is flat.
        ({0: 0.5, 1: 0.5, 5: 0.5, 20: 0.5}, {0: 0.3, 1: 0.4, 5: 0.6, 20: 0.6}, ("same_class", 5)),
        # The best all_cases arm is level with the best same_class arm: all_cases, at that level.
        ({0: 0.4, 1: 0.4, 5: 0.4, 20: 0.6}, {0: 0.6, 1: 0.5, 5: 0.5, 20: 0.5}, ("all_cases", 20)),
        # all_cases best untrained; same_class better at trained levels only, and below that.
        (
            {0: 0.60, 1: 0.40, 5: 0.40, 20: 0.40},
            {0: 0.55, 1: 0.45, 5: 0.45, 20: 0.45},
            ("all_cases", 0),
        ),
    ],
)
def test_the_defaults_are_the_first_arm_that_nothing_is_preferred_to(
    all_cases: dict[int, float], same_class: dict[int, float] | None, expected: analyze.Arm
) -> None:
    scores = scores_from(by_level(all_cases, same_class))
    decision = analyze.decide(scores)
    assert decision.arm == (decision.policy, decision.epochs) == expected
    assert len(decision.comparisons) == 28
    means = {
        (policy, epochs): (all_cases if policy == "all_cases" else same_class or all_cases)[epochs]
        for policy, epochs in ARMS
    }
    for (a, b), comparison in decision.comparisons.items():
        assert ARMS.index(a) < ARMS.index(b)
        assert (comparison.a, comparison.b) == (analyze.arm_label(a), analyze.arm_label(b))
        assert comparison.macro == pytest.approx(means[a] - means[b])
    # With the same difference on every dataset, an arm is dominated exactly by those that are
    # ahead of it by 0.01 or more; nothing is preferred to the defaults, and every arm before
    # them in the order is dominated.
    for arm in ARMS:
        ahead = [other for other in ARMS if means[other] - means[arm] >= 0.01]
        assert decision.dominated_by[arm] == ahead, arm
    assert decision.dominated_by[expected] == []
    assert all(decision.dominated_by[arm] for arm in ARMS[: ARMS.index(expected)])


def per_dataset(values: dict[analyze.Arm, list[float]]) -> Any:
    """Scores of 0.5 everywhere, plus the given amounts per dataset for the arms named."""
    return lambda name, policy, epochs: (
        0.5 + values.get((policy, epochs), [0.0] * 7)[analyze.DATASETS.index(name)]
    )


def test_the_defaults_are_never_an_arm_that_another_arm_beats() -> None:
    # same_class untrained is ahead of all_cases on three datasets and behind on one, which is
    # not enough to be preferred. Trained for 20 epochs it is ahead on all seven. A rule that
    # settles the level of each policy first stops at all_cases, which an arm beats everywhere.
    scores = scores_from(
        per_dataset(
            {
                ("same_class", 0): [0.07, 0.07, 0.07, -0.02, 0, 0, 0],
                ("same_class", 20): [0.05] * 7,
            }
        )
    )
    decision = analyze.decide(scores)
    untrained = decision.comparisons[("all_cases", 0), ("same_class", 0)]
    assert (untrained.wins_a, untrained.wins_b, untrained.preferred) == (1, 3, None)
    for level in analyze.EPOCHS:
        assert decision.dominated_by["all_cases", level] == [("same_class", 20)]
    # Of the two arms that nothing is preferred to, the one with fewer epochs.
    assert decision.dominated_by["same_class", 0] == decision.dominated_by["same_class", 20] == []
    assert decision.arm == ("same_class", 0)


def test_whatever_the_scores_nothing_is_preferred_to_the_defaults() -> None:
    rng = np.random.default_rng(11)
    chosen = set()
    for _ in range(300):
        amounts = {arm: list(rng.choice([-0.06, -0.02, 0.0, 0.02, 0.06], size=7)) for arm in ARMS}
        decision = analyze.decide(scores_from(per_dataset(amounts)))
        assert decision.dominated_by[decision.arm] == []
        assert all(decision.dominated_by[arm] for arm in ARMS[: ARMS.index(decision.arm)])
        best = max(ARMS, key=lambda arm: sum(amounts[arm]))
        assert decision.dominated_by[best] == []  # the arm with the highest mean never is
        chosen.add(decision.arm)
    assert len(chosen) > 3  # the made-up scores do lead to different defaults


def test_an_arm_is_dominated_by_smaller_levels_as_well_as_larger_ones() -> None:
    # 0 epochs is preferred to 1 epoch, 20 epochs to 0, and 20 against 1 is unresolved. Then 0
    # and 1 are both dominated, and the defaults are neither.
    zero_minus_one = np.array([0.02, 0.02, 0.02, 0.02, -0.04, -0.04, 0.10])
    twenty_minus_zero = np.array([-0.04, -0.04, 0.02, 0.02, 0.02, 0.02, 0.10])
    values = {
        ("all_cases", 1): list(-zero_minus_one),
        ("all_cases", 5): list(-zero_minus_one),
        ("all_cases", 20): list(twenty_minus_zero),
        **{("same_class", level): [-0.3] * 7 for level in analyze.EPOCHS},
    }
    decision = analyze.decide(scores_from(per_dataset(values)))
    assert (
        decision.comparisons[("all_cases", 0), ("all_cases", 1)].preferred == "all_cases, 0 epochs"
    )
    assert (
        decision.comparisons[("all_cases", 0), ("all_cases", 20)].preferred
        == "all_cases, 20 epochs"
    )
    assert decision.comparisons[("all_cases", 1), ("all_cases", 20)].preferred is None
    assert decision.dominated_by["all_cases", 1] == [("all_cases", 0)]
    assert decision.arm == ("all_cases", 20)


def test_the_decision_reads_its_means_in_the_decision_set_only() -> None:
    # The noise set says the opposite of the decision set, as loudly as it can.
    decision_set = by_level({0: 0.3, 1: 0.6, 5: 0.6, 20: 0.6}, {0: 0.3, 1: 0.7, 5: 0.7, 20: 0.7})
    noise_set = by_level({0: 0.9, 1: 0.2, 5: 0.2, 20: 0.2}, {0: 0.1, 1: 0.0, 5: 0.0, 20: 0.0})
    decision = analyze.decide(scores_from(decision_set, noise_set))
    assert decision.arm == ("same_class", 1)
    comparison = decision.comparisons[("all_cases", 1), ("same_class", 1)]
    assert comparison.macro == pytest.approx(-0.1)
    # And sigma in the noise set only: the decision set is spread by 0.12, the noise set by
    # far less, which is what the comparison reports (the two arms differ by a factor of 5).
    assert comparison.datasets["adult"].sigma == pytest.approx(float(np.std(JITTER * 5, ddof=1)))


def study_lines() -> list[dict[str, Any]]:
    """Lines of a made-up complete run in which the two orders and the two sets disagree.

    Random orders, decision set: same_class is far ahead once trained. Order of the file:
    all_cases is far ahead. Noise set: every arm alike.
    """

    def random_order(set_name: str, name: str, seed: int, policy: str, epochs: int) -> int:
        if set_name == "noise":
            return 70 + seed % 2
        return 60 + 30 * (policy == "same_class" and epochs > 0) + seed % 2

    def file_order(set_name: str, name: str, seed: int, policy: str, epochs: int) -> int:
        return 50 + 40 * (policy == "all_cases") + seed % 2

    return lines_for(random_order) + lines_for(file_order, order="file")


def test_the_report_states_the_decision_and_marks_what_is_not_a_result() -> None:
    lines = study_lines()
    by_order = {order: analyze.repetitions(lines, order) for order in analyze.ORDERS}
    run_info = {"commit": "abc", "hcbr": "0", "seconds": 1, "extension_sha256": "f" * 64}
    text = analyze.report(by_order, run_info, complete=True)
    assert '**Defaults: `support_policy="same_class"`, `epochs=1`.**' in text
    assert (
        "the first: `same_class, 1 epoch`; `same_class, 5 epochs`; `same_class, 20 epochs`." in text
    )
    assert "1 epochs" not in text
    assert "not a result" not in text
    # 28 pairs; the defaults against the 7 other arms, the policies at the 4 levels, two tables
    # of the arms and three for the order of the file: one line per dataset in each.
    assert text.count("\n| all_cases, ") + text.count("\n| same_class, ") == 28
    assert text.count("| adult |") == 7 + 4 + 2 + 3
    assert "Deviations from the protocol: none." in text

    def cell(heading: str, row: str, column: int) -> str:
        section = text[text.index(heading) :]
        line = next(line for line in section.splitlines() if line.startswith(f"| {row} |"))
        return line.split("|")[column + 1].strip()

    low, high = analyze.mcc(60, 0, 40, 100), analyze.mcc(90, 0, 10, 100)
    spread = (analyze.mcc(61, 0, 39, 100) - low) / 2
    # The tables of the arms hold the decision set (0.60 or 0.90 of the positives found), not
    # the noise set (0.70 everywhere), and the random orders, not the order of the file.
    assert cell("## MCC of each arm", "heart", 1).startswith(f"{low + spread:.4f} (")
    assert cell("## MCC of each arm", "heart", 6).startswith(
        f"{high + (analyze.mcc(91, 0, 9, 100) - high) / 2:.4f} ("
    )
    assert cell("## Accuracy of each arm", "heart", 1).startswith("0.8025 (")
    assert cell("### MCC of each arm, order of the file", "heart", 1).startswith(
        f"{(analyze.mcc(90, 0, 10, 100) + analyze.mcc(91, 0, 9, 100)) / 2:.4f} ("
    )
    assert cell("### Accuracy of each arm, order of the file", "heart", 1).startswith("0.9525 (")
    assert cell("### Accuracy of each arm, order of the file", "heart", 6).startswith("0.7525 (")
    # Standard deviations use n - 1: half of the 20 repetitions find one more positive.
    values = np.array([analyze.mcc(60 + s % 2, 0, 40 - s % 2, 100) for s in range(20)])
    assert cell("## MCC of each arm", "heart", 1) == (
        f"{values.mean():.4f} ({values.std(ddof=1):.4f})"
    )
    assert f"({values.std(ddof=0):.4f})" != f"({values.std(ddof=1):.4f})"
    # The line of means is the mean of the lines above it, decision set.
    assert cell("## MCC of each arm", "**mean**", 1) == f"{values.mean():.4f}"
    assert (
        cell("## MCC of each arm", "**mean**", 6)
        == f"{high + (analyze.mcc(91, 0, 9, 100) - high) / 2:.4f}"
    )
    # The table of the pairs: which side the counts and the sign belong to.
    pair = next(
        line
        for line in text.splitlines()
        if line.startswith("| all_cases, 1 epoch | same_class, 1 epoch |")
    )
    gap = values.mean() - (high + (analyze.mcc(91, 0, 9, 100) - high) / 2)
    assert [c.strip() for c in pair.split("|")[3:7]] == [
        "0",
        "7",
        f"{gap:+.4f}",
        "same_class, 1 epoch",
    ]
    assert gap < -0.2
    # z keeps its sign, and is infinite where the noise set shows no spread at all.
    assert cell("### 1 epoch\n", "heart", 3) == "-inf"
    assert cell("## The two policies at the same level\n\n### 0 epochs", "heart", 3) == "+0.0"
    # Signs: file minus random is positive for all_cases untrained (0.90 against 0.60)...
    assert cell("### MCC in the order of the file minus", "heart", 1).startswith("+0.2")
    assert cell("### MCC in the order of the file minus", "heart", 6).startswith("-0.3")
    # ...and "A minus B" is all_cases minus same_class: negative once trained, as the heading says.
    assert "| dataset | all_cases, 1 epoch minus same_class, 1 epoch |" in text
    assert cell("## The two policies at the same level\n\n### 0 epochs", "heart", 1) == "+0.0000"
    assert cell("### 1 epoch\n", "heart", 1).startswith("-0.2")
    assert cell("### 1 epoch\n", "heart", 4) == "yes, same_class, 1 epoch"
    marked = analyze.report(by_order, run_info, complete=False)
    assert "**This is not a result.**" in marked


def test_the_analysis_command_on_a_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = study_lines()
    monkeypatch.setattr(analyze, "manifest_cases", lambda: CASES)

    def write(run_info: dict[str, Any], content: list[dict[str, Any]] = lines) -> None:
        (tmp_path / "run.json").write_text(json.dumps(run_info))
        with (tmp_path / "folds.csv").open("w") as stream:
            stream.write(",".join(run.FIELDS) + "\n")
            stream.writelines(",".join(str(line[f]) for f in run.FIELDS) + "\n" for line in content)

    info = {"scale": "full", "uncommitted_changes": False, "commit": "abc"}
    output = tmp_path / "report.md"
    arguments = ["--results", str(tmp_path), "--output", str(output)]
    write(info)
    assert analyze.main(arguments) == 0
    text = output.read_text()
    # The decision is taken on the lines of the random orders, not on those of the file order.
    assert '**Defaults: `support_policy="same_class"`, `epochs=1`.**' in text
    assert f"from `{tmp_path.name}/folds.csv`" in text
    assert "not a result" not in text

    # The lines may be kept compressed; the report is the same but for the name of the file.
    (tmp_path / "folds.csv.xz").write_bytes(lzma.compress((tmp_path / "folds.csv").read_bytes()))
    (tmp_path / "folds.csv").unlink()
    assert analyze.main(arguments) == 0
    assert output.read_text() == text.replace("/folds.csv`", "/folds.csv.xz`")
    (tmp_path / "folds.csv.xz").unlink()

    output.unlink()
    for changed in (True, None):
        write(info | {"uncommitted_changes": changed})
        assert analyze.main(arguments) == 1
        assert "not made from a tree without uncommitted changes" in capsys.readouterr().err
    monkeypatch.setattr(analyze, "manifest_cases", lambda: CASES | {"skin": 245057})
    write(info)
    assert analyze.main(arguments) == 1
    assert "is not a fold of skin" in capsys.readouterr().err
    assert not output.exists()
