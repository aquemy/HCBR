"""The stress benchmark of ``experiments/stress``. No dataset is downloaded."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import matthews_corrcoef, roc_auc_score

pytest.importorskip("lightgbm")

from hcbr import HCBRClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "stress"))

import stress_data
import stress_methods as methods
import stress_report as report
import stress_run as run
import stress_synthetic as synthetic

SMALL = synthetic.SMALL


def dense(cases: Any) -> np.ndarray:
    return np.asarray(sp.csr_array(cases).todense()) != 0


def by_condition(family: str, seed: int = 1) -> dict[str, synthetic.Problem]:
    return {p.condition: p for p in synthetic.problems(family, seed, SMALL)}


# --- the made-up problems -----------------------------------------------------------------------


@pytest.mark.parametrize("family", synthetic.FAMILIES)
@pytest.mark.parametrize("sizes", [synthetic.SMALL, synthetic.FULL])
def test_a_family_lists_the_conditions_it_yields(family: str, sizes: synthetic.Sizes) -> None:
    if sizes is synthetic.FULL and family == "dimension":
        pytest.skip("the full dimension family is large; its names are checked below")
    yielded = [p.condition for p in synthetic.problems(family, 3, sizes)]
    assert yielded == synthetic.conditions(family, sizes)
    assert len(set(yielded)) == len(yielded)


def test_the_full_sizes_are_those_of_the_protocol() -> None:
    assert synthetic.Sizes(2000, 10000, 500, 2000, (100, 1000, 10000, 100000)) == synthetic.FULL
    assert synthetic.conditions("dimension") == [
        "features=100",
        "features=1000",
        "features=10000",
        "features=100000",
    ]
    assert (synthetic.FEATURES, synthetic.SIGNAL) == (200, 20)
    assert (synthetic.P_SIGNAL, synthetic.P_NOISE) == (0.3, 0.1)
    assert len(synthetic.conditions("cut")) == 10
    assert len(synthetic.conditions("copies")) == 8


@pytest.mark.parametrize("family", synthetic.FAMILIES)
def test_a_seed_gives_one_sample_and_another_seed_another(family: str) -> None:
    first, again, other = (list(synthetic.problems(family, s, SMALL)) for s in (5, 5, 6))
    for a, b, c in zip(first, again, other, strict=True):
        assert (a.train != b.train).nnz == 0
        assert np.array_equal(a.train_labels, b.train_labels)
        assert (a.test != b.test).nnz == 0
        assert a.train.shape != c.train.shape or (a.train != c.train).nnz > 0
        assert a.train.shape[0] == len(a.train_labels)
        assert a.test.shape[0] == len(a.test_labels)
        assert a.train.shape[1] == a.test.shape[1]


def test_two_families_do_not_share_a_sample() -> None:
    cut, noise = by_condition("cut")["t=0,encoding=set"], by_condition("label_noise")["flipped=0.0"]
    assert (cut.train != noise.train).nnz > 0


def test_the_score_counts_the_two_halves_of_the_signal() -> None:
    present = np.zeros((3, synthetic.FEATURES), dtype=bool)
    present[0, [0, 1, 2]] = True
    present[1, [10, 11]] = True
    present[2, [0, 10, 25, 199]] = True
    assert synthetic.score(present).tolist() == [3, -2, 0]


def test_cut_labels_by_the_score_and_both_encodings_hold_the_same_cases() -> None:
    problems = by_condition("cut")
    for t in synthetic.CUTS:
        as_set, as_table = problems[f"t={t},encoding=set"], problems[f"t={t},encoding=table"]
        for cases, labels, table in (
            (as_set.train, as_set.train_labels, as_table.train),
            (as_set.test, as_set.test_labels, as_table.test),
        ):
            present = dense(cases)
            assert present.shape[1] == synthetic.FEATURES
            assert np.array_equal(labels, synthetic.score(present) > t)
            both = dense(table)
            assert both.shape[1] == 2 * synthetic.FEATURES
            assert np.array_equal(both[:, 1::2], present)
            assert np.array_equal(both[:, 0::2], ~present)
        assert np.array_equal(as_set.train_labels, as_table.train_labels)
    shares = [problems[f"t={t},encoding=set"].test_labels.mean() for t in synthetic.CUTS]
    assert shares == sorted(shares, reverse=True)
    assert shares[0] > 0.8
    assert shares[-1] < 0.1


def test_the_signal_and_the_noise_have_their_frequencies() -> None:
    present = dense(next(iter(synthetic.problems("cut", 2, synthetic.FULL))).test)
    assert abs(present[:, : synthetic.SIGNAL].mean() - synthetic.P_SIGNAL) < 0.01
    assert abs(present[:, synthetic.SIGNAL :].mean() - synthetic.P_NOISE) < 0.005


def test_xor_labels_by_exactly_one_of_two_features() -> None:
    for problem in by_condition("xor").values():
        for cases, labels in (
            (problem.train, problem.train_labels),
            (problem.test, problem.test_labels),
        ):
            present = dense(cases)
            if "table" in problem.condition:
                present = present[:, 1::2]
            assert np.array_equal(labels, present[:, 0] ^ present[:, 1])
            assert 0.35 < present[:, :2].mean() < 0.65


def test_label_noise_flips_training_labels_only_and_nests_the_flips() -> None:
    problems = list(synthetic.problems("label_noise", 4, synthetic.FULL))
    truth = synthetic.score(dense(problems[0].train)) > 0
    flipped_before = np.zeros(len(truth), dtype=bool)
    for rate, problem in zip(synthetic.FLIPS, problems, strict=True):
        assert (problem.train != problems[0].train).nnz == 0
        assert np.array_equal(problem.test_labels, synthetic.score(dense(problem.test)) > 0)
        flipped = problem.train_labels != truth
        assert abs(flipped.mean() - rate) < 0.03
        assert not (flipped_before & ~flipped).any()
        flipped_before = flipped
    assert not (problems[0].train_labels != truth).any()


def test_order_gives_the_same_cases_in_three_orders() -> None:
    problems = by_condition("order")
    shuffled = problems["order=shuffled"]
    rows = sorted(map(tuple, dense(shuffled.train).astype(int).tolist()))
    for name, first in (("negatives_first", 0), ("positives_first", 1)):
        problem = problems[f"order={name}"]
        assert sorted(map(tuple, dense(problem.train).astype(int).tolist())) == rows
        assert np.array_equal(problem.train_labels, synthetic.score(dense(problem.train)) > 0)
        changes = np.flatnonzero(np.diff(problem.train_labels))
        assert len(changes) == 1
        assert problem.train_labels[0] == first
        assert (problem.test != shuffled.test).nnz == 0
    assert len(np.flatnonzero(np.diff(shuffled.train_labels))) > 10


def test_dimension_keeps_the_first_columns_of_the_largest() -> None:
    problems = list(synthetic.problems("dimension", 7, SMALL))
    widths = [p.train.shape[1] for p in problems]
    assert widths == list(SMALL.dimensions)
    largest = problems[-1]
    for problem in problems:
        d = problem.train.shape[1]
        assert problem.train.shape[0] == SMALL.dimension_train
        assert problem.test.shape[0] == SMALL.dimension_test
        assert (problem.train != largest.train[:, :d]).nnz == 0
        assert (problem.test != largest.test[:, :d]).nnz == 0
        signal = dense(problem.train)[:, : synthetic.SIGNAL]
        assert np.array_equal(problem.train_labels, synthetic.score(signal) > 0)
    noise = dense(largest.test)[:, synthetic.SIGNAL :]
    assert abs(noise.mean() - synthetic.DIMENSION_P_NOISE) < 0.005
    assert noise.any(axis=0).mean() > 0.99


def test_copies_writes_one_feature_several_times() -> None:
    problems = by_condition("copies", seed=9)
    base = dense(problems["kind=noise,copies=0"].train)
    assert base.shape[1] == synthetic.FEATURES
    for copies in synthetic.NOISE_COPIES:
        problem = problems[f"kind=noise,copies={copies}"]
        present = dense(problem.train)
        assert present.shape[1] == synthetic.FEATURES + copies
        assert np.array_equal(present[:, : synthetic.FEATURES], base)
        assert np.array_equal(problem.train_labels, synthetic.score(base) > 0)
        block = present[:, synthetic.FEATURES :]
        if copies:
            assert (block == block[:, :1]).all()
            assert 0.35 < block[:, 0].mean() < 0.65
            assert not np.array_equal(block[:, 0], base[:, 0])
            assert dense(problem.test).shape[1] == synthetic.FEATURES + copies
    for copies in synthetic.SIGNAL_COPIES:
        for cases in (problems[f"kind=signal,copies={copies}"].train,):
            present = dense(cases)
            assert present.shape[1] == synthetic.FEATURES + copies
            assert (present[:, synthetic.FEATURES :] == present[:, :1]).all()
            assert np.array_equal(present[:, : synthetic.FEATURES], base)


# --- the arms -----------------------------------------------------------------------------------


def brute_cut(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    distinct = np.unique(scores)
    cuts = [0.0, distinct[0] - 1, distinct[-1] + 1, *((distinct[:-1] + distinct[1:]) / 2)]
    best: tuple[float, float, float] | None = None
    for cut in cuts:
        value = (
            matthews_corrcoef(labels, (scores > cut).astype(int)) if len(set(labels)) > 1 else 0.0
        )
        key = (-value, abs(cut), cut)
        if best is None or key < best:
            best = key
    assert best is not None
    return best[2], -best[0]


@pytest.mark.parametrize("seed", range(30))
def test_best_cut_is_the_best_of_the_cuts_it_tries(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    scores = rng.integers(-4, 5, size=n) / 4 if seed % 2 else rng.normal(size=n)
    labels = (rng.random(n) < 0.4).astype(np.int8)
    cut = methods.best_cut(scores.astype(np.float64), labels)
    expected_cut, expected_value = brute_cut(scores.astype(np.float64), labels)
    predicted = scores > cut
    counts = (
        int((predicted & (labels == 1)).sum()),
        int((predicted & (labels == 0)).sum()),
        int((~predicted & (labels == 1)).sum()),
        int((~predicted & (labels == 0)).sum()),
    )
    assert methods.mcc(*counts) == pytest.approx(expected_value, abs=1e-12)
    assert cut == pytest.approx(expected_cut)


def test_best_cut_prefers_the_cut_nearest_to_zero_then_the_lower() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    assert methods.best_cut(np.array([-2.0, -1.0, 1.0, 2.0]), labels) == 0.0
    assert methods.best_cut(np.array([3.0, 4.0, 6.0, 7.0]), labels) == 5.0
    assert methods.best_cut(np.array([-7.0, -6.0, -4.0, -3.0]), labels) == -5.0
    # No cut separates anything: every cut scores 0, and 0 is the nearest to itself.
    assert methods.best_cut(np.array([1.0, 1.0, 1.0, 1.0]), labels) == 0.0
    # Two cuts as good and as near to 0, on either side: the lower one.
    assert methods.best_cut(
        np.array([-3.0, -1.0, 1.0, 3.0]), np.array([0, 1, 0, 1], dtype=np.int8)
    ) in (
        -2.0,
        2.0,
    )
    symmetric = methods.best_cut(
        np.array([-3.0, -1.0, 1.0, 3.0]), np.array([0, 1, 0, 1], dtype=np.int8)
    )
    assert symmetric == -2.0


@pytest.mark.parametrize("seed", range(10))
def test_mcc_is_the_library_one(seed: int) -> None:
    rng = np.random.default_rng(seed)
    truth, predicted = rng.integers(0, 2, 60), rng.integers(0, 2, 60)
    counts = (
        int(((truth == 1) & (predicted == 1)).sum()),
        int(((truth == 0) & (predicted == 1)).sum()),
        int(((truth == 1) & (predicted == 0)).sum()),
        int(((truth == 0) & (predicted == 0)).sum()),
    )
    assert methods.mcc(*counts) == pytest.approx(matthews_corrcoef(truth, predicted))


def test_mcc_is_zero_when_a_class_is_never_seen_or_never_answered() -> None:
    assert methods.mcc(5, 0, 0, 0) == 0.0
    assert methods.mcc(0, 3, 0, 4) == 0.0
    assert methods.mcc(3, 0, 4, 0) == 0.0
    assert methods.mcc(100000, 0, 0, 100000) == 1.0
    assert methods.mcc(0, 100000, 100000, 0) == -1.0


def test_choose_takes_the_first_of_the_best_candidates_on_the_inner_folds() -> None:
    labels = np.array([0, 1] * 30, dtype=np.int8)
    seen = []

    def evaluate(candidate: str, a: np.ndarray, b: np.ndarray) -> float:
        seen.append((candidate, tuple(a), tuple(b)))
        return {"low": 0.1, "first": 0.7, "second": 0.7}[candidate]

    assert methods.choose(["low", "first", "second"], evaluate, labels, 3) == "first"
    assert methods.choose(["low", "second", "first"], evaluate, labels, 3) == "second"
    folds = methods.inner_folds(labels, 3)
    assert len(folds) == methods.INNER_FOLDS == 3
    assert [s[1:] for s in seen[:3]] == [(tuple(a), tuple(b)) for a, b in folds]
    assert sorted(i for _, b in folds for i in b) == list(range(60))
    assert all(labels[b].sum() == 10 for _, b in folds)
    other = methods.inner_folds(labels, 4)
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(folds, other, strict=True))


def test_the_inner_folds_hold_a_third_of_each_class() -> None:
    labels = np.zeros(90, dtype=np.int8)
    labels[::5] = 1
    for seed in range(8):
        folds = methods.inner_folds(labels, seed)
        assert [int(labels[b].sum()) for _, b in folds] == [6, 6, 6]
        assert [len(b) for _, b in folds] == [30, 30, 30]


def test_a_cut_is_chosen_on_ten_folds_or_as_many_as_the_rarer_class_allows() -> None:
    assert (methods.CUT_FOLDS, methods.INNER_FOLDS) == (10, 3)
    labels = np.zeros(200, dtype=np.int8)
    labels[::5] = 1
    for seed in range(4):
        folds = methods.cut_folds(labels, seed)
        assert [int(labels[b].sum()) for _, b in folds] == [4] * 10
        assert [len(b) for _, b in folds] == [20] * 10
        assert sorted(i for _, b in folds for i in b) == list(range(200))
    one, other = methods.cut_folds(labels, 0), methods.cut_folds(labels, 1)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(one, other, strict=True))
    for rare, expected in ((7, 7), (2, 2), (1, 2), (150, 10)):
        few = np.zeros(200, dtype=np.int8)
        few[:rare] = 1
        if rare == 1:
            continue  # one case of a class cannot be in every fold; no dataset is so small
        assert len(methods.cut_folds(few, 0)) == expected
        assert len(methods.cut_folds(1 - few, 0)) == expected


def test_choose_takes_the_mean_over_the_folds() -> None:
    labels = np.array([0, 1] * 30, dtype=np.int8)
    calls = {"a": iter([0.9, 0.0, 0.0]), "b": iter([0.4, 0.4, 0.4])}
    assert methods.choose(["a", "b"], lambda c, *_: next(calls[c]), labels, 0) == "b"


@pytest.fixture(scope="module")
def problem() -> synthetic.Problem:
    return by_condition("cut", seed=11)["t=1,encoding=set"]


@pytest.fixture(scope="module")
def answers(problem: synthetic.Problem) -> dict[str, methods.Answer]:
    arms = (*methods.SET_ARMS, "hcbr_20")
    return methods.set_arms(problem.train, problem.train_labels, problem.test, 11, arms)


def test_every_set_arm_answers_every_case(
    problem: synthetic.Problem, answers: dict[str, methods.Answer]
) -> None:
    assert list(answers) == [*methods.SET_ARMS, "hcbr_20"]
    for answer in answers.values():
        assert answer.predicted.shape == answer.score.shape == problem.test_labels.shape
        assert answer.predicted.dtype == np.int8
        assert set(answer.predicted.tolist()) <= {0, 1}
        assert answer.score.dtype == np.float64
        assert np.isfinite(answer.score).all()
        assert answer.seconds > 0
    assert roc_auc_score(problem.test_labels, answers["lr"].score) > 0.9
    assert roc_auc_score(problem.test_labels, answers["gbt"].score) > 0.8
    assert roc_auc_score(problem.test_labels, answers["nb"].score) > 0.8


@pytest.mark.parametrize(
    ("arm", "policy", "epochs"),
    [
        ("hcbr", "all_cases", 1),
        ("hcbr_0", "all_cases", 0),
        ("hcbr_5", "all_cases", 5),
        ("hcbr_20", "all_cases", 20),
        ("hcbr_same", "same_class", 1),
    ],
)
def test_an_hcbr_arm_is_the_classifier_with_its_setting(
    problem: synthetic.Problem,
    answers: dict[str, methods.Answer],
    arm: str,
    policy: str,
    epochs: int,
) -> None:
    assert methods.HCBR_SETTINGS[arm] == (policy, epochs)
    model = HCBRClassifier(support_policy=policy, epochs=epochs, random_state=0)
    model.fit(problem.train, problem.train_labels)
    assert np.array_equal(answers[arm].predicted, model.predict(problem.test))
    assert np.array_equal(answers[arm].score, model.decision_function(problem.test))


def test_the_default_arm_is_the_classifier_as_shipped(
    problem: synthetic.Problem, answers: dict[str, methods.Answer]
) -> None:
    model = HCBRClassifier(random_state=0).fit(problem.train, problem.train_labels)
    assert np.array_equal(answers["hcbr"].predicted, model.predict(problem.test))
    assert np.array_equal(answers["hcbr"].predicted, answers["hcbr"].score > 0)
    assert len({a.predicted.tobytes() for n, a in answers.items() if n.startswith("hcbr")}) > 2


def test_the_cut_arm_cuts_the_default_support_where_the_inner_folds_say(
    problem: synthetic.Problem, answers: dict[str, methods.Answer]
) -> None:
    cut_answer = answers["hcbr_cut"]
    assert np.array_equal(cut_answer.score, answers["hcbr"].score)
    held_out = np.zeros(len(problem.train_labels))
    train = sp.csr_array(problem.train)
    for a, b in methods.cut_folds(problem.train_labels, 11):
        model = HCBRClassifier(random_state=0).fit(train[a], problem.train_labels[a])
        held_out[b] = model.decision_function(train[b])
    cut = methods.best_cut(held_out, problem.train_labels)
    share = float(np.mean(held_out > cut))
    assert cut_answer.choice == f"cut={cut!r},inner_share={share:.4f}"
    assert 0.0 < share < 1.0
    assert cut != 0.0
    assert np.array_equal(cut_answer.predicted, cut_answer.score > cut)
    assert not np.array_equal(cut_answer.predicted, answers["hcbr"].predicted)


def held_out_cut(problem: synthetic.Problem, score_of: Any, seed: int) -> tuple[float, str]:
    """Return the cut chosen on held-out scores, and how an arm records it."""
    held_out = np.zeros(len(problem.train_labels))
    train = sp.csr_matrix(problem.train)
    for a, b in methods.cut_folds(problem.train_labels, seed):
        held_out[b] = score_of(train[a], problem.train_labels[a], train[b])
    cut = methods.best_cut(held_out, problem.train_labels)
    return cut, f"cut={cut!r},inner_share={np.mean(held_out > cut):.4f}"


def test_the_baselines_with_a_cut_cut_their_own_scores_where_the_inner_folds_say(
    problem: synthetic.Problem, answers: dict[str, methods.Answer]
) -> None:
    from sklearn.naive_bayes import BernoulliNB

    assert methods.CUT_ARMS == {
        "hcbr_cut": "hcbr",
        "nb_cut": "nb",
        "lr_cut": "lr",
        "gbt_cut": "gbt",
    }
    alpha = float(answers["lr"].choice.removeprefix("alpha="))

    def bayes(cases: Any, labels: Any, others: Any) -> Any:
        joint = BernoulliNB().fit(cases, labels).predict_joint_log_proba(others)
        return joint[:, 1] - joint[:, 0]

    score_of = {
        "nb_cut": bayes,
        "lr_cut": lambda c, y, o: methods._logistic(alpha).fit(c, y).decision_function(o),
        "gbt_cut": lambda c, y, o: methods._boosted(11).fit(c, y).predict(o, raw_score=True),
    }
    for arm, base in methods.CUT_ARMS.items():
        assert np.array_equal(answers[arm].score, answers[base].score), arm
        if arm == "hcbr_cut":
            continue
        cut, recorded = held_out_cut(problem, score_of[arm], 11)
        prefix = f"alpha={alpha}," if arm == "lr_cut" else ""
        assert answers[arm].choice == prefix + recorded, arm
        assert np.array_equal(answers[arm].predicted, answers[arm].score > cut), arm
        assert cut != 0.0


def test_the_penalty_is_chosen_on_cases_held_out() -> None:
    noisy = by_condition("label_noise", seed=4)["flipped=0.3"]
    train, labels = sp.csr_matrix(noisy.train), noisy.train_labels

    def area(alpha: float, fitted_on: np.ndarray, scored_on: np.ndarray) -> float:
        model = methods._logistic(alpha).fit(train[fitted_on], labels[fitted_on])
        return float(roc_auc_score(labels[scored_on], model.decision_function(train[scored_on])))

    held_out = methods.choose(methods.LR_GRID, area, labels, 4)
    in_sample = methods.choose(methods.LR_GRID, lambda alpha, a, _: area(alpha, a, a), labels, 4)
    assert held_out != in_sample  # or the problem would not tell the two apart
    answers = methods.set_arms(noisy.train, labels, noisy.test, 4, ["lr", "lr_cut"])
    assert answers["lr"].choice == f"alpha={held_out}"
    assert answers["lr_cut"].choice.startswith(f"alpha={held_out},cut=")


def test_the_score_of_naive_bayes_keeps_the_order_of_the_cases() -> None:
    from sklearn.naive_bayes import BernoulliNB

    wide = by_condition("copies", seed=9)["kind=signal,copies=100"]
    answer = methods.set_arms(wide.train, wide.train_labels, wide.test, 9, ["nb"])["nb"]
    model = BernoulliNB().fit(wide.train, wide.train_labels)
    probability = model.predict_proba(wide.test)[:, 1]
    assert np.isin(probability, [0.0, 1.0]).mean() > 0.1  # what the score must not be
    joint = model.predict_joint_log_proba(wide.test)
    assert np.array_equal(answer.score, joint[:, 1] - joint[:, 0])
    assert len(np.unique(answer.score)) > len(np.unique(probability))
    assert np.array_equal(answer.predicted, model.predict(wide.test))
    assert np.array_equal(answer.predicted, answer.score > 0)


def test_the_score_of_the_boosted_trees_is_the_sum_of_the_trees(
    problem: synthetic.Problem, answers: dict[str, methods.Answer]
) -> None:
    model = methods._boosted(11).fit(sp.csr_matrix(problem.train), problem.train_labels)
    assert (model.n_estimators, model.random_state, methods.TREES) == (100, 11, 100)
    assert np.array_equal(
        answers["gbt"].score, model.predict(sp.csr_matrix(problem.test), raw_score=True)
    )
    assert answers["gbt"].score.min() < 0 < 1 < answers["gbt"].score.max()
    assert np.array_equal(answers["gbt"].predicted, answers["gbt"].score > 0)


def test_a_warning_of_an_arm_is_not_swallowed() -> None:
    def answer() -> methods.Answer:
        warnings.warn("something else", UserWarning, stacklevel=1)
        return methods.Answer(np.zeros(2, np.int8), np.zeros(2))

    with pytest.warns(UserWarning, match="something else"):
        methods._timed(answer)


def test_the_set_arms_take_the_training_cases_in_the_order_given(
    problem: synthetic.Problem,
) -> None:
    rows = np.argsort(problem.train_labels, kind="stable")
    given = methods.set_arms(problem.train, problem.train_labels, problem.test, 11, ["hcbr"])
    sorted_ = methods.set_arms(
        sp.csr_array(problem.train)[rows], problem.train_labels[rows], problem.test, 11, ["hcbr"]
    )
    assert not np.array_equal(given["hcbr"].score, sorted_["hcbr"].score)


def test_an_unknown_arm_is_refused(problem: synthetic.Problem) -> None:
    with pytest.raises(ValueError, match="unknown arm"):
        methods.set_arms(problem.train, problem.train_labels, problem.test, 0, ["hcbr", "nope"])
    with pytest.raises(ValueError, match="unknown arms"):
        methods.table_arms(
            run.made_up("quick_a").frame,
            np.zeros(1, np.int8),
            run.made_up("quick_a").frame,
            0,
            ["nope"],
        )


def test_the_logistic_arm_chooses_its_penalty_on_the_inner_folds(
    problem: synthetic.Problem, answers: dict[str, methods.Answer], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert methods.LR_GRID == (10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)
    assert answers["lr"].choice in {f"alpha={a}" for a in methods.LR_GRID}
    monkeypatch.setattr(methods, "LR_GRID", (1e6,))
    weak = methods.set_arms(problem.train, problem.train_labels, problem.test, 11, ["lr"])["lr"]
    assert weak.choice == "alpha=1000000.0"
    assert np.abs(weak.score).std() < np.abs(answers["lr"].score).std() / 10


@pytest.fixture(scope="module")
def table() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    data = run.made_up("quick_a")
    train, test = run.splits(data.labels, 21)[0]
    return data.frame.iloc[train], data.labels[train], data.frame.iloc[test], data.labels[test]


@pytest.fixture(scope="module")
def table_answers(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
) -> dict[str, methods.Answer]:
    return methods.table_arms(table[0], table[1], table[2], 21)


def test_every_table_arm_answers_every_row(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    assert tuple(table_answers) == methods.TABLE_ARMS
    assert len(methods.TABLE_ARMS) == 17
    for answer in table_answers.values():
        assert answer.predicted.shape == answer.score.shape == (len(table[2]),)
        assert answer.predicted.dtype == np.int8
        assert np.isfinite(answer.score).all()
    for arm in ("lr_raw", "rf", "nb", "lr"):
        assert roc_auc_score(table[3], table_answers[arm].score) > 0.6


@pytest.mark.parametrize(
    ("arm", "bins"), [("hcbr", 16), ("hcbr_raw", None), ("hcbr_b4", 4), ("hcbr_b64", 64)]
)
def test_an_hcbr_table_arm_is_the_classifier_on_the_table(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
    arm: str,
    bins: int | None,
) -> None:
    model = HCBRClassifier(n_bins=bins, random_state=0).fit(methods.cells(table[0]), table[1])
    assert np.array_equal(table_answers[arm].predicted, model.predict(methods.cells(table[2])))
    assert np.allclose(
        table_answers[arm].score, model.decision_function(methods.cells(table[2])), atol=0, rtol=0
    )
    assert (methods.BINS, methods.OTHER_BINS) == (16, (4, 64))


def test_the_baselines_on_sets_see_the_sets_hcbr_sees(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    train, test = methods.encode(methods.cells(table[0]), methods.cells(table[2]), methods.BINS)
    direct = methods.set_arms(
        train, table[1], test, 21, ["hcbr", "hcbr_cut", "nb", "nb_cut", "lr", "lr_cut"]
    )
    for arm, answer in direct.items():
        assert np.array_equal(answer.predicted, table_answers[arm].predicted)
        assert np.array_equal(answer.score, table_answers[arm].score)
        assert answer.choice == table_answers[arm].choice


def test_the_chosen_arm_is_hcbr_at_the_setting_it_reports(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    assert tuple((b, e) for b in (4, 16, 64) for e in (0, 1, 5)) == methods.HCBR_GRID
    choice = dict(part.split("=") for part in table_answers["hcbr_cv"].choice.split(","))
    bins, epochs = int(choice["bins"]), int(choice["epochs"])
    model = HCBRClassifier(n_bins=bins, epochs=epochs, random_state=0)
    model.fit(methods.cells(table[0]), table[1])
    assert np.array_equal(
        table_answers["hcbr_cv"].score, model.decision_function(methods.cells(table[2]))
    )
    train_sets = {
        b: methods.encode(methods.cells(table[0]), methods.cells(table[2]), b)[0]
        for b in (4, 16, 64)
    }

    def evaluate(candidate: tuple[int, int], a: np.ndarray, b: np.ndarray) -> float:
        fitted = HCBRClassifier(epochs=candidate[1], random_state=0).fit(
            train_sets[candidate[0]][a], table[1][a]
        )
        return float(
            roc_auc_score(table[1][b], fitted.decision_function(train_sets[candidate[0]][b]))
        )

    assert methods.choose(methods.HCBR_GRID, evaluate, table[1], 21) == (bins, epochs)


def test_the_encoder_is_learned_on_the_training_rows_only(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    fewer = methods.table_arms(table[0], table[1], table[2].iloc[:15], 21)
    for arm in methods.TABLE_ARMS:
        assert np.array_equal(fewer[arm].score, table_answers[arm].score[:15]), arm
        assert np.array_equal(fewer[arm].predicted, table_answers[arm].predicted[:15]), arm


def test_the_arms_on_the_columns_are_what_the_protocol_says(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    from sklearn.pipeline import Pipeline

    plain_train, plain_test = methods._plain(table[0]), methods._plain(table[2])
    numbers, categories = methods.split_columns(plain_train)
    forest = methods._forest(numbers, categories, 21).fit(plain_train, table[1])
    assert forest.steps[-1][1].n_estimators == methods.FOREST_TREES == 300
    assert forest.steps[-1][1].random_state == 21
    assert np.array_equal(table_answers["rf"].score, forest.predict_proba(plain_test)[:, 1])
    assert np.array_equal(table_answers["rf"].predicted, forest.predict(plain_test))

    logistic = methods._raw_logistic(numbers, categories)(1.0)
    assert isinstance(logistic, Pipeline)  # fitted again on the rows of each inner fold
    settings = logistic.get_params()
    kinds = {type(v).__name__: v for v in settings.values()}
    assert kinds["SimpleImputer"].strategy == "median"
    assert kinds["SimpleImputer"].add_indicator is True
    assert "StandardScaler" in kinds
    assert kinds["OneHotEncoder"].min_frequency == methods.RARE_CATEGORY == 10
    assert kinds["OneHotEncoder"].handle_unknown == "infrequent_if_exist"
    assert kinds["LogisticRegression"].alpha == 1.0
    alpha = float(table_answers["lr_raw"].choice.removeprefix("alpha="))
    fitted = methods._raw_logistic(numbers, categories)(alpha).fit(plain_train, table[1])
    assert np.array_equal(table_answers["lr_raw"].score, fitted.decision_function(plain_test))

    for arm, base in methods.CUT_ARMS.items():
        assert np.array_equal(table_answers[arm].score, table_answers[base].score), arm
        cut = float(table_answers[arm].choice.split("cut=")[1].split(",inner_share=")[0])
        assert 0.0 <= report.inner_share({"choice": table_answers[arm].choice}) <= 1.0
        assert np.array_equal(table_answers[arm].predicted, table_answers[arm].score > cut)
    assert table_answers["lr_cut"].choice.startswith(table_answers["lr"].choice + ",cut=")

    # The cut of the boosted trees on the columns, from the folds of the seed of the repetition.
    a, _ = methods._for_boosting(plain_train, plain_test, categories)
    held_out = np.zeros(len(table[1]))
    for i, j in methods.cut_folds(table[1], 21):
        model = methods._boosted(21).fit(a.iloc[i], table[1][i])
        held_out[j] = model.predict(a.iloc[j], raw_score=True)
    cut = methods.best_cut(held_out, table[1])
    share = float(np.mean(held_out > cut))
    assert table_answers["gbt_cut"].choice == f"cut={cut!r},inner_share={share:.4f}"
    assert report.inner_share({"choice": table_answers["gbt_cut"].choice}) == round(share, 4)


def test_the_answers_do_not_depend_on_the_categories_the_whole_table_declares(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    def redeclared(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        for name in ("kind", "code"):
            more = [*frame[name].cat.categories[::-1], frame[name].cat.categories[0] * 3]
            frame[name] = frame[name].cat.set_categories(more)
        return frame

    again = methods.table_arms(redeclared(table[0]), table[1], redeclared(table[2]), 21)
    for arm in methods.TABLE_ARMS:
        assert np.array_equal(again[arm].score, table_answers[arm].score), arm
        assert np.array_equal(again[arm].predicted, table_answers[arm].predicted), arm


def test_cells_keeps_numbers_and_writes_categories_as_text() -> None:
    frame = pd.DataFrame(
        {
            "n": [1.5, np.nan, 3.0],
            "i": [1, 2, 3],
            "c": pd.Categorical.from_codes([0, -1, 1], categories=[10, 30]),
            "s": ["x", None, "z"],
            "b": [True, False, True],
        }
    )
    assert methods.split_columns(frame) == (["n", "i"], ["c", "s", "b"])
    assert methods.cells(frame).tolist() == [
        [1.5, 1, "10", "x", "True"],
        [None, 2, None, None, "False"],
        [3.0, 3, "30", "z", "True"],
    ]


def test_the_text_of_a_category_does_not_depend_on_the_other_rows() -> None:
    column = pd.Series(pd.Categorical.from_codes([0, -1, 1, 0], categories=[10, 30]))
    assert methods.as_text(column).tolist() == ["10", None, "30", "10"]
    assert methods.as_text(column.iloc[[0, 2, 3]]).tolist() == ["10", "30", "10"]
    assert methods.as_text(pd.Series([True, None, False], dtype=object)).tolist() == [
        "True",
        None,
        "False",
    ]
    frame = pd.DataFrame({"c": column, "x": [1.0, 2.0, 3.0, 4.0]})
    whole, part = methods._plain(frame), methods._plain(frame.iloc[[0, 2, 3]])
    assert whole["c0"].tolist() == ["10", "__missing__", "30", "10"]
    assert part["c0"].tolist() == ["10", "30", "10"]
    assert part.index.tolist() == [0, 2, 3]
    assert whole["c1"].dtype == np.float64


def test_a_category_of_numbers_is_never_cut_into_intervals() -> None:
    n = 400
    codes = np.arange(n) % 100
    frame = pd.DataFrame({"code": pd.Categorical(codes), "value": codes.astype(float)})
    train, _ = methods.encode(methods.cells(frame), methods.cells(frame), methods.BINS)
    by_column = train.sum(axis=0).A1 > 0
    assert by_column.sum() == 100 + methods.BINS


def test_the_table_arms_cope_with_unseen_categories_and_empty_columns() -> None:
    rng = np.random.default_rng(0)
    n = 150
    train = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "gone": np.full(n, np.nan),
            "kind": pd.Categorical(rng.choice(["a", "b"], size=n)),
        }
    )
    labels = (train["x"].to_numpy() > 0).astype(np.int8)
    test = pd.DataFrame(
        {
            "x": [0.5, -0.5, np.nan],
            "gone": [1.0, np.nan, 2.0],
            "kind": pd.Categorical(["a", "zzz", None]),
        }
    )
    answers = methods.table_arms(train, labels, test, 0)
    for arm in ("hcbr", "lr", "lr_raw", "rf", "gbt"):
        assert answers[arm].predicted[:2].tolist() == [1, 0], arm


def test_the_boosted_trees_are_the_same_twice(
    table: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    table_answers: dict[str, methods.Answer],
) -> None:
    again = methods.table_arms(table[0], table[1], table[2], 21, ["gbt", "rf"])
    assert np.array_equal(again["gbt"].score, table_answers["gbt"].score)
    assert np.array_equal(again["rf"].score, table_answers["rf"].score)
    other = methods.table_arms(table[0], table[1], table[2], 22, ["rf"])
    assert not np.array_equal(other["rf"].score, table_answers["rf"].score)


def test_fits_at_their_iteration_limit_are_counted(
    problem: synthetic.Problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(
        methods, "_logistic", lambda alpha: LogisticRegression(alpha=alpha, max_iter=1)
    )
    answer = methods.set_arms(problem.train, problem.train_labels, problem.test, 0, ["lr"])["lr"]
    assert answer.unconverged == len(methods.LR_GRID) * methods.INNER_FOLDS + 1


# --- the runner ---------------------------------------------------------------------------------


def test_the_constants_of_the_run_are_those_of_the_protocol() -> None:
    assert run.N_SPLITS == 3
    assert {"noise": tuple(range(2000, 2010)), "decision": tuple(range(3000, 3010))} == run.SEEDS
    assert {
        "noise": tuple(range(4000, 4010)),
        "decision": tuple(range(5000, 5010)),
    } == run.SYNTHETIC_SEEDS
    every = [
        s
        for group in (run.SEEDS, run.SYNTHETIC_SEEDS, run.QUICK_SEEDS)
        for v in group.values()
        for s in v
    ]
    assert len(set(every)) == len(every)
    assert run.TIMING_SEED not in every
    assert run.synthetic_arms("cut") == methods.SET_ARMS
    assert run.synthetic_arms("order") == (*methods.SET_ARMS, "hcbr_20")


def test_the_generator_of_a_family_is_seeded_by_its_rank_and_the_seed() -> None:
    assert synthetic.FAMILIES == ("cut", "xor", "label_noise", "order", "dimension", "copies")
    for rank, family in enumerate(synthetic.FAMILIES):
        drawn = synthetic._generator(family, 5).random(4)
        assert np.array_equal(drawn, np.random.default_rng([rank, 5]).random(4))


def test_uncommitted_changes_are_seen(tmp_path: Path) -> None:
    def git(*arguments: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "kept").write_text("a")
    git("add", "-A")
    git("commit", "-q", "-m", "first")
    assert run.uncommitted_changes(tmp_path) is False
    (tmp_path / "kept").write_text("b")
    assert run.uncommitted_changes(tmp_path) is True
    git("commit", "-q", "-a", "-m", "second")
    (tmp_path / "new").write_text("c")
    assert run.uncommitted_changes(tmp_path) is True


def test_a_commit_made_during_the_run_is_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heads = iter(["before", "after"])
    monkeypatch.setattr(run, "_git", lambda *_, **__: next(heads))
    monkeypatch.setattr(run, "uncommitted_changes", lambda: False)
    monkeypatch.setattr(run, "run", lambda *_: ([], 0))
    monkeypatch.setattr(run, "partition", lambda *_: {})
    monkeypatch.setattr(stress_data, "cached", lambda name: None)
    assert run.main(["--output", str(tmp_path)]) == 0
    described = json.loads((tmp_path / "run.json").read_text())
    assert (described["commit"], described["uncommitted_changes"]) == ("before", True)


def test_the_folds_of_a_repetition_hold_every_row_once() -> None:
    labels = (np.arange(90) % 5 == 0).astype(np.int8)
    folds = run.splits(labels, 20)
    assert len(folds) == 3
    assert sorted(i for _, test in folds for i in test) == list(range(90))
    for train, test in folds:
        assert sorted([*train, *test]) == list(range(90))
        assert labels[test].sum() == 6
        assert not np.array_equal(train, np.sort(train))
    again, other = run.splits(labels, 20), run.splits(labels, 21)
    assert all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for a, b in zip(folds, again, strict=True)
    )
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(folds, other, strict=True))


def test_an_arm_is_given_the_rows_of_the_fold_with_their_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = run.made_up("quick_a")
    given = []

    def record(
        train: pd.DataFrame, labels: np.ndarray, test: pd.DataFrame, seed: int
    ) -> dict[str, Any]:
        given.append((train.index.to_numpy(), labels, test.index.to_numpy(), seed))
        return {}

    monkeypatch.setattr(methods, "table_arms", record)
    assert run.tabarena_repetition("quick_a", "noise", 9000, "quick") == []
    folds = run.splits(data.labels, 9000)
    assert len(given) == len(folds) == 3
    for (rows, labels, held_out, seed), (train, test) in zip(given, folds, strict=True):
        assert np.array_equal(rows, train)
        assert np.array_equal(labels, data.labels[train])
        assert not np.array_equal(labels, data.labels[np.sort(train)])
        assert np.array_equal(held_out, test)
        assert seed == 9000


def test_a_made_up_problem_is_answered_as_generated(monkeypatch: pytest.MonkeyPatch) -> None:
    given = []

    def record(train: Any, labels: np.ndarray, test: Any, seed: int, arms: Any) -> dict[str, Any]:
        given.append((train, labels, test, seed, tuple(arms)))
        return {}

    monkeypatch.setattr(methods, "set_arms", record)
    assert run.synthetic_repetition("order", "decision", 9100, "quick") == []
    problems = list(synthetic.problems("order", 9100, SMALL))
    assert len(given) == len(problems) == 3
    for (train, labels, test, seed, arms), problem in zip(given, problems, strict=True):
        assert (sp.csr_array(train) != problem.train).nnz == 0
        assert np.array_equal(labels, problem.train_labels)
        assert (sp.csr_array(test) != problem.test).nnz == 0
        assert (seed, arms) == (9100, run.synthetic_arms("order"))


def test_the_training_order_is_drawn_for_the_fold() -> None:
    labels = (np.arange(90) % 2).astype(np.int8)
    (first, _), (second, _), _ = run.splits(labels, 5)
    expected = np.random.default_rng([5, 0]).permutation(np.sort(first))
    assert np.array_equal(first, expected)
    assert np.array_equal(second, np.random.default_rng([5, 1]).permutation(np.sort(second)))


def test_a_line_holds_the_counts_and_the_area_under_the_curve() -> None:
    truth = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    answer = methods.Answer(
        np.array([1, 1, 0, 1, 0, 0, 0], dtype=np.int8),
        np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.3, 0.0]),
        "c",
        2,
    )
    entry = run.line({"scale": "quick"}, "arm", truth, answer)
    assert (entry["tp"], entry["fp"], entry["fn"], entry["tn"]) == (2, 1, 1, 3)
    assert entry["auc"] == f"{roc_auc_score(truth, answer.score):.6f}"
    assert (entry["n_test"], entry["choice"], entry["unconverged"], entry["arm"]) == (
        7,
        "c",
        2,
        "arm",
    )
    assert (
        run.line({}, "arm", np.ones(3, np.int8), methods.Answer(np.ones(3, np.int8), np.ones(3)))[
            "auc"
        ]
        == "nan"
    )


def test_the_tasks_are_every_repetition() -> None:
    full, quick = run.tasks("full"), run.tasks("quick")
    assert len(full) == 30 * 20 + 6 * 20
    assert 30 * 20 * run.N_SPLITS * len(methods.TABLE_ARMS) == 30600
    conditions = {f: len(synthetic.conditions(f)) for f in synthetic.FAMILIES}
    assert sum(conditions[f] * 20 * len(run.synthetic_arms(f)) for f in conditions) == 7100
    assert len(set(full)) == len(full)
    assert full[0][:2] == ("tabarena", "GiveMeSomeCredit")
    assert {t[1] for t in full if t[0] == "tabarena"} == set(stress_data.read_manifest())
    assert {t[1] for t in full if t[0] == "synthetic"} == set(synthetic.FAMILIES)
    assert {(t[2], t[3]) for t in full if t[0] == "tabarena"} == {
        (k, s) for k, v in run.SEEDS.items() for s in v
    }
    assert {(t[2], t[3]) for t in full if t[0] == "synthetic"} == {
        (k, s) for k, v in run.SYNTHETIC_SEEDS.items() for s in v
    }
    assert len(quick) == 2 * 4 + 6 * 4
    assert {t[4] for t in quick} == {"quick"}


def test_the_made_up_tables_are_the_same_every_time() -> None:
    a, b, other = run.made_up("quick_a"), run.made_up("quick_a"), run.made_up("quick_b")
    assert a.frame.equals(b.frame)
    assert np.array_equal(a.labels, b.labels)
    assert not a.frame.equals(other.frame)
    assert a.frame.isna().any().any()
    assert 0.2 < a.labels.mean() < 0.3


@pytest.fixture(scope="module")
def quick_results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("stress") / "results"
    assert run.main(["--quick", "--jobs", "1", "--output", str(directory)]) == 0
    return directory


def test_a_quick_run_is_complete_and_reports(quick_results: Path, tmp_path: Path) -> None:
    spec = report.quick_spec()
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    made_up = report.read(quick_results / "synthetic.csv.xz")
    assert len(tabarena) == 2 * 4 * 3 * 17
    conditions = sum(len(synthetic.conditions(f, SMALL)) for f in synthetic.FAMILIES)
    assert len(made_up) == (conditions * 11 + 3) * 4
    report.check_tabarena(tabarena, spec)
    report.check_synthetic(made_up, spec)
    described = json.loads((quick_results / "run.json").read_text())
    assert described["scale"] == "quick"
    assert described["seeds"] == {k: list(v) for k, v in run.QUICK_SEEDS.items()}
    partition = json.loads((quick_results / "partition.json").read_text())
    assert set(partition) == set(run.QUICK_DATASETS)
    output = tmp_path / "RESULTS.md"
    assert report.main(["--quick", "--results", str(quick_results), "--output", str(output)]) == 0
    text = output.read_text()
    for heading in (
        "## Datasets",
        "## Made-up problems",
        "### Predictions",
        "### Comparisons, AUC",
        "### `copies`, MCC",
    ):
        assert heading in text
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_a_quick_run_is_the_same_with_several_processes(
    quick_results: Path, tmp_path: Path
) -> None:
    assert run.main(["--quick", "--jobs", "2", "--output", str(tmp_path)]) == 0
    for name in run.FILES.values():
        assert report.read(tmp_path / name) == report.read(quick_results / name)


def test_the_full_run_refuses_a_changed_tree_and_results_that_are_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run, "run", lambda *_: pytest.fail("the run started"))
    monkeypatch.setattr(run, "uncommitted_changes", lambda: True)
    assert run.main(["--output", str(tmp_path)]) == 1
    assert "uncommitted changes" in capsys.readouterr().err
    monkeypatch.setattr(run, "uncommitted_changes", lambda: False)
    (tmp_path / "synthetic.csv.xz").write_bytes(b"")
    assert run.main(["--output", str(tmp_path)]) == 1
    assert "already holds results" in capsys.readouterr().err


def test_the_tree_is_read_before_the_results_are_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    states = iter([False, True])
    monkeypatch.setattr(run, "uncommitted_changes", lambda: next(states))
    monkeypatch.setattr(run, "run", lambda *_: ([], 0))
    monkeypatch.setattr(run, "partition", lambda *_: {})
    monkeypatch.setattr(stress_data, "cached", lambda name: None)
    assert run.main(["--output", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "run.json").read_text())["uncommitted_changes"] is True


def test_a_run_goes_on_from_its_checkpoint(
    quick_results: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, first, second = tmp_path / "kept", tmp_path / "first", tmp_path / "second"
    assert (
        run.main(["--quick", "--jobs", "1", "--output", str(first), "--checkpoint", str(kept)]) == 0
    )
    parts = sorted(kept.iterdir())
    assert len(parts) == len(run.tasks("quick")) == 32
    assert not [p for p in parts if p.suffix != ".json"]
    for name in run.FILES.values():
        assert report.read(first / name) == report.read(quick_results / name)
    assert json.loads((first / "run.json").read_text())["repetitions_read_from_a_checkpoint"] == 0

    # Cut short: five repetitions are missing, one is of another commit, one is of another task.
    for part in parts[:5]:
        part.unlink()
    other_commit = json.loads(parts[5].read_text())
    parts[5].write_text(json.dumps({**other_commit, "commit": "0" * 40}))
    other_task = json.loads(parts[6].read_text())
    parts[6].write_text(json.dumps({**other_task, "task": [*other_task["task"][:3], 1, "quick"]}))
    ran = []
    task = run._task
    monkeypatch.setattr(run, "_task", lambda t: ran.append(t) or task(t))
    assert (
        run.main(["--quick", "--jobs", "1", "--output", str(second), "--checkpoint", str(kept)])
        == 0
    )
    assert len(ran) == 7
    assert json.loads((second / "run.json").read_text())["repetitions_read_from_a_checkpoint"] == 25
    for name in run.FILES.values():
        assert (second / name).read_bytes() == (first / name).read_bytes()
    assert len(list(kept.iterdir())) == 32

    # Nothing is left to run: no repetition is run again.
    monkeypatch.setattr(run, "_task", lambda t: pytest.fail("a repetition was run again"))
    third = tmp_path / "third"
    assert (
        run.main(["--quick", "--jobs", "2", "--output", str(third), "--checkpoint", str(kept)]) == 0
    )
    for name in run.FILES.values():
        assert (third / name).read_bytes() == (first / name).read_bytes()


def test_a_checkpoint_fills_as_the_repetitions_finish_with_several_processes(
    tmp_path: Path,
) -> None:
    kept = tmp_path / "kept"
    lines, read = run.run("quick", 2, kept.resolve() if kept.mkdir() is None else kept, "c" * 40)
    assert read == 0
    assert len(list(kept.glob("*.json"))) == 32
    again, read = run.run("quick", 2, kept, "c" * 40)
    assert (again, read) == (lines, 32)
    assert run.run("quick", 1, kept, "d" * 40)[1] == 0


def test_the_full_run_refuses_a_checkpoint_inside_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run, "run", lambda *_: pytest.fail("the run started"))
    monkeypatch.setattr(run, "uncommitted_changes", lambda: False)
    inside = Path(run.__file__).resolve().parent / "results-quick" / "kept"
    assert run.main(["--output", str(tmp_path), "--checkpoint", str(inside)]) == 1
    assert "outside the tree" in capsys.readouterr().err
    assert not inside.exists()


def test_the_lines_are_written_before_the_partitions_are_described(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any) -> dict[str, Any]:
        raise RuntimeError("no partition")

    monkeypatch.setattr(run, "partition", fail)
    with pytest.raises(RuntimeError, match="no partition"):
        run.main(["--quick", "--jobs", "1", "--output", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(run.FILES.values())
    assert len(report.read(tmp_path / "tabarena.csv.xz")) == 2 * 4 * 3 * 17


def test_a_process_keeps_one_dataset() -> None:
    assert stress_data.cached.cache_info().maxsize == 1


def test_the_seconds_are_measured_on_the_split_and_seed_of_the_timing_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = run.made_up("quick_a")
    given = []

    def record(
        train: pd.DataFrame, labels: np.ndarray, test: pd.DataFrame, seed: int
    ) -> dict[str, Any]:
        given.append((train.index.to_numpy(), labels, test.index.to_numpy(), seed))
        return {}

    monkeypatch.setattr(methods, "table_arms", record)
    assert run.timing(["quick_a"], "quick") == []
    train, test = run.splits(data.labels, run.TIMING_SEED)[0]
    assert run.TIMING_SEED == 7000
    assert np.array_equal(given[0][0], train)
    assert np.array_equal(given[0][1], data.labels[train])
    assert np.array_equal(given[0][2], test)
    assert given[0][3] == 7000


def test_the_partition_of_a_table_is_described() -> None:
    described = run.partition("quick_a", "quick")
    assert described["cases"] == run.QUICK_ROWS
    assert described["elements"] <= described["features"]
    assert described["single_feature_elements"] <= described["elements"]
    assert described["largest_element"] >= 1
    # With the intervals of the arms: the features are those of the encoding of `hcbr`.
    table = methods.cells(run.made_up("quick_a").frame)
    with_intervals = methods.encode(table, table[:1], methods.BINS)[0]
    without = methods.encode(table, table[:1], None)[0]
    assert described["features"] == int((with_intervals.sum(axis=0) > 0).sum())
    assert described["features"] != int((without.sum(axis=0) > 0).sum())


def test_the_timing_pass_keeps_seconds_only(tmp_path: Path) -> None:
    assert run.main(["--quick", "--timing", "--output", str(tmp_path)]) == 0
    lines = (tmp_path / "timing.csv").read_text().splitlines()
    assert lines[0] == "dataset,n_train,n_test,arm,seconds"
    assert len(lines) == 1 + 2 * 17
    assert sorted(p.name for p in tmp_path.iterdir()) == ["timing.csv", "timing.json"]
    described = json.loads((tmp_path / "timing.json").read_text())
    assert described["scale"] == "quick"
    assert described["seed"] == run.TIMING_SEED
    assert len(described["commit"]) == 40


# --- the report ---------------------------------------------------------------------------------


def test_the_comparisons_are_those_of_the_protocol_in_its_order() -> None:
    assert report.PAIRS == (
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
    assert report.CUT_PAIRS == (
        ("hcbr_cut", "gbt_cut"),
        ("hcbr_cut", "lr_cut"),
        ("hcbr_cut", "nb_cut"),
    )
    assert (
        *((a, b, "auc") for a, b in report.PAIRS[:7]),
        ("hcbr_cut", "hcbr", "mcc"),
        *((a, b, "mcc") for a, b in report.CUT_PAIRS),
    ) == report.PER_DATASET


def test_the_rule_of_a_resolved_difference() -> None:
    assert (report.Z_RESOLVED, report.SMALLEST_USEFUL) == (3.0, 0.01)
    noise = np.array([0.0, 0.02] * 5)
    sigma = float(np.std(noise, ddof=1))
    d = report.difference(noise, np.full(10, 0.05))
    assert d.sigma == pytest.approx(sigma)
    assert d.sigma != pytest.approx(float(np.std(noise)))
    assert d.z == pytest.approx(0.05 / (sigma / np.sqrt(10)))
    assert (d.resolved, d.favours) == (True, 1)
    assert report.difference(noise, np.full(10, -0.05)).favours == -1
    just_below = 2.99 * sigma / np.sqrt(10)
    assert report.difference(noise, np.full(10, just_below)).favours == 0
    assert report.difference(noise, np.full(10, 3.01 * sigma / np.sqrt(10))).resolved
    # Large enough, and not three standard errors from zero.
    wide = np.array([0.0, 0.2] * 5)
    assert report.difference(wide, np.full(10, 0.05)).z == pytest.approx(1.5, abs=0.01)
    assert not report.difference(wide, np.full(10, 0.05)).resolved
    assert not report.difference(np.array([0.0, 0.0001] * 5), np.full(10, 0.009)).resolved
    assert report.difference(np.array([0.0, 0.0001] * 5), np.full(10, 0.011)).resolved
    # The standard error uses the number of decision repetitions.
    assert report.difference(noise, np.full(40, 0.05)).z == pytest.approx(2 * d.z)


def test_a_difference_that_never_moves() -> None:
    still = np.zeros(10)
    assert report.difference(still, np.full(10, 0.02)).z == np.inf
    assert report.difference(still, np.full(10, 0.02)).resolved
    assert report.difference(still, np.full(10, -0.02)).z == -np.inf
    assert not report.difference(still, np.full(10, 0.005)).resolved
    assert report.difference(still, still).z == 0.0
    assert not report.difference(still, still).resolved


def lines_of(
    scores: dict[tuple[str, str, str], dict[str, list[list[float]]]],
) -> list[dict[str, Any]]:
    """Lines whose area under the curve is given per (dataset, condition, arm, set): one list of
    fold values per seed."""
    lines = []
    for (dataset, condition, arm), sets in scores.items():
        for set_name, repetitions in sets.items():
            for seed, folds in enumerate(repetitions):
                for fold, value in enumerate(folds):
                    lines.append(
                        {
                            "dataset": dataset,
                            "condition": condition,
                            "arm": arm,
                            "set": set_name,
                            "seed": seed + (100 if set_name == "decision" else 0),
                            "fold": fold,
                            "auc": value,
                            "tp": 1,
                            "fp": 0,
                            "fn": 0,
                            "tn": 1,
                        }
                    )
    return lines


def test_a_repetition_is_the_mean_of_its_folds_in_the_order_of_the_seeds() -> None:
    lines = lines_of(
        {("d", "", "a"): {"noise": [[0.1, 0.3], [0.5, 0.7]], "decision": [[0.2, 0.2], [0.9, 0.1]]}}
    )
    seeds = {"noise": (1, 0), "decision": (100, 101)}
    found = report.values(lines, "auc", seeds)["d", "", "a"]
    assert found["noise"].tolist() == pytest.approx([0.6, 0.2])
    assert found["decision"].tolist() == pytest.approx([0.2, 0.5])
    assert report.mean(report.values(lines, "auc", seeds), ("d", "", "a")) == pytest.approx(0.35)
    assert report.values(lines, "mcc", seeds)["d", "", "a"]["noise"].tolist() == [1.0, 1.0]
    # Three folds, where a mean is not a median.
    three = lines_of({("d", "", "a"): {"noise": [[0.1, 0.2, 0.9]], "decision": [[0.0, 0.0, 0.6]]}})
    found = report.values(three, "auc", {"noise": (0,), "decision": (100,)})["d", "", "a"]
    assert found["noise"].tolist() == pytest.approx([0.4])
    assert found["decision"].tolist() == pytest.approx([0.2])


def test_the_metric_of_a_line() -> None:
    entry = {"auc": 0.75, "tp": 3, "fp": 1, "fn": 2, "tn": 4}
    assert report.metric(entry, "auc") == 0.75
    assert report.metric(entry, "mcc") == pytest.approx(methods.mcc(3, 1, 2, 4))


def test_a_comparison_is_the_first_minus_the_second_seed_by_seed() -> None:
    scores = {
        ("d", "", "a"): {"noise": np.array([0.5, 0.7, 0.6]), "decision": np.array([0.9, 0.8])},
        ("d", "", "b"): {"noise": np.array([0.4, 0.4, 0.4]), "decision": np.array([0.5, 0.6])},
    }
    d = report.compare(scores, ("d", "", "a"), ("d", "", "b"))
    assert d.mean == pytest.approx(0.3)
    assert d.sigma == pytest.approx(float(np.std([0.1, 0.3, 0.2], ddof=1)))
    assert report.compare(scores, ("d", "", "b"), ("d", "", "a")).mean == pytest.approx(-0.3)


def tabarena_scores(
    spec: report.Spec, gaps: dict[tuple[str, str], list[float]], metric: str | None = None
) -> dict[str, report.Values]:
    """Scores in which each arm sits at 0.5 on every dataset, but for the gaps given: the first
    arm of a pair is above the second by the gap of each dataset. In one metric when one is
    named, the other staying flat; in both otherwise."""
    if metric is not None:
        other = "mcc" if metric == "auc" else "auc"
        return {
            metric: tabarena_scores(spec, gaps)["auc"],
            other: tabarena_scores(spec, {})["auc"],
        }
    names = list(spec.datasets)
    jitter = np.array([0.001, -0.001] * 5)
    scores: report.Values = {}
    for n in names:
        for arm in methods.TABLE_ARMS:
            scores[n, "", arm] = {"noise": 0.5 + jitter, "decision": np.full(10, 0.5)}
    for (a, _), per_dataset in gaps.items():
        for n, gap in zip(names, per_dataset, strict=True):
            scores[n, "", a] = {"noise": 0.5 + gap + jitter * 2, "decision": np.full(10, 0.5 + gap)}
    return {"auc": scores, "mcc": scores}


def test_the_predictions_on_the_datasets_count_resolved_differences() -> None:
    spec = report.full_spec()
    assert len(spec.datasets) == 30
    unbalanced = [n for n, (rows, rare) in spec.datasets.items() if rare / rows < 0.2]
    assert len(unbalanced) == 15

    def held(gaps: dict[tuple[str, str], list[float]]) -> dict[str, tuple[bool, str]]:
        return {
            p.name: (p.held, p.found)
            for p in report.tabarena_predictions(tabarena_scores(spec, gaps), spec)
        }

    nothing = held({})
    assert nothing == {
        "T1": (False, "0 of 30"),
        "T2": (False, "0 of 30"),
        "T3": (False, "0 of 15"),
        "T4": (False, "0 of 30"),
    }
    assert held({("gbt", "hcbr"): [0.1] * 20 + [0.0] * 10})["T1"] == (True, "20 of 30")
    assert held({("gbt", "hcbr"): [0.1] * 19 + [0.005] * 11})["T1"] == (False, "19 of 30")
    assert held({("lr", "hcbr"): [0.1] * 15 + [-0.1] * 15})["T2"] == (True, "15 of 30")
    assert held({("lr", "hcbr"): [0.1] * 14 + [-0.1] * 16})["T2"] == (False, "14 of 30")
    assert held({("hcbr_raw", "hcbr"): [-0.1] * 15 + [0.1] * 15})["T4"] == (True, "15 of 30")
    assert held({("hcbr_raw", "hcbr"): [0.1] * 30})["T4"] == (False, "0 of 30")
    names = list(spec.datasets)
    eight = [0.1 if n in unbalanced[:8] else 0.0 for n in names]
    balanced_only = [0.1 if n not in unbalanced else 0.0 for n in names]
    assert held({("hcbr_cut", "hcbr"): eight})["T3"] == (True, "8 of 15")
    assert held({("hcbr_cut", "hcbr"): balanced_only})["T3"] == (False, "0 of 15")

    # Each prediction reads its own metric: T1, T2 and T4 the area, T3 the MCC.
    everything = {
        ("gbt", "hcbr"): [0.1] * 30,
        ("lr", "hcbr"): [0.1] * 30,
        ("hcbr_cut", "hcbr"): [0.1] * 30,
        ("hcbr_raw", "hcbr"): [-0.1] * 30,
    }
    for metric, expected in (("auc", ["T1", "T2", "T4"]), ("mcc", ["T3"])):
        found = report.tabarena_predictions(tabarena_scores(spec, everything, metric), spec)
        assert [p.name for p in found if p.held] == expected


def synthetic_scores(overrides: dict[tuple[str, str, str], float]) -> report.Values:
    jitter = np.array([0.001, -0.001] * 5)
    scores: report.Values = {}
    for family in synthetic.FAMILIES:
        for condition in synthetic.conditions(family):
            for arm in run.synthetic_arms(family):
                value = overrides.get((family, condition, arm), 0.5)
                scores[family, condition, arm] = {
                    "noise": value + jitter,
                    "decision": np.full(10, value),
                }
    return scores


BORNE_OUT = {
    **{
        ("xor", e, arm): 0.0
        for e in ("encoding=set", "encoding=table")
        for arm in ("hcbr", "nb", "lr")
    },
    **{("xor", e, "gbt"): 0.95 for e in ("encoding=set", "encoding=table")},
    **{("cut", f"t={t},encoding=set", "hcbr"): 0.3 for t in (-3, 3)},
    **{("cut", f"t={t},encoding=set", "hcbr_cut"): 0.6 for t in (-3, 3)},
    **{("cut", f"t={t},encoding=table", "hcbr"): 0.7 for t in (-3, 3)},
    ("copies", "kind=noise,copies=100", "hcbr"): 0.4,
    ("order", "order=negatives_first", "hcbr"): 0.4,
    ("order", "order=positives_first", "hcbr"): 0.4,
    ("label_noise", "flipped=0.3", "hcbr_0"): 0.6,
}


def test_the_predictions_on_the_made_up_problems() -> None:
    def held(overrides: dict[tuple[str, str, str], float]) -> dict[str, bool]:
        return {p.name: p.held for p in report.synthetic_predictions(synthetic_scores(overrides))}

    assert held(BORNE_OUT) == dict.fromkeys(("S1", "S2", "S3", "S4", "S5", "S6"), True)
    assert held({}) == dict.fromkeys(("S1", "S2", "S3", "S4", "S5", "S6"), False)
    breaks = {
        "S1": [
            {("xor", "encoding=table", "nb"): 0.11},
            {("xor", "encoding=set", "gbt"): 0.9},
            {("xor", "encoding=set", "lr"): -0.11},
        ],
        "S2": [
            {("cut", "t=3,encoding=set", "hcbr_cut"): 0.3},
            {("cut", "t=-3,encoding=set", "hcbr_cut"): 0.2},
        ],
        "S3": [
            {("cut", "t=-3,encoding=table", "hcbr"): 0.3},
            {("cut", "t=3,encoding=table", "hcbr"): 0.305},
        ],
        "S4": [
            {("copies", "kind=noise,copies=100", "hcbr"): 0.46},
            {("copies", "kind=noise,copies=100", "lr"): 0.52},
            {("copies", "kind=noise,copies=100", "hcbr"): 0.6},
        ],
        "S5": [
            {("order", "order=positives_first", "hcbr"): 0.46},
            {("order", "order=negatives_first", "hcbr"): 0.5},
        ],
        "S6": [
            {("label_noise", "flipped=0.3", "hcbr_0"): 0.5},
            {("label_noise", "flipped=0.3", "hcbr_0"): 0.4},
        ],
    }
    for name, cases in breaks.items():
        for change in cases:
            found = held({**BORNE_OUT, **change})
            assert found == {**dict.fromkeys(found, True), name: False}, (name, change)


def test_the_copies_prediction_reads_the_largest_block_against_none() -> None:
    wrong_end = {
        **BORNE_OUT,
        ("copies", "kind=noise,copies=100", "hcbr"): 0.5,
        ("copies", "kind=noise,copies=20", "hcbr"): 0.3,
    }
    assert not {p.name: p.held for p in report.synthetic_predictions(synthetic_scores(wrong_end))}[
        "S4"
    ]
    signal = {
        **BORNE_OUT,
        ("copies", "kind=noise,copies=100", "hcbr"): 0.5,
        ("copies", "kind=signal,copies=100", "hcbr"): 0.3,
    }
    assert not {p.name: p.held for p in report.synthetic_predictions(synthetic_scores(signal))}[
        "S4"
    ]


def change(lines: list[dict[str, Any]], index: int, **fields: Any) -> list[dict[str, Any]]:
    changed = [dict(entry) for entry in lines]
    changed[index].update(fields)
    return changed


def test_lines_that_are_not_the_run_are_refused(quick_results: Path) -> None:
    spec = report.quick_spec()
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    made_up = report.read(quick_results / "synthetic.csv.xz")
    first = tabarena[0]
    cases = [
        tabarena[1:],
        [*tabarena, dict(first)],
        change(tabarena, 0, arm="nope"),
        change(tabarena, 0, tp=first["tp"] + 1),
        change(tabarena, 0, tp=first["tp"] + 1, tn=first["tn"] - 1),
        change(tabarena, 0, scale="full"),
        change(tabarena, 0, auc=float("nan")),
        change(tabarena, 0, seed=1),
        change(tabarena, 0, n_train=first["n_train"] - 1),
        [
            dict(e, n_train=e["n_train"] - 1)
            if (e["seed"], e["fold"], e["dataset"])
            == (first["seed"], first["fold"], first["dataset"])
            else e
            for e in tabarena
        ],
    ]
    for lines in cases:
        with pytest.raises(report.ReportError):
            report.check_tabarena(lines, spec)
    for lines in (
        made_up[1:],
        change(made_up, 0, n_test=made_up[0]["n_test"] + 1, tn=made_up[0]["tn"] + 1),
        change(made_up, 0, condition="t=9"),
        change(made_up, 5, arm="rf"),
    ):
        with pytest.raises(report.ReportError):
            report.check_synthetic(lines, spec)
    with pytest.raises(report.ReportError):
        report.check_tabarena(made_up, spec)


def test_folds_that_do_not_hold_the_dataset_are_refused(quick_results: Path) -> None:
    spec = report.quick_spec()
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    target = (tabarena[0]["dataset"], tabarena[0]["set"], tabarena[0]["seed"])
    moved = []
    for e in tabarena:
        same = (e["dataset"], e["set"], e["seed"]) == target
        if same and e["fold"] == 0 and e["tn"] > 0:
            moved.append(dict(e, tp=e["tp"] + 1, tn=e["tn"] - 1))
        else:
            moved.append(e)
    with pytest.raises(report.ReportError, match=r"class 1|same cases|a fold of"):
        report.check_tabarena(moved, spec)


def test_folds_that_are_not_a_third_of_each_class_are_refused(quick_results: Path) -> None:
    spec = report.quick_spec()
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    target = (tabarena[0]["dataset"], tabarena[0]["set"], tabarena[0]["seed"])
    uneven = []
    for e in tabarena:
        step = {0: 1, 1: -1}.get(e["fold"], 0)
        if (e["dataset"], e["set"], e["seed"]) == target and step:
            e = dict(e, tn=e["tn"] + step, n_test=e["n_test"] + step, n_train=e["n_train"] - step)
        uneven.append(e)
    with pytest.raises(report.ReportError, match="a fold of 61 rows of a class of 180"):
        report.check_tabarena(uneven, spec)


def test_an_area_that_is_not_one_is_refused(quick_results: Path) -> None:
    spec = report.quick_spec()
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    for area in (7.5, -0.1, float("nan")):
        with pytest.raises(report.ReportError, match="between 0 and 1"):
            report.check_tabarena(change(tabarena, 3, auc=area), spec)


def test_conditions_that_do_not_answer_one_sample_are_refused(quick_results: Path) -> None:
    spec = report.quick_spec()
    made_up = report.read(quick_results / "synthetic.csv.xz")
    first = next(e for e in made_up if e["dataset"] == "copies" and e["tn"] > 0)
    target = (first["condition"], first["set"], first["seed"])
    other = [
        dict(e, tp=e["tp"] + 1, tn=e["tn"] - 1)
        if e["dataset"] == "copies" and (e["condition"], e["set"], e["seed"]) == target and e["tn"]
        else e
        for e in made_up
    ]
    with pytest.raises(report.ReportError, match=r"conditions of one sample|same cases"):
        report.check_synthetic(other, spec)
    report.check_synthetic(made_up, spec)

    # The two encodings of one rule of `cut` answer the same labels; two rules do not.
    one = next(
        e for e in made_up if e["dataset"] == "cut" and "table" in e["condition"] and e["tn"]
    )
    target = (one["condition"], one["set"], one["seed"])
    encoding = [
        dict(e, tp=e["tp"] + 1, **({"tn": e["tn"] - 1} if e["tn"] else {"fp": e["fp"] - 1}))
        if e["dataset"] == "cut" and (e["condition"], e["set"], e["seed"]) == target
        else e
        for e in made_up
    ]
    with pytest.raises(report.ReportError, match="conditions of one sample"):
        report.check_synthetic(encoding, spec)
    positives = {
        e["condition"]: e["tp"] + e["fn"]
        for e in made_up
        if e["dataset"] == "cut" and (e["set"], e["seed"]) == (one["set"], one["seed"])
    }
    assert len(set(positives.values())) == 5


def test_a_description_that_is_not_of_this_run_is_refused(
    quick_results: Path, tmp_path: Path
) -> None:
    for name in ("tabarena.csv.xz", "synthetic.csv.xz", "partition.json", "run.json"):
        (tmp_path / name).write_bytes((quick_results / name).read_bytes())
    spec = report.quick_spec()
    report.report(tmp_path, spec)
    described = json.loads((quick_results / "run.json").read_text())
    others = {
        "seeds": {"noise": [1, 2], "decision": [3, 4]},
        "synthetic_seeds": {"noise": [1, 2], "decision": [3, 4]},
        "table_arms": described["table_arms"][:-1],
        "set_arms": [*described["set_arms"], "rf"],
        "datasets": ["quick_b", "quick_a"],
        "families": described["families"][::-1],
        "n_splits": 5,
    }
    for field, value in others.items():
        (tmp_path / "run.json").write_text(json.dumps({**described, field: value}))
        with pytest.raises(report.ReportError, match=f"other {field}"):
            report.report(tmp_path, spec)
    (tmp_path / "run.json").write_text(json.dumps(described))
    partition = json.loads((quick_results / "partition.json").read_text())
    (tmp_path / "partition.json").write_text(json.dumps({"quick_a": partition["quick_a"]}))
    with pytest.raises(report.ReportError, match="partitions"):
        report.report(tmp_path, spec)
    (tmp_path / "partition.json").write_text(json.dumps(partition))
    (tmp_path / "timing.csv").write_text(
        "dataset,n_train,n_test,arm,seconds\nquick_a,160,80,hcbr,0.001\n"
    )
    with pytest.raises(report.ReportError, match="without the commit"):
        report.report(tmp_path, spec)
    assert run.main(["--quick", "--timing", "--output", str(tmp_path)]) == 0
    assert "## Seconds" in report.report(tmp_path, spec)
    timed = json.loads((tmp_path / "timing.json").read_text())
    (tmp_path / "timing.json").write_text(json.dumps({**timed, "commit": "0" * 40}))
    with pytest.raises(report.ReportError, match="commit of the run"):
        report.report(tmp_path, spec)
    (tmp_path / "timing.json").write_text(json.dumps({**timed, "scale": "full"}))
    with pytest.raises(report.ReportError, match="commit of the run"):
        report.report(tmp_path, spec)
    (tmp_path / "timing.json").write_text(json.dumps(timed))
    (tmp_path / "timing.csv").write_text(
        "dataset,n_train,n_test,arm,seconds\nquick_a,160,80,hcbr,0.001\n"
    )
    with pytest.raises(report.ReportError, match="seconds are not those"):
        report.report(tmp_path, spec)


def test_the_full_description_must_be_of_the_list_of_datasets_of_this_tree() -> None:
    spec = report.full_spec()
    described = {
        "scale": "full",
        "uncommitted_changes": False,
        "datasets": list(spec.datasets),
        "families": list(synthetic.FAMILIES),
        "table_arms": list(methods.TABLE_ARMS),
        "set_arms": list(methods.SET_ARMS),
        "n_splits": 3,
        "seeds": {k: list(v) for k, v in run.SEEDS.items()},
        "synthetic_seeds": {k: list(v) for k, v in run.SYNTHETIC_SEEDS.items()},
    }
    with pytest.raises(report.ReportError, match="other datasets_list_sha256"):
        report.check_run({**described, "datasets_list_sha256": "0" * 64}, spec)
    import hashlib

    listed = hashlib.sha256(stress_data.MANIFEST.read_bytes()).hexdigest()
    report.check_run({**described, "datasets_list_sha256": listed}, spec)


def test_the_rule_of_a_misplaced_cut() -> None:
    assert (report.MISPLACED_RATIO, report.MISPLACED_APART) == (1.5, 0.01)
    assert (report.ONE_CLASS_SHARE, report.ONE_CLASS_EXPECTED) == (0.1, 5)
    cut = report.Cut
    assert not cut(0.20, 0.20, 0, 0, 30).misplaced
    assert not cut(0.20, 0.30, 2, 2, 30).misplaced  # exactly 1.5 times, and 2 of 30 folds
    assert cut(0.20, 0.31, 0, 0, 30).misplaced
    assert cut(0.31, 0.20, 0, 0, 30).misplaced
    assert cut(0.09, 0.71, 0, 0, 30).misplaced
    # The shares below the cut count as those above: 0.70 -> 0.95 leaves a sixth of the rows.
    assert cut(0.70, 0.95, 0, 0, 30).misplaced
    assert cut(0.927, 1.0, 0, 0, 30).misplaced
    assert not cut(0.70, 0.75, 0, 0, 30).misplaced
    # Two small shares are not apart, whatever their ratio.
    assert not cut(0.0033, 0.0, 30, 0, 30).misplaced
    assert not cut(0.004, 0.014, 0, 0, 30).misplaced
    assert cut(0.004, 0.0141, 0, 0, 30).misplaced
    assert not cut(0.0, 0.0, 30, 0, 30).misplaced
    # One class only: the folds where the cut promised both count, the others do not.
    assert cut(0.20, 0.20, 3, 3, 30).misplaced
    assert not cut(0.20, 0.20, 3, 2, 30).misplaced
    assert not cut(0.20, 0.20, 30, 2, 30).misplaced

    def fold(above: int, share: float, n_test: int = 100) -> dict[str, Any]:
        return {"tp": above, "fp": 0, "n_test": n_test, "choice": f"cut=0.0,inner_share={share}"}

    assert report._unexpected(fold(0, 0.05))  # 5 rows were promised above, none is
    assert not report._unexpected(fold(0, 0.049))
    assert not report._unexpected(fold(1, 0.5))
    assert report._unexpected(fold(100, 0.95))  # 5 rows were promised below, none is
    assert not report._unexpected(fold(100, 0.951))
    assert not report._unexpected(fold(99, 0.5))
    assert not report._unexpected(fold(0, 0.0033, 400))
    lines = [
        {**fold(0, 0.5), "set": "decision", "arm": "nb_cut", "dataset": "d", "condition": ""},
        {**fold(0, 0.01), "set": "decision", "arm": "nb_cut", "dataset": "d", "condition": ""},
        {**fold(40, 0.5), "set": "decision", "arm": "nb_cut", "dataset": "d", "condition": ""},
        {**fold(0, 0.5), "set": "noise", "arm": "nb_cut", "dataset": "d", "condition": ""},
        {**fold(0, 0.5), "set": "decision", "arm": "nb", "dataset": "d", "condition": ""},
    ]
    found = report.cuts(lines)
    assert list(found) == [("d", "", "nb_cut")]
    assert found["d", "", "nb_cut"] == cut(pytest.approx(1.01 / 3), pytest.approx(0.4 / 3), 2, 1, 3)


def test_the_datasets_where_two_arms_are_the_same_are_named() -> None:
    def entry(dataset: str, arm: str, fold: int, tp: int) -> dict[str, Any]:
        return {
            "dataset": dataset,
            "set": "noise",
            "seed": 1,
            "fold": fold,
            "arm": arm,
            "tp": tp,
            "fp": 0,
            "fn": 0,
            "tn": 1,
            "auc": 0.5,
        }

    lines = [
        *(entry("same", arm, fold, 2) for arm in ("a", "b", "c") for fold in (0, 1)),
        *(entry("differs", "a", fold, 2) for fold in (0, 1)),
        entry("differs", "b", 0, 2),
        entry("differs", "b", 1, 3),
    ]
    assert report.same_answers(lines, "a", "b") == ["same"]
    lines[0]["auc"] = 0.6
    assert report.same_answers(lines, "a", "b") == []


def test_a_report_needs_a_run_of_its_scale_from_a_clean_commit(
    quick_results: Path, tmp_path: Path
) -> None:
    with pytest.raises(report.ReportError, match="scale"):
        report.report(quick_results, report.full_spec())
    for name in ("tabarena.csv.xz", "synthetic.csv.xz", "partition.json"):
        (tmp_path / name).write_bytes((quick_results / name).read_bytes())
    described = json.loads((quick_results / "run.json").read_text())
    for state in (True, None, "false"):
        (tmp_path / "run.json").write_text(
            json.dumps({**described, "scale": "full", "uncommitted_changes": state})
        )
        with pytest.raises(report.ReportError, match="clean commit"):
            report.report(tmp_path, report.full_spec())


def test_the_report_holds_the_numbers_of_the_lines(quick_results: Path) -> None:
    spec = report.quick_spec()
    text = report.report(quick_results, spec)
    tabarena = report.read(quick_results / "tabarena.csv.xz")
    auc = report.values(tabarena, "auc", spec.seeds)
    mcc = report.values(tabarena, "mcc", spec.seeds)
    names = list(spec.datasets)
    for metric_values in (auc, mcc):
        row = (
            "| quick_a | "
            + " | ".join(
                f"{report.mean(metric_values, ('quick_a', '', arm)):.4f}"
                for arm in methods.TABLE_ARMS
            )
            + " |"
        )
        assert row in text

    def section(heading: str) -> str:
        assert text.count(f"### {heading}\n") == 1, heading
        return text.split(f"### {heading}\n")[1].split("\n##")[0]

    # Dataset by dataset: each table in the metric of its heading.
    by_name = {"auc": auc, "mcc": mcc}
    assert len(report.PER_DATASET) == 11
    for a, b, m in report.PER_DATASET:
        d = report.compare(by_name[m], ("quick_a", "", a), ("quick_a", "", b))
        block = section(f"`{a}` - `{b}` on each dataset, {m.upper()}")
        assert f"| quick_a | {d.mean:+.4f} | {d.sigma:.4f} | " in block, (a, b, m)
    wrong = report.compare(mcc, ("quick_a", "", "hcbr"), ("quick_a", "", "gbt"))
    assert f"| quick_a | {wrong.mean:+.4f} |" not in section("`hcbr` - `gbt` on each dataset, AUC")

    # The comparisons between arms with a cut are made in MCC, and not in AUC.
    for a, b in report.CUT_PAIRS:
        assert f"| `{a}` - `{b}` | " in section("Comparisons, MCC")
        assert f"`{a}` - `{b}`" not in section("Comparisons, AUC")
    assert "like with like" in section("Comparisons, MCC")
    for a, b in report.PAIRS:
        assert f"| `{a}` - `{b}` | " in section("Comparisons, AUC")
        assert f"| `{a}` - `{b}` | " in section("Comparisons, MCC")

    # Ranks: in AUC among the arms without a cut, in MCC among all.
    arms = section("Every arm, over the datasets")
    plain = [arm for arm in methods.TABLE_ARMS if arm not in methods.CUT_ARMS]
    ranks = report._ranks(auc, names, plain)
    means = [report.mean(auc, (n, "", "gbt")) for n in names]
    assert (
        f"| `gbt` | {np.mean(means):.4f} | {np.median(means):.4f} | {ranks[plain.index('gbt')]:.2f} | "
        in arms
    )
    assert f"| `gbt_cut` | {np.mean(means):.4f} | {np.median(means):.4f} | as `gbt` | " in arms
    all_ranks = report._ranks(mcc, names, methods.TABLE_ARMS)
    assert arms.count(f" | {all_ranks[methods.TABLE_ARMS.index('nb_cut')]:.2f} |\n") >= 1

    # The arms that are one and the same on a dataset are named.
    for other in ("hcbr_raw", "hcbr_b64", "hcbr_b4"):
        same = report.same_answers(tabarena, "hcbr", other)
        assert (
            f"- `hcbr` and `{other}` gave the same answers and scores on every fold of "
            f"{len(same)} datasets: {', '.join(same) or 'none'}." in text
        )

    # The share of the cases each arm answers class 1.
    share = np.mean(
        [
            (e["tp"] + e["fp"]) / e["n_test"]
            for e in tabarena
            if (e["dataset"], e["arm"], e["set"]) == ("quick_b", "nb_cut", "decision")
        ]
    )
    answered = section("Share of the cases answered class 1")
    row = next(line for line in answered.splitlines() if line.startswith("| quick_b |"))
    assert row.split(" | ")[1] == "0.250"
    assert row.split(" | ")[5] == f"{share:.3f}"
    assert (
        "`hcbr` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |" in answered
    )
    made_up = report.read(quick_results / "synthetic.csv.xz")
    made_up_penalties = section("Penalties `lr` chose on the made-up problems")
    chosen = Counter(
        e["choice"]
        for e in made_up
        if (e["dataset"], e["arm"], e["set"]) == ("xor", "lr", "decision")
    )
    listed = ", ".join(f"{k} ({v})" for k, v in sorted(chosen.items(), key=lambda t: -t[1]))
    assert f"- `xor`: {listed}\n" in made_up_penalties + "\n"
    assert sum(chosen.values()) == 2 * 2  # two conditions, the two decision samples

    # Where the cuts fell: training rows above the cut, rows answered class 1, one-class folds.
    folds = [
        e
        for e in tabarena
        if (e["dataset"], e["arm"], e["set"]) == ("quick_b", "nb_cut", "decision")
    ]
    test_share = [(e["tp"] + e["fp"]) / e["n_test"] for e in folds]
    cell = (
        f"{np.mean([report.inner_share(e) for e in folds]):.3f} / {np.mean(test_share):.3f} / "
        f"{sum(a in (0.0, 1.0) for a in test_share)} of 6"
    )
    cuts = section("Where the cuts fell")
    row = next(line for line in cuts.splitlines() if line.startswith("| quick_b |"))
    assert row.split(" | ")[2] == cell
    assert "| `hcbr_cut` | `nb_cut` | `lr_cut` | `gbt_cut` |" in cuts
    assert "| cut, t=3,encoding=set | " in section("Where the cuts fell on the made-up problems")
    others = [
        e
        for e in tabarena
        if e["dataset"] == "quick_b" and e["set"] == "decision" and e["arm"] != "nb_cut"
    ]
    one_class = [dict(e, tp=0, fp=0, fn=e["tp"] + e["fn"], tn=e["fp"] + e["tn"]) for e in folds[:2]]
    found = report.cuts([*others, *one_class, *folds[2:]])
    table = report._cut_table(found, [("quick_b", "")])
    expected = 2 + sum(a in (0.0, 1.0) for a in test_share[2:])
    assert table[2].split(" | ")[2].endswith(f" / {expected} of 6 **misplaced**")
    assert found["quick_b", "", "nb_cut"].one_class == expected
    assert set(found) == {("quick_b", "", arm) for arm in methods.CUT_ARMS}

    # The comparisons between arms with a cut, again without the datasets of a misplaced cut.
    where = report.cuts(tabarena)
    kept = [
        n
        for n in names
        if not (where[n, "", "hcbr_cut"].misplaced or where[n, "", "nb_cut"].misplaced)
    ]
    ds = [report.compare(mcc, (n, "", "hcbr_cut"), (n, "", "nb_cut")) for n in kept]
    counts = [sum(x.favours == sign for x in ds) for sign in (1, -1, 0)]
    numbers = (
        f"{np.mean([x.mean for x in ds]):+.4f} | {np.median([x.mean for x in ds]):+.4f}"
        if ds
        else "- | -"
    )
    again = section("Comparisons, MCC").split("is misplaced")[1]
    assert (
        f"| `hcbr_cut` - `nb_cut` | {len(kept)} | {counts[0]} | {counts[1]} | {counts[2]} | {numbers} |"
        in again
    )

    # The penalties chosen, dataset by dataset.
    chosen = Counter(
        e["choice"].removeprefix("alpha=")
        for e in tabarena
        if (e["dataset"], e["arm"], e["set"]) == ("quick_a", "lr_raw", "decision")
    )
    listed = ", ".join(f"{k} ({v})" for k, v in sorted(chosen.items(), key=lambda t: (-t[1], t[0])))
    row = next(
        line
        for line in section("Penalties chosen on each dataset").splitlines()
        if line.startswith("| quick_a |")
    )
    assert row.split(" | ")[2].rstrip(" |") == listed
    ds = [report.compare(mcc, (n, "", "hcbr_cut"), (n, "", "hcbr")) for n in names]
    counts = [sum(x.favours == s for x in ds) for s in (1, -1, 0)]
    line = f"| `hcbr_cut` - `hcbr` | {counts[0]} | {counts[1]} | {counts[2]} | {np.mean([x.mean for x in ds]):+.4f} | {np.median([x.mean for x in ds]):+.4f} |"
    assert line in text.split("### Comparisons, MCC")[1].split("###")[0]
    means = [report.mean(auc, (n, "", "rf")) for n in names]
    assert f"| `rf` | {np.mean(means):.4f} | {np.median(means):.4f} | " in text
    made_up = report.read(quick_results / "synthetic.csv.xz")
    scores = report.values(made_up, "mcc", spec.synthetic_seeds)
    cell = f"{report.mean(scores, ('xor', 'encoding=set', 'gbt')):.4f} |"
    block = text.split("### `xor`, MCC")[1].split("###")[0]
    assert "| encoding=set | " in block
    assert cell in block


def test_the_ranks_go_from_the_best_arm() -> None:
    scores: report.Values = {
        ("d1", "", "a"): {"decision": np.array([0.9])},
        ("d1", "", "b"): {"decision": np.array([0.5])},
        ("d1", "", "c"): {"decision": np.array([0.5])},
        ("d2", "", "a"): {"decision": np.array([0.1])},
        ("d2", "", "b"): {"decision": np.array([0.8])},
        ("d2", "", "c"): {"decision": np.array([0.3])},
    }
    assert report._ranks(scores, ["d1", "d2"], ["a", "b", "c"]).tolist() == [2.0, 1.75, 2.25]


# --- the list of datasets -----------------------------------------------------------------------


def test_the_list_is_the_binary_datasets_of_the_suite() -> None:
    manifest = stress_data.read_manifest()
    assert len(manifest) == 30
    assert len({entry["openml_id"] for entry in manifest.values()}) == 30
    rows = [entry["rows"] for entry in manifest.values()]
    assert rows == sorted(rows)
    assert sum(rows) == 724703
    for entry in manifest.values():
        assert 0 < entry["minority"] <= entry["rows"] / 2
        assert entry["licence"]


def entry_of(frame: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
    return {
        "openml_id": 1,
        "version": 2,
        "target": target.name,
        "rows": len(frame),
        "columns": frame.shape[1] + 1,
        "minority": int(target.value_counts().min()),
        "missing_cells": int(frame.isna().sum().sum()),
    }


def test_class_1_is_the_rarer_class_or_the_last_when_tied() -> None:
    assert stress_data.positive_label(pd.Series(["no", "yes", "no"])) == "yes"
    assert stress_data.positive_label(pd.Series(["no", "yes", "yes"])) == "no"
    assert stress_data.positive_label(pd.Series(["no", "yes"])) == "yes"
    assert stress_data.positive_label(pd.Series([1, -1, 1, -1])) == 1
    with pytest.raises(stress_data.DataError, match="two classes"):
        stress_data.positive_label(pd.Series(["a", "b", "c"]))


def test_a_table_that_is_not_the_one_listed_is_refused() -> None:
    frame = pd.DataFrame(
        {"x": [1.0, np.nan, 3.0, 4.0], "k": ["a", "b", "a", "b"]}, index=[5, 6, 7, 8]
    )
    target = pd.Series(["n", "y", "n", "n"], name="t", index=[5, 6, 7, 8])
    entry = entry_of(frame, target)
    built = stress_data.build("d", entry, frame, target)
    assert built.labels.tolist() == [0, 1, 0, 0]
    assert built.labels.dtype == np.int8
    assert built.frame.index.tolist() == [0, 1, 2, 3]
    for key, value in (
        ("target", "u"),
        ("rows", 5),
        ("columns", 4),
        ("minority", 2),
        ("missing_cells", 0),
    ):
        with pytest.raises(stress_data.DataError):
            stress_data.build("d", {**entry, key: value}, frame, target)
    with pytest.raises(stress_data.DataError, match="missing values"):
        stress_data.build(
            "d", entry, frame, pd.Series(["n", None, "n", "y"], name="t", index=frame.index)
        )


def test_a_dataset_is_downloaded_once_and_must_be_the_version_listed(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    target = pd.Series(["a", "b", "b"], name="t")
    manifest = {"d": entry_of(frame, target)}
    calls = []

    def download(
        entry: dict[str, Any], cache_dir: Path
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        calls.append(entry["openml_id"])
        return frame, target, {"name": "d", "version": "2"}

    first = stress_data.load("d", cache_dir=tmp_path, manifest=manifest, download=download)
    again = stress_data.load("d", cache_dir=tmp_path, manifest=manifest, download=download)
    assert calls == [1]
    assert first.frame.equals(again.frame)
    assert again.labels.tolist() == [1, 0, 0]
    with pytest.raises(stress_data.DataError, match="unknown dataset"):
        stress_data.load("e", cache_dir=tmp_path, manifest=manifest, download=download)
    for details in ({"name": "d", "version": "3"}, {"name": "other", "version": "2"}):
        with pytest.raises(stress_data.DataError, match="expected"):
            stress_data.load(
                "d",
                cache_dir=tmp_path / "x",
                manifest=manifest,
                download=lambda *_, d=details: (frame, target, d),
            )
    assert not (tmp_path / "x" / "checked").exists()
    with pytest.raises(stress_data.DataError, match="missing cells"):
        stress_data.load(
            "d",
            cache_dir=tmp_path,
            manifest={"d": {**manifest["d"], "missing_cells": 1}},
            download=download,
        )


def test_a_list_without_a_field_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "datasets.toml"
    path.write_text(
        '[datasets.d]\nopenml_id = 1\nversion = 1\ntarget = "t"\nrows = 2\ncolumns = 2\nminority = 1\n'
    )
    with pytest.raises(stress_data.DataError, match="missing_cells"):
        stress_data.read_manifest(path)
    path.write_text("[suite]\nname = 'x'\n")
    with pytest.raises(stress_data.DataError, match="no dataset"):
        stress_data.read_manifest(path)
