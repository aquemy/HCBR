"""The order-ladder study of ``experiments/order_ladder``. No dataset is downloaded."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

pytest.importorskip("lightgbm")
pytest.importorskip("catboost")

from hcbr import FeatureSetEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "stress"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "order_ladder"))

import ladder_kernel as kernel
import ladder_methods as methods
import ladder_run as run
import stress_methods
import stress_report
import stress_run
import stress_synthetic


def phi(profile: str, rho: Fraction, k: int) -> Fraction:
    """The profile as its definition writes it, in exact arithmetic."""
    order = kernel.ORDERS[profile]
    top = k if order is None else min(order, k)
    if rho == 0:
        return Fraction(k)
    return sum((rho ** (d - 1) * math.comb(k, d) for d in range(1, top + 1)), Fraction(0))


def log_of(value: Fraction) -> float:
    return math.log(value.numerator) - math.log(value.denominator)


# The profiles


@pytest.mark.parametrize("profile", list(kernel.ORDERS))
@pytest.mark.parametrize("rho", [0.0, 1e-5, 0.03, 1.0, 100.0])
def test_a_profile_is_its_definition(profile: str, rho: float) -> None:
    got = kernel.log_profile(kernel.ORDERS[profile], rho, 60)
    assert got[0] == -np.inf
    exact = Fraction(rho).limit_denominator(10**6)
    want = [log_of(phi(profile, exact, k)) for k in range(1, 61)]
    np.testing.assert_allclose(got[1:], want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("profile", list(kernel.ORDERS))
def test_every_profile_is_the_first_one_at_rho_zero(profile: str) -> None:
    np.testing.assert_allclose(
        kernel.log_profile(kernel.ORDERS[profile], 0.0, 40)[1:], np.log(np.arange(1, 41))
    )


def test_the_number_of_shared_sets_of_cells_is_a_binomial() -> None:
    rng = np.random.default_rng(0)
    a, b = set(rng.choice(30, 12, replace=False)), set(rng.choice(30, 14, replace=False))
    shared = len(a & b)
    for d in (1, 2, 3):
        subsets = sum(1 for s in _subsets(sorted(a), d) if set(s) <= b)
        assert subsets == math.comb(shared, d)
    # every order at once, each counted rho times the one below
    rho = Fraction(1, 3)
    assert phi("kvA", rho, shared) == ((1 + rho) ** shared - 1) / rho


def _subsets(items: list[int], d: int) -> list[tuple[int, ...]]:
    return list(combinations(items, d))


def test_the_settings_go_from_the_simplest() -> None:
    settings = kernel.settings()
    assert [s.profile for s in settings[:2]] == ["kv1", "kv2"]
    for profile in ("kv2", "kv3", "kvA"):
        values = [s.value for s in settings if s.profile == profile]
        assert values == sorted(values) == list(kernel.RHOS)
        assert values[0] == 0.0
    assert [s.value for s in settings if s.profile == "knn"] == list(kernel.NEIGHBOURS)


# The votes


def exact_scores(
    level: np.ndarray, classes: np.ndarray, settings: list[kernel.Setting], skip: np.ndarray | None
) -> np.ndarray:
    result = np.empty((level.shape[0], len(settings)))
    for r in range(level.shape[0]):
        keep = np.ones(level.shape[1], dtype=bool)
        if skip is not None:
            keep[skip[r]] = False
        levels, of = level[r][keep], classes[keep]
        for j, setting in enumerate(settings):
            if setting.profile == "knn":
                k = min(int(setting.value), len(levels))
                last = np.sort(levels)[::-1][k - 1]
                above, here = levels > last, levels == last
                part = (k - above.sum()) / here.sum()
                result[r, j] = (of[above].sum() + part * of[here].sum()) / k
                continue
            rho = Fraction(setting.value).limit_denominator(10**6)
            votes = [Fraction(0), Fraction(0)]
            for k, c in zip(levels.tolist(), of.tolist(), strict=True):
                votes[c] += phi(setting.profile, rho, k)
            logs = [
                log_of(v) if v else kernel.EMPTY + math.log(int((of == c).sum()) + 1)
                for c, v in enumerate(votes)
            ]
            result[r, j] = logs[1] - logs[0]
    return result


@pytest.mark.parametrize("top", [2, 30, 400])
@pytest.mark.parametrize("skipping", [False, True])
def test_the_scores_are_the_votes_in_exact_arithmetic(top: int, skipping: bool) -> None:
    rng = np.random.default_rng([top, skipping])
    settings = kernel.settings()
    for _ in range(6):
        n, rows = int(rng.integers(3, 30)), int(rng.integers(1, 5))
        level = rng.integers(0, top + 1, size=(rows, n))
        classes = rng.integers(0, 2, size=n).astype(np.int8)
        skip = rng.integers(0, n, size=rows) if skipping else None
        got = kernel.scores(level, classes, kernel.Profiles(settings), skip)
        want = exact_scores(level, classes, settings, skip)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


def test_the_scores_do_not_overflow_where_the_weights_do() -> None:
    rng = np.random.default_rng(3)
    level = rng.integers(20_000, 30_000, size=(4, 50))
    classes = rng.integers(0, 2, size=50).astype(np.int8)
    setting = kernel.Setting("kvA", "rho=100.0", 100.0)
    got = kernel.scores(level, classes, kernel.Profiles([setting]))[:, 0]
    weight = level * math.log(101.0)  # (1 + rho)^k, the -1 and the division by rho cancel or vanish
    want = logsumexp(weight, b=classes == 1, axis=1) - logsumexp(weight, b=classes == 0, axis=1)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_a_class_without_a_stored_case_votes_nothing_where_the_weights_overflow() -> None:
    rng = np.random.default_rng(31)
    level = rng.integers(1_000, 3_000, size=(3, 20))
    classes = np.ones(20, dtype=np.int8)
    classes[4] = 0  # the one stored case of class 0, not counted for any of the cases
    setting = kernel.Setting("kvA", "rho=100.0", 100.0)
    skip = np.full(3, 4)
    got = kernel.scores(level, classes, kernel.Profiles([setting]), skip)[:, 0]
    weight = np.delete(level, 4, axis=1) * math.log(101.0)
    want = logsumexp(weight, axis=1) - math.log(100.0) - kernel.EMPTY - math.log(0 + 1)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_a_case_that_shares_nothing_gets_the_odds_of_the_classes() -> None:
    classes = np.array([1, 1, 1, 0], dtype=np.int8)
    level = np.zeros((1, 4), dtype=np.int64)
    got = kernel.scores(level, classes, kernel.Profiles(kernel.settings()))
    votes = [j for j, s in enumerate(kernel.settings()) if s.profile != "knn"]
    np.testing.assert_allclose(got[0, votes], math.log(4 / 2))


def test_a_class_that_shares_nothing_loses_to_any_class_that_shares() -> None:
    classes = np.array([1, 0, 0], dtype=np.int8)
    level = np.array([[1, 0, 0], [3, 0, 0]], dtype=np.int64)
    got = kernel.scores(level, classes, kernel.Profiles([kernel.Setting("kvA", "", 1.0)]))[:, 0]
    assert got[1] > got[0] > 500


def test_answering_without_a_stored_case_is_answering_with_it_removed() -> None:
    rng = np.random.default_rng(4)
    level = rng.integers(0, 12, size=(5, 9))
    classes = rng.integers(0, 2, size=9).astype(np.int8)
    profiles = kernel.Profiles(kernel.settings())
    skip = np.array([0, 3, 8, 3, 5])
    got = kernel.scores(level, classes, profiles, skip)
    for r in range(5):
        keep = np.arange(9) != skip[r]
        want = kernel.scores(level[r : r + 1, keep], classes[keep], profiles)
        np.testing.assert_allclose(got[r], want[0], rtol=1e-12, atol=1e-12)


# The cells of a table


def naive_table_levels(
    query: np.ndarray, memory: np.ndarray, ordered: np.ndarray, weights: np.ndarray
) -> dict[str, np.ndarray]:
    result = {f: np.zeros((len(query), len(memory)), dtype=np.int64) for f in kernel.FAMILIES}
    for r, mine in enumerate(query):
        for i, theirs in enumerate(memory):
            for j, (a, b) in enumerate(zip(mine.tolist(), theirs.tolist(), strict=True)):
                if a < 0 or b < 0:
                    continue
                cells = kernel.TOP - abs(a - b) if ordered[j] else kernel.TOP * (a == b)
                result["s"][r, i] += a == b
                result["t"][r, i] += cells
                result["tw"][r, i] += int(weights[j]) * cells
    return result


def test_the_levels_of_a_table_are_the_cells_two_rows_share() -> None:
    rng = np.random.default_rng(5)
    for _ in range(25):
        m = int(rng.integers(1, 7))
        ordered = rng.random(m) < 0.5
        weights = rng.integers(1, kernel.HEAVIEST + 1, size=m)
        tops = np.where(ordered, kernel.TOP + 1, 5)
        query = rng.integers(-1, tops, size=(int(rng.integers(1, 5)), m)).astype(np.int32)
        memory = rng.integers(-1, tops, size=(int(rng.integers(1, 9)), m)).astype(np.int32)
        got = kernel.table_levels(query, memory, kernel.Table(ordered, weights))
        want = naive_table_levels(query, memory, ordered, weights)
        for family in kernel.FAMILIES:
            np.testing.assert_array_equal(got[family], want[family])


def test_the_cells_of_a_table_are_sets_of_features() -> None:
    # Each family is the size of the intersection of two sets, so its kernel has no negative
    # eigenvalue: written here with the sets themselves.
    rng = np.random.default_rng(6)
    ordered = np.array([True, False, True])
    weights = np.array([2, 1, 3])
    codes = rng.integers(-1, [kernel.TOP + 1, 4, kernel.TOP + 1], size=(12, 3)).astype(np.int32)

    def features(row: np.ndarray) -> set[tuple[int, ...]]:
        found: set[tuple[int, ...]] = set()
        for j, code in enumerate(row.tolist()):
            if code < 0:
                continue
            for copy in range(int(weights[j])):
                if ordered[j]:  # the side of each boundary
                    found |= {(j, copy, b, int(code > b)) for b in range(kernel.TOP)}
                else:
                    found |= {(j, copy, b, code) for b in range(kernel.TOP)}
        return found

    sets = [features(row) for row in codes]
    want = np.array([[len(a & b) for b in sets] for a in sets])
    got = kernel.table_levels(codes, codes, kernel.Table(ordered, weights))["tw"]
    np.testing.assert_array_equal(got, want)


def test_positions_spread_the_ranks_over_the_scale() -> None:
    ranks = np.array([-1, 0, 1, 2, 3], dtype=np.int32)
    assert kernel.positions(ranks, 3).tolist() == [-1, 0, 5, 10, 15]
    assert kernel.positions(np.arange(16, dtype=np.int32), 15).tolist() == list(range(16))
    for steps in range(1, kernel.TOP + 1):
        placed = kernel.positions(np.arange(steps + 1, dtype=np.int32), steps)
        assert placed[0] == 0
        assert placed[-1] == kernel.TOP
        assert len(set(placed.tolist())) == steps + 1
    with pytest.raises(ValueError, match="ranks"):
        kernel.positions(ranks, 16)


def test_a_table_refuses_what_its_counts_cannot_hold() -> None:
    with pytest.raises(ValueError, match="weight"):
        kernel.Table(np.array([True]), np.array([5]))
    with pytest.raises(ValueError, match="columns"):
        kernel.Table(np.zeros(40_000, dtype=bool), np.ones(40_000, dtype=np.int64))


def test_the_levels_of_sets_are_the_features_two_cases_share() -> None:
    rng = np.random.default_rng(7)
    query = sp.csr_array((rng.random((6, 20)) < 0.4).astype(np.float64))
    memory = sp.csr_array((rng.random((9, 20)) < 0.4).astype(np.float64))
    weights = rng.integers(1, 5, size=20)
    got = kernel.set_levels(query, memory, weights)
    a, b = query.toarray() != 0, memory.toarray() != 0
    np.testing.assert_array_equal(got["s"], (a[:, None, :] & b[None, :, :]).sum(axis=2))
    np.testing.assert_array_equal(
        got["sw"], ((a[:, None, :] & b[None, :, :]) * weights[None, None, :]).sum(axis=2)
    )


def test_batches_cover_the_rows_once() -> None:
    for rows, stored in ((0, 5), (1, 1), (1000, 3), (17, 10**7)):
        cut = kernel.batches(rows, stored)
        assert [i for part in cut for i in range(part.start, part.stop)] == list(range(rows))


# From the encoder to the cells


def a_table(rng: np.random.Generator, n: int) -> np.ndarray:
    table = np.empty((n, 4), dtype=object)
    table[:, 0] = rng.normal(size=n).tolist()
    table[:, 1] = rng.integers(0, 3, size=n).tolist()
    table[:, 2] = rng.choice(["a", "b", "c", "d"], size=n).tolist()
    table[:, 3] = rng.integers(0, 50, size=n).astype(float).tolist()
    for j in range(4):
        table[rng.random(n) < 0.1, j] = None
    return table


def test_the_codes_are_the_sets_of_the_encoder() -> None:
    rng = np.random.default_rng(8)
    train, test = a_table(rng, 300), a_table(rng, 80)
    test[0, 2] = "never seen"
    encoder = FeatureSetEncoder(n_bins=8).fit(train)
    sets = encoder.transform(test)
    codes = methods.column_codes(encoder, sets)
    column_of = np.asarray(encoder.feature_columns_)
    known = encoder.n_features_out_ - 4
    for r in range(80):
        features = sets.indices[sets.indptr[r] : sets.indptr[r + 1]]
        for j in range(4):
            mine = [f for f in features if column_of[f] == j and f < known]
            if mine:
                first = int(np.flatnonzero(column_of == j)[0])
                assert codes[r, j] == mine[0] - first
            else:
                assert codes[r, j] == -1
    assert codes[0, 2] == -1
    assert (codes[[v is None for v in test[:, 0]], 0] == -1).all()


def test_two_rows_have_the_same_code_when_they_have_the_same_feature() -> None:
    rng = np.random.default_rng(9)
    train = a_table(rng, 200)
    encoder = FeatureSetEncoder(n_bins=8).fit(train)
    sets = encoder.transform(train)
    codes = methods.column_codes(encoder, sets)
    shared = (sets.astype(np.int64) @ sets.astype(np.int64).T).toarray()
    table = kernel.Table(np.zeros(4, dtype=bool), np.ones(4, dtype=np.int64))
    np.testing.assert_array_equal(kernel.table_levels(codes, codes, table)["s"], shared)


def test_the_ordered_columns_are_those_of_numbers() -> None:
    rng = np.random.default_rng(10)
    encoder = FeatureSetEncoder(n_bins=8).fit(a_table(rng, 300))
    steps = methods.column_steps(encoder)
    assert steps.tolist() == [7, 2, 0, 7]


def test_the_merit_of_a_column() -> None:
    rng = np.random.default_rng(11)
    n = 600
    labels = (rng.random(n) < 0.4).astype(np.int8)
    telling = np.where(rng.random(n) < 0.8, labels, 1 - labels)
    codes = np.stack(
        [
            telling,
            rng.integers(0, 3, size=n),  # says nothing
            np.arange(n),  # all different: says nothing of another case
            np.zeros(n, dtype=np.int64),  # one value
            np.where(rng.random(n) < 0.5, -1, telling),  # half missing
        ],
        axis=1,
    ).astype(np.int32)
    merit = methods.merits(codes, labels)
    assert merit[0] > 0.25
    assert merit[1] < 0.05
    assert merit[2] == 0.0
    assert merit[3] == 0.0
    assert merit[0] > merit[4] > 0.05
    weights = methods.merit_weights(codes, labels)
    assert weights[0] == kernel.HEAVIEST
    assert weights[2] == weights[3] == 1
    assert weights.min() >= 1


def test_the_merit_needs_two_classes() -> None:
    codes = np.zeros((20, 2), dtype=np.int32)
    assert methods.merits(codes, np.zeros(20, dtype=np.int8)).tolist() == [0.0, 0.0]
    assert methods.merit_weights(codes, np.ones(20, dtype=np.int8)).tolist() == [1, 1]


def test_the_merit_takes_more_cases_of_class_one_than_a_small_integer_holds() -> None:
    labels = np.tile(np.array([1, 1, 0], dtype=np.int8), 200)
    codes = labels.astype(np.int32)[:, None]
    assert methods.merits(codes, labels)[0] == pytest.approx(0.5)


# The arms


def xor_table(rng: np.random.Generator, n: int, noise: int) -> tuple[sp.csr_array, np.ndarray]:
    present = rng.random((n, 2 + noise)) < 0.5
    return stress_synthetic._table(present), (present[:, 0] ^ present[:, 1]).astype(np.int8)


def test_a_vote_of_one_order_is_blind_to_an_exclusive_or_and_one_of_every_order_is_not() -> None:
    rng = np.random.default_rng(12)
    train, labels = xor_table(rng, 600, 4)
    test, truth = xor_table(rng, 400, 4)
    answers = methods.set_votes(train, labels, test)
    assert abs(roc_auc_score(truth, answers["s_kv1"].score) - 0.5) < 0.08
    assert roc_auc_score(truth, answers["s_kvA"].score) > 0.95
    assert answers["s_kv1"].choice == ""
    assert answers["s_kvA"].choice.startswith("rho=")
    assert float(answers["s_kvA"].choice.removeprefix("rho=")) > 0


def test_each_arm_chooses_its_setting_on_the_stored_cases_alone() -> None:
    rng = np.random.default_rng(13)
    train, labels = xor_table(rng, 300, 3)
    test, _ = xor_table(rng, 50, 3)
    other, _ = xor_table(rng, 70, 3)
    first = methods.set_votes(train, labels, test)
    second = methods.set_votes(train, labels, other)
    assert {arm: a.choice for arm, a in first.items()} == {
        arm: a.choice for arm, a in second.items()
    }


def test_the_chosen_setting_is_the_best_of_the_stored_cases_each_answered_by_the_others() -> None:
    rng = np.random.default_rng(14)
    train, labels = xor_table(rng, 120, 2)
    test, _ = xor_table(rng, 10, 2)
    answers = methods.set_votes(train, labels, test)
    weights = np.ones(train.shape[1], dtype=np.int64)
    level = kernel.set_levels(train, train, weights)["s"]
    settings = [s for s in kernel.settings() if s.profile == "kvA"]
    areas = []
    for setting in settings:
        score = [
            kernel.scores(
                np.delete(level[r : r + 1], r, axis=1),
                np.delete(labels, r),
                kernel.Profiles([setting]),
            )[0, 0]
            for r in range(len(labels))
        ]
        areas.append(roc_auc_score(labels, score))
    assert answers["s_kvA"].choice == settings[int(np.argmax(areas))].choice


def test_the_votes_store_the_first_cases_only(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(15)
    train, labels = xor_table(rng, 200, 2)
    test, _ = xor_table(rng, 30, 2)
    monkeypatch.setattr(methods, "MEMORY", 80)
    monkeypatch.setattr(methods, "SAMPLE", 50)
    capped = methods.set_votes(train, labels, test)
    scrambled = labels.copy()
    scrambled[80:] = 1 - scrambled[80:]
    # The weights of the features come from every training case; here they are all 1 anyway.
    again = methods.set_votes(train, scrambled, test)
    np.testing.assert_array_equal(capped["s_kvA"].score, again["s_kvA"].score)


def test_the_solved_strengths_leave_a_case_out_as_a_fit_without_it_does() -> None:
    rng = np.random.default_rng(16)
    n = 40
    features = rng.random((n, 12)) < 0.5
    cases = sp.csr_array(features.astype(np.float64))
    classes = (features[:, 0] ^ features[:, 1]).astype(np.int8)
    weights = np.ones(12, dtype=np.int64)
    level = kernel.set_levels(cases, cases, weights)["s"]
    own = np.diag(level).copy()
    setting = kernel.Setting("kvA", "rho=1.0", 1.0)
    profile = kernel.log_profile(None, 1.0, int(own.max()))
    gram = methods._kernel(level, own, own, profile)
    assert np.linalg.eigvalsh(gram).min() > -1e-9
    np.testing.assert_allclose(np.diag(gram), 1.0)
    target = 2.0 * classes - 1.0

    def levels(rows: slice) -> dict[str, np.ndarray]:
        return {"s": level[rows]}

    answer = methods.solved_strengths(classes, own, levels, own, levels, "s", setting)
    penalty = float(answer.choice.split("penalty=")[1])
    assert penalty in methods.RIDGE_GRID
    strength = np.linalg.solve(gram + penalty * np.eye(n), target)
    np.testing.assert_allclose(answer.score, gram @ strength, rtol=1e-8, atol=1e-8)

    def left_out(penalty: float) -> float:
        scores = []
        for i in range(n):
            keep = np.arange(n) != i
            fitted = np.linalg.solve(
                gram[np.ix_(keep, keep)] + penalty * np.eye(n - 1), target[keep]
            )
            scores.append(gram[i, keep] @ fitted)
        return float(roc_auc_score(classes, scores))

    areas = [left_out(p) for p in methods.RIDGE_GRID]
    assert penalty == methods.RIDGE_GRID[int(np.argmax(areas))]


def quick_table() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    data = stress_run.made_up("quick_a")
    train, test = stress_run.splits(data.labels, 9000)[0]
    return data.frame.iloc[train], data.labels[train], data.frame.iloc[test], data.labels[test]


def test_the_arms_of_the_stress_benchmark_are_answered_by_its_code() -> None:
    train, labels, test, _ = quick_table()
    here = methods.table_arms(train, labels, test, 9000, ("hcbr", "lr", "gbt"))
    there = stress_methods.table_arms(train, labels, test, 9000, ("hcbr", "lr", "gbt"))
    for arm in ("hcbr", "lr", "gbt"):
        np.testing.assert_array_equal(here[arm].score, there[arm].score)
        np.testing.assert_array_equal(here[arm].predicted, there[arm].predicted)
        assert here[arm].choice == there[arm].choice


def test_every_arm_answers_a_table() -> None:
    train, labels, test, truth = quick_table()
    answers = methods.table_arms(train, labels, test, 9000)
    assert tuple(answers) == methods.TABLE_ARMS
    for arm, answer in answers.items():
        assert answer.score.shape == truth.shape, arm
        assert np.all(np.isfinite(answer.score)), arm
        assert set(np.unique(answer.predicted)) <= {0, 1}, arm
    for family in kernel.FAMILIES:
        assert answers[f"{family}_kv1"].choice == ""
        assert answers[f"{family}_knn"].choice.startswith("k=")
    assert "penalty=" in answers[methods.RIDGE].choice
    assert answers["gbt_tuned"].choice.startswith("setting=")
    again = methods.table_arms(train, labels, test, 9000)
    for arm in methods.TABLE_ARMS:
        np.testing.assert_array_equal(answers[arm].score, again[arm].score)


def test_the_solved_strengths_are_left_out_of_a_large_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, labels, test, _ = quick_table()
    monkeypatch.setattr(methods, "RIDGE_ROWS", len(labels) - 1)
    answers = methods.table_arms(train, labels, test, 9000, ("tw_kvA", methods.RIDGE))
    assert tuple(answers) == ("tw_kvA",)


def test_the_votes_of_a_table_see_the_first_training_rows_as_stored_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, labels, test, _ = quick_table()
    cells_train, cells_test = stress_methods.cells(train), stress_methods.cells(test)
    monkeypatch.setattr(methods, "MEMORY", 60)
    monkeypatch.setattr(methods, "SAMPLE", 40)
    got = methods.table_votes(cells_train, labels, cells_test, False)

    encoder = FeatureSetEncoder(n_bins=stress_methods.BINS).fit(cells_train)
    codes = methods.column_codes(encoder, encoder.transform(cells_train))
    answer = methods.column_codes(encoder, encoder.transform(cells_test))
    weights = methods.merit_weights(codes, labels)
    steps = methods.column_steps(encoder)
    for j in np.flatnonzero(steps):
        codes[:, j] = kernel.positions(codes[:, j], int(steps[j]))
        answer[:, j] = kernel.positions(answer[:, j], int(steps[j]))
    level = kernel.table_levels(answer, codes[:60], kernel.Table(steps > 0, weights))["tw"]
    rho = float(got["tw_kvA"].choice.removeprefix("rho="))
    want = kernel.scores(level, labels[:60], kernel.Profiles([kernel.Setting("kvA", "", rho)]))[
        :, 0
    ]
    np.testing.assert_allclose(got["tw_kvA"].score, want, rtol=1e-12, atol=1e-12)


def test_every_arm_answers_sets() -> None:
    problem = next(iter(stress_synthetic.problems("xor", 1, stress_synthetic.SMALL)))
    answers = methods.set_arms(problem.train, problem.train_labels, problem.test, 1)
    assert tuple(answers) == methods.SET_ARMS
    there = stress_methods.set_arms(
        problem.train, problem.train_labels, problem.test, 1, methods.SET_BARS
    )
    for arm in methods.SET_BARS:
        np.testing.assert_array_equal(answers[arm].score, there[arm].score)


def test_an_unknown_arm_is_refused() -> None:
    train, labels, test, _ = quick_table()
    with pytest.raises(ValueError, match="unknown arms"):
        methods.table_arms(train, labels, test, 1, ("rf",))
    with pytest.raises(ValueError, match="unknown arms"):
        methods.set_arms(sp.csr_array((2, 2)), labels[:2], sp.csr_array((2, 2)), 1, ("t_kv1",))


def test_the_settings_of_the_tuned_trees() -> None:
    settings = methods.tuned_settings(5)
    assert len(settings) == methods.CONFIGS
    assert settings[0] == {}
    assert settings == methods.tuned_settings(5)
    assert settings[1:] != methods.tuned_settings(6)[1:]
    for setting in settings[1:]:
        assert 0.02 <= setting["learning_rate"] <= 0.2
        assert 4 <= setting["num_leaves"] <= 128


# The run


def test_the_run_takes_the_seeds_of_the_stress_benchmark() -> None:
    assert run.SEEDS == stress_run.SEEDS
    assert run.SYNTHETIC_SEEDS == stress_run.SYNTHETIC_SEEDS
    assert set(run.FAMILIES) <= set(stress_synthetic.FAMILIES)
    quick = run.tasks("quick")
    assert len(quick) == len(set(quick)) == 4 * (len(stress_run.QUICK_DATASETS) + len(run.FAMILIES))


def test_the_quick_run_writes_a_line_for_every_arm(tmp_path: Path) -> None:
    assert run.main(["--quick", "--jobs", "1", "--output", str(tmp_path)]) == 0
    table = stress_report.read(tmp_path / "tabarena.csv.xz")
    made_up = stress_report.read(tmp_path / "synthetic.csv.xz")
    assert {entry["arm"] for entry in table} == set(methods.TABLE_ARMS)
    assert {entry["arm"] for entry in made_up} == set(methods.SET_ARMS)
    assert {entry["dataset"] for entry in made_up} == set(run.FAMILIES)
    assert len(table) == 2 * 4 * 3 * len(methods.TABLE_ARMS)
    assert all(
        entry["tp"] + entry["fp"] + entry["fn"] + entry["tn"] == entry["n_test"] for entry in table
    )
    # The lines of an arm of the stress benchmark are those its own run writes.
    theirs = {
        (e["dataset"], e["seed"], e["fold"], e["arm"]): e
        for e in stress_run.tabarena_repetition("quick_a", "noise", 9000, "quick")
    }
    for entry in table:
        key = (entry["dataset"], entry["seed"], entry["fold"], entry["arm"])
        if key in theirs:
            assert float(theirs[key]["auc"]) == entry["auc"]
            assert theirs[key]["choice"] == entry["choice"]
