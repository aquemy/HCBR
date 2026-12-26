"""The order-ladder study of ``experiments/order_ladder``. No dataset is downloaded."""

from __future__ import annotations

import json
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
import ladder_report as report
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
    level: np.ndarray, classes: np.ndarray, settings: list[kernel.Setting]
) -> np.ndarray:
    result = np.empty((level.shape[0], len(settings)))
    for r in range(level.shape[0]):
        levels = level[r]
        for j, setting in enumerate(settings):
            if setting.profile == "knn":
                k = min(int(setting.value), len(levels))
                last = np.sort(levels)[::-1][k - 1]
                above, here = levels > last, levels == last
                part = (k - above.sum()) / here.sum()
                share = (classes[above].sum() + part * classes[here].sum()) / k
                result[r, j] = round(share, kernel.DECIMALS)
                continue
            rho = Fraction(setting.value).limit_denominator(10**6)
            votes = [Fraction(0), Fraction(0)]
            for k, c in zip(levels.tolist(), classes.tolist(), strict=True):
                votes[c] += phi(setting.profile, rho, k)
            logs = [
                log_of(v) if v else kernel.EMPTY + math.log(int((classes == c).sum()) + 1)
                for c, v in enumerate(votes)
            ]
            result[r, j] = logs[1] - logs[0]
    return result


@pytest.mark.parametrize("top", [2, 30, 400])
def test_the_scores_are_the_votes_in_exact_arithmetic(top: int) -> None:
    rng = np.random.default_rng([top, 1])
    settings = kernel.settings()
    for _ in range(12):
        n, rows = int(rng.integers(3, 30)), int(rng.integers(1, 5))
        level = rng.integers(0, top + 1, size=(rows, n))
        classes = rng.integers(0, 2, size=n).astype(np.int8)
        got = kernel.scores(level, classes, kernel.Profiles(settings))
        want = exact_scores(level, classes, settings)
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
    setting = kernel.Setting("kvA", "rho=100.0", 100.0)
    got = kernel.scores(level, classes, kernel.Profiles([setting]))[:, 0]
    weight = level * math.log(101.0)
    want = logsumexp(weight, axis=1) - math.log(100.0) - kernel.EMPTY - math.log(0 + 1)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_no_stored_case_and_no_case_to_answer_give_no_score() -> None:
    profiles = kernel.Profiles(kernel.settings())
    none = kernel.scores(np.zeros((3, 0), dtype=np.int64), np.zeros(0, dtype=np.int8), profiles)
    assert none.shape == (3, len(profiles.settings))
    assert (none[:, profiles.votes] == 0).all()
    assert (none[:, profiles.neighbours] == 0.5).all()
    empty = kernel.scores(np.zeros((0, 4), dtype=np.int64), np.zeros(4, dtype=np.int8), profiles)
    assert empty.shape == (0, len(profiles.settings))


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


def test_two_cases_with_the_same_levels_get_the_same_score_in_any_batch() -> None:
    rng = np.random.default_rng(5)
    classes = rng.integers(0, 2, size=50).astype(np.int8)
    one = rng.integers(0, 9, size=(1, 50))
    profiles = kernel.Profiles(kernel.settings())
    alone = kernel.scores(one, classes, profiles)
    among = kernel.scores(np.vstack([rng.integers(0, 300, size=(6, 50)), one]), classes, profiles)
    np.testing.assert_array_equal(alone[0], among[-1])


def test_the_kernel_of_a_profile_is_the_profile_over_its_value_at_the_top() -> None:
    rng = np.random.default_rng(6)
    cases = sp.csr_array((rng.random((30, 12)) < 0.5).astype(np.int64))
    level = kernel.set_levels(cases, cases, np.ones(12, dtype=np.int64))["s"]
    top = int(np.diag(level).max())
    for profile, rho in (("kv1", 0.0), ("kv2", 3.0), ("kv3", 0.5), ("kvA", 1.0)):
        gram = kernel.kernel(level, kernel.log_profile(kernel.ORDERS[profile], rho, top), top)
        exact = Fraction(rho).limit_denominator(10**6)
        want = [
            [float(phi(profile, exact, int(k)) / phi(profile, exact, top)) for k in row]
            for row in level
        ]
        np.testing.assert_allclose(gram, want, rtol=1e-12, atol=1e-300)
        assert np.linalg.eigvalsh(gram).min() > -1e-9
        assert gram.max() == pytest.approx(1.0)


def test_the_kernel_of_cases_without_a_cell_is_zero() -> None:
    level = np.zeros((2, 3), dtype=np.int64)
    np.testing.assert_array_equal(kernel.kernel(level, kernel.log_profile(None, 1.0, 0), 0), 0.0)
    level = np.array([[0, 3], [2, 0]], dtype=np.int64)
    gram = kernel.kernel(level, kernel.log_profile(None, 1.0, 3), 3)
    np.testing.assert_allclose(gram, [[0.0, 1.0], [3.0 / 7.0, 0.0]])


def test_rounding_to_significant_digits_makes_sums_in_another_order_equal() -> None:
    rng = np.random.default_rng(7)
    terms = rng.normal(size=(200, 50)) * 10.0 ** rng.integers(-30, 3, size=(200, 1))
    one, other = terms.sum(axis=1), terms[:, ::-1].sum(axis=1)
    assert (one != other).any()
    kept = kernel.significant(one)
    np.testing.assert_allclose(kept, one, rtol=1e-11, atol=0)
    assert (kept == kernel.significant(other)).mean() > 0.97
    np.testing.assert_array_equal(kernel.significant(np.array([0.0, -0.5, 3.0])), [0.0, -0.5, 3.0])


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


def test_the_ordered_columns_are_placed_by_the_ranks_the_training_rows_have() -> None:
    train = np.array([[0, 0, 4, 0], [5, 0, 4, 1], [7, 1, 4, 2], [-1, 1, 4, 2]], dtype=np.int32)
    other = np.array([[3, 1, 2, 2], [9, 0, 9, 0], [-1, -1, -1, -1], [7, 1, 4, 1]], dtype=np.int32)
    ordered = methods.place(train, other, np.array([9, 0, 9, 2], dtype=np.int64))
    # The first column has three ranks among ten; the second is not ordered; the third has one
    # rank and is left as it is; the fourth has all its ranks.
    assert ordered.tolist() == [True, False, False, True]
    assert train[:, 0].tolist() == [0, 7, 15, -1]
    assert other[:, 0].tolist() == [7, 15, -1, 15]
    assert train[:, 1].tolist() == [0, 0, 1, 1]
    assert other[:, 2].tolist() == [2, 9, -1, 4]
    assert train[:, 3].tolist() == [0, 7, 15, 15]
    assert other[:, 3].tolist() == [15, 0, -1, 7]


def test_the_weights_stay_at_one_when_no_column_has_merit() -> None:
    rng = np.random.default_rng(11)
    codes = rng.integers(0, 3, size=(400, 30)).astype(np.int32)
    labels = rng.integers(0, 2, size=400).astype(np.int8)
    merit = methods.merits(codes, labels)
    assert 0 < merit.max() < methods.FULL_MERIT / 2
    assert methods.merit_weights(codes, labels).max() <= 2
    told = codes.copy()
    told[:, 0] = labels
    weights = methods.merit_weights(told, labels)
    assert weights[0] == kernel.HEAVIEST
    assert (weights[1:] == 1).all()


def xor_table(rng: np.random.Generator, n: int, noise: int) -> tuple[sp.csr_array, np.ndarray]:
    present = rng.random((n, 2 + noise)) < 0.5
    return stress_synthetic._table(present), (present[:, 0] ^ present[:, 1]).astype(np.int8)


def area(truth: np.ndarray, answer: stress_methods.Answer) -> float:
    return float(roc_auc_score(truth, answer.score))


def test_a_read_of_one_order_is_blind_to_an_exclusive_or() -> None:
    rng = np.random.default_rng(12)
    train, labels = xor_table(rng, 600, 4)
    test, truth = xor_table(rng, 400, 4)
    answers = methods.set_reads(train, labels, test)
    assert tuple(answers) == methods.SET_READS
    # Counted: one order is blind, every order is not.
    assert abs(area(truth, answers["s_kv1"]) - 0.5) < 0.08
    assert area(truth, answers["s_kvA"]) > 0.95
    assert answers["s_kv1"].choice == ""
    assert float(answers["s_kvA"].choice.removeprefix("rho=")) > 0
    # Solved: one order is blind, two orders are enough.
    assert abs(area(truth, answers["s_kv1_ridge"]) - 0.5) < 0.08
    assert area(truth, answers["s_kv2_ridge"]) > 0.99
    assert answers["s_kv1_ridge"].choice.startswith("penalty=")
    assert answers["s_kv2_ridge"].choice.startswith("rho=")


def test_each_read_chooses_its_setting_on_the_stored_cases_alone() -> None:
    rng = np.random.default_rng(13)
    train, labels = xor_table(rng, 300, 3)
    test, _ = xor_table(rng, 50, 3)
    other, _ = xor_table(rng, 70, 3)
    first = methods.set_reads(train, labels, test)
    second = methods.set_reads(train, labels, other)
    assert {arm: a.choice for arm, a in first.items()} == {
        arm: a.choice for arm, a in second.items()
    }


def test_a_counted_read_chooses_the_setting_that_answers_held_out_stored_cases_best() -> None:
    rng = np.random.default_rng(14)
    train, labels = xor_table(rng, 120, 2)
    test, _ = xor_table(rng, 10, 2)
    answers = methods.set_reads(train, labels, test)
    level = kernel.set_levels(train, train, np.ones(train.shape[1], dtype=np.int64))["s"]
    part = methods.choice_folds(labels)
    for profile, arm in (("kvA", "s_kvA"), ("knn", "s_knn"), ("kv2", "s_kv2")):
        settings = [s for s in kernel.settings() if s.profile == profile]
        areas = np.zeros(len(settings))
        for fold in range(methods.CHOICE_FOLDS):
            mine, others = part == fold, part != fold
            scored = kernel.scores(
                level[np.ix_(mine, others)], labels[others], kernel.Profiles(settings)
            )
            areas += [roc_auc_score(labels[mine], scored[:, j]) for j in range(len(settings))]
        assert answers[arm].choice == settings[int(np.argmax(areas))].choice, arm


def test_a_counted_read_finds_nothing_to_choose_on_in_noise() -> None:
    # Chosen on held-out stored cases, no setting looks better than chance on labels of noise.
    rng = np.random.default_rng(22)
    cases = sp.csr_array((rng.random((900, 12)) < 0.5).astype(np.int64))
    labels = rng.integers(0, 2, size=900).astype(np.int8)
    level = kernel.set_levels(cases, cases, np.ones(12, dtype=np.int64))["s"]
    part = methods.choice_folds(labels)
    settings = kernel.settings()
    areas = np.zeros(len(settings))
    for fold in range(methods.CHOICE_FOLDS):
        mine, others = part == fold, part != fold
        scored = kernel.scores(
            level[np.ix_(mine, others)], labels[others], kernel.Profiles(settings)
        )
        areas += [
            roc_auc_score(labels[mine], scored[:, j]) / methods.CHOICE_FOLDS
            for j in range(len(settings))
        ]
    assert np.abs(areas - 0.5).max() < 0.06


def test_the_reads_store_the_first_cases_only(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(15)
    train, labels = xor_table(rng, 200, 2)
    test, _ = xor_table(rng, 30, 2)
    monkeypatch.setattr(methods, "MEMORY", 80)
    monkeypatch.setattr(methods, "SAMPLE", 50)
    monkeypatch.setattr(methods, "SMALL", 60)
    capped = methods.set_reads(train, labels, test)
    # The family `s` takes no weight, so nothing of a case after the stored ones reaches it.
    scrambled = labels.copy()
    scrambled[80:] = 1 - scrambled[80:]
    again = methods.set_reads(train, scrambled, test)
    for arm in ("s_kv1", "s_kvA", "s_knn"):
        np.testing.assert_array_equal(capped[arm].score, again[arm].score)
    scrambled = labels.copy()
    scrambled[60:] = 1 - scrambled[60:]
    again = methods.set_reads(train, scrambled, test)
    for arm in ("s_kv1_ridge", "s_kv2_ridge", "s_kv3_ridge", "s_kvA_ridge"):
        np.testing.assert_array_equal(capped[arm].score, again[arm].score)
        assert capped[arm].choice == again[arm].choice


def test_the_parts_a_solved_read_chooses_on_hold_each_class_in_turn() -> None:
    classes = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1], dtype=np.int8)
    part = methods.choice_folds(classes)
    assert part[classes == 1].tolist() == [0, 1, 2, 0]
    assert part[classes == 0].tolist() == [0, 1, 2, 0, 1, 2, 0]


def test_the_solved_strengths_are_a_ridge_regression_at_the_setting_that_held_out_best() -> None:
    rng = np.random.default_rng(16)
    n = 90
    features = rng.random((n, 8)) < 0.5
    cases = sp.csr_array(features.astype(np.int64))
    classes = (features[:, 0] ^ features[:, 1]).astype(np.int8)
    classes[rng.random(n) < 0.3] = 0
    level = kernel.set_levels(cases, cases, np.ones(8, dtype=np.int64))["s"]
    top = int(np.diag(level).max())
    target = 2.0 * classes - 1.0
    part = methods.choice_folds(classes)

    read = methods.solve(level, classes, "kv2")
    assert read.top == top
    assert read.setting.value in methods.RIDGE_RHOS
    assert read.penalty in methods.PENALTIES
    assert read.choice == f"rho={read.setting.value!r},penalty={read.penalty!r}"

    best: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    for rho in methods.RIDGE_RHOS:
        gram = kernel.kernel(level, kernel.log_profile(2, rho, top), top)
        for penalty in methods.PENALTIES:
            areas = []
            for fold in range(methods.CHOICE_FOLDS):
                fit, held = part != fold, part == fold
                centred = target[fit] - target[fit].mean()
                strength = np.linalg.solve(
                    gram[np.ix_(fit, fit)] + penalty * np.eye(int(fit.sum())), centred
                )
                areas.append(roc_auc_score(classes[held], gram[np.ix_(held, fit)] @ strength))
            if np.mean(areas) > best[0] + 1e-12:
                best = (float(np.mean(areas)), rho, penalty)
    assert (read.setting.value, read.penalty) == best[1:]

    gram = kernel.kernel(level, read.profile, top)
    assert read.offset == pytest.approx(target.mean())
    want = np.linalg.solve(gram + read.penalty * np.eye(n), target - target.mean())
    np.testing.assert_allclose(read.strength, want, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(read.scores(level), gram @ want, rtol=1e-7, atol=1e-12)
    np.testing.assert_array_equal(
        read.answers(read.scores(level)), target.mean() + read.scores(level) > 0
    )
    # A case that shares nothing with any stored case is answered the more frequent class.
    nothing = read.scores(np.zeros((1, n), dtype=np.int64))
    assert nothing.tolist() == [0.0]
    assert read.answers(nothing).tolist() == [int(target.mean() > 0)]


def test_a_solved_read_of_one_order_has_no_rho() -> None:
    rng = np.random.default_rng(17)
    features = rng.random((60, 6)) < 0.5
    cases = sp.csr_array(features.astype(np.int64))
    level = kernel.set_levels(cases, cases, np.ones(6, dtype=np.int64))["s"]
    read = methods.solve(level, features[:, 0].astype(np.int8), "kv1")
    assert read.setting.choice == ""
    assert read.choice == f"penalty={read.penalty!r}"


def above_order(values: np.ndarray, order: int) -> float:
    """The share of the variance of a function on a grid that needs more than ``order`` columns."""
    axes = range(values.ndim)
    means = {
        kept: values.mean(axis=tuple(a for a in axes if a not in kept), keepdims=True)
        for size in range(values.ndim + 1)
        for kept in combinations(axes, size)
    }
    energy = 0.0
    for kept in means:
        if len(kept) <= order:
            continue
        term = sum(
            (-1) ** (len(kept) - size) * means[inner]
            for size in range(len(kept) + 1)
            for inner in combinations(kept, size)
        )
        energy += float(np.mean(np.broadcast_to(term, values.shape) ** 2)) * 1.0
    return energy / float(np.var(values))


@pytest.mark.parametrize("family", ["s", "t", "tw"])
def test_a_solved_read_of_an_order_is_a_sum_of_terms_of_that_many_columns(family: str) -> None:
    # Stored rows with missing cells; every row of a grid of three columns to answer.
    rng = np.random.default_rng(18)
    ranks = (4, 3, 5)
    stored = np.stack([rng.integers(0, r, size=150) for r in ranks], axis=1).astype(np.int32)
    stored[rng.random(stored.shape) < 0.25] = -1
    classes = rng.integers(0, 2, size=150).astype(np.int8)
    grid = np.stack(np.meshgrid(*(np.arange(r) for r in ranks), indexing="ij"), axis=-1)
    grid = grid.reshape(-1, 3).astype(np.int32)
    ordered = methods.place(stored, grid, np.array([r - 1 for r in ranks], dtype=np.int64))
    assert ordered.all()
    table = kernel.Table(ordered, np.array([1, 3, 2], dtype=np.int64))
    level = kernel.table_levels(stored, stored, table)[family]
    top = int(np.diag(level).max())
    answer = kernel.table_levels(grid, stored, table)[family]
    shares = {}
    for profile, order in (("kv1", 1), ("kv2", 2), ("kv3", 3)):
        log_phi = kernel.log_profile(order, 3.0, top)
        offset, strength = methods._strengths(kernel.kernel(level, log_phi, top), classes, 0.01)
        read = methods.Solved(
            kernel.Setting(profile, "", 3.0), 0.01, log_phi, top, offset, strength
        )
        fitted = read.scores(answer).reshape(ranks)
        shares[profile] = [above_order(fitted, d) for d in (1, 2)]
    assert shares["kv1"][0] < 1e-12
    assert shares["kv2"][0] > 1e-3
    assert shares["kv2"][1] < 1e-12
    assert shares["kv3"][1] > 1e-6


def number_table(rng: np.random.Generator, n: int, product: float) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=(n, 6))
    logit = 1.5 * x[:, 2] + product * x[:, 0] * x[:, 1]
    return x.astype(object), (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)


def test_the_ladder_on_ordered_cells_sees_an_interaction_of_two_columns_of_numbers() -> None:
    rng = np.random.default_rng(19)
    train, labels = number_table(rng, 900, 4.0)
    test, truth = number_table(rng, 600, 4.0)
    answers = methods.table_reads(train, labels, test)
    assert area(truth, answers["t_kv2_ridge"]) > area(truth, answers["t_kv1_ridge"]) + 0.1
    assert area(truth, answers["t_kvA_ridge"]) > area(truth, answers["t_kv1_ridge"]) + 0.1
    # One cell a column has too many pairs of cells to learn the same interaction from.
    assert area(truth, answers["t_kv2_ridge"]) > area(truth, answers["s_kv2_ridge"]) + 0.05


def test_the_ladder_on_ordered_cells_adds_nothing_where_the_columns_add_up() -> None:
    rng = np.random.default_rng(20)
    train, labels = number_table(rng, 900, 0.0)
    test, truth = number_table(rng, 600, 0.0)
    answers = methods.table_reads(train, labels, test)
    first = area(truth, answers["t_kv1_ridge"])
    for arm in ("t_kv2_ridge", "t_kv3_ridge", "t_kvA_ridge"):
        assert abs(area(truth, answers[arm]) - first) < 0.02, arm


def test_the_reads_of_a_table_choose_on_the_training_rows_alone() -> None:
    rng = np.random.default_rng(21)
    train, labels = number_table(rng, 300, 2.0)
    first = methods.table_reads(train, labels, number_table(rng, 40, 2.0)[0])
    second = methods.table_reads(train, labels, number_table(rng, 55, 0.0)[0])
    assert {arm: a.choice for arm, a in first.items()} == {
        arm: a.choice for arm, a in second.items()
    }


def quick_table() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    data = stress_run.made_up("quick_a")
    train, test = stress_run.splits(data.labels, 9000)[0]
    return data.frame.iloc[train], data.labels[train], data.frame.iloc[test], data.labels[test]


def test_the_arms_of_the_stress_benchmark_are_answered_by_its_code() -> None:
    train, labels, test, _ = quick_table()
    here = methods.table_arms(train, labels, test, 9000, methods.TABLE_BARS)
    there = stress_methods.table_arms(train, labels, test, 9000, methods.TABLE_BARS)
    for arm in methods.TABLE_BARS:
        np.testing.assert_array_equal(here[arm].score, there[arm].score)
        np.testing.assert_array_equal(here[arm].predicted, there[arm].predicted)
        assert here[arm].choice == there[arm].choice


def test_a_bar_on_the_stored_rows_is_fitted_on_those_rows_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, labels, test, _ = quick_table()
    monkeypatch.setattr(methods, "ROW_BARS", {"lr_3k": ("lr", 70), "gbt_10k": ("gbt", 110)})
    here = methods.table_arms(train, labels, test, 9000, ("lr_3k", "gbt_10k"))
    for arm, of, rows in (("lr_3k", "lr", 70), ("gbt_10k", "gbt", 110)):
        there = stress_methods.table_arms(train.iloc[:rows], labels[:rows], test, 9000, (of,))
        np.testing.assert_array_equal(here[arm].score, there[of].score)
        assert here[arm].choice == there[of].choice


def test_every_arm_answers_a_table() -> None:
    train, labels, test, truth = quick_table()
    answers = methods.table_arms(train, labels, test, 9000)
    assert tuple(answers) == methods.TABLE_ARMS
    assert len(set(methods.TABLE_ARMS)) == len(methods.TABLE_ARMS)
    for arm, answer in answers.items():
        assert answer.score.shape == truth.shape, arm
        assert np.all(np.isfinite(answer.score)), arm
        assert set(np.unique(answer.predicted)) <= {0, 1}, arm
    for family in kernel.FAMILIES:
        assert answers[f"{family}_kv1"].choice == ""
        assert answers[f"{family}_knn"].choice.startswith("k=")
    for which in methods.TABLE_RIDGES:
        assert "penalty=" in answers[methods.ridge(*which)].choice
    assert {"t_kv1_ridge", "t_kv2_ridge", "t_kv3_ridge", "t_kvA_ridge"} <= set(answers)
    assert answers["gbt_tuned"].choice.startswith("setting=")
    assert answers["gbt_add"].choice.startswith("trees=")
    assert answers["gbt_add_3k"].choice.startswith("trees=")
    assert answers["gbt_tuned_3k"].choice.startswith("setting=")
    # Fewer rows than the smallest store: the reads of the small store are those of the large.
    for family, profile in methods.SMALL_VOTES:
        np.testing.assert_array_equal(
            answers[methods.small_vote(family, profile)].score, answers[f"{family}_{profile}"].score
        )
    again = methods.table_arms(train, labels, test, 9000)
    for arm in methods.TABLE_ARMS:
        np.testing.assert_array_equal(answers[arm].score, again[arm].score)


def test_the_additive_trees_have_one_split_each() -> None:
    train, labels, test, _ = quick_table()
    plain_train, plain_test = stress_methods._plain(train), stress_methods._plain(test)
    _, categories = stress_methods.split_columns(plain_train)
    a, b = stress_methods._for_boosting(plain_train, plain_test, categories)
    answer = methods.additive_boosting(a, labels, b, 9000)
    trees = int(answer.choice.removeprefix("trees="))
    assert 1 <= trees <= methods.MOST_STUMPS
    model = methods._boosted(9000, trees, {"num_leaves": 2}).fit(a, labels)
    assert set(model.booster_.trees_to_dataframe().groupby("tree_index").size()) <= {1, 3}
    np.testing.assert_array_equal(answer.score, model.predict(b, raw_score=True))


def test_the_reads_of_a_table_see_the_first_training_rows_as_stored_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, labels, test, _ = quick_table()
    cells_train, cells_test = stress_methods.cells(train), stress_methods.cells(test)
    monkeypatch.setattr(methods, "MEMORY", 60)
    monkeypatch.setattr(methods, "SAMPLE", 40)
    monkeypatch.setattr(methods, "SMALL", 45)
    got = methods.table_reads(cells_train, labels, cells_test)
    assert tuple(got) == methods.TABLE_READS

    encoder = FeatureSetEncoder(n_bins=stress_methods.BINS).fit(cells_train)
    codes = methods.column_codes(encoder, encoder.transform(cells_train))
    answer = methods.column_codes(encoder, encoder.transform(cells_test))
    weights = methods.merit_weights(codes, labels)
    ordered = methods.place(codes, answer, methods.column_steps(encoder))
    table = kernel.Table(ordered, weights)

    def counted(arm: str, rows: int) -> np.ndarray:
        level = kernel.table_levels(answer, codes[:rows], table)["tw"]
        rho = float(got[arm].choice.removeprefix("rho="))
        return kernel.scores(
            level, labels[:rows], kernel.Profiles([kernel.Setting("kvA", "", rho)])
        )[:, 0]

    np.testing.assert_array_equal(got["tw_kvA"].score, counted("tw_kvA", 60))
    np.testing.assert_array_equal(got["tw_kvA_3k"].score, counted("tw_kvA_3k", 45))

    level = kernel.table_levels(codes[:45], codes[:45], table)["tw"]
    read = methods.solve(level, labels[:45], "kvA")
    assert got["tw_kvA_ridge"].choice == read.choice
    want = read.scores(kernel.table_levels(answer, codes[:45], table)["tw"])
    np.testing.assert_array_equal(got["tw_kvA_ridge"].score, want)


def test_the_trees_of_the_stored_rows_see_those_rows_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, labels, test, _ = quick_table()
    monkeypatch.setattr(methods, "SMALL", 90)
    here = methods.table_arms(train, labels, test, 9000, ("gbt_add_3k", "gbt_tuned_3k"))
    a, b, *_ = methods._for_trees(train.iloc[:90], test)
    for arm, fitted in (
        ("gbt_add_3k", methods.additive_boosting(a, labels[:90], b, 9000)),
        ("gbt_tuned_3k", methods.tuned_boosting(a, labels[:90], b, 9000)),
    ):
        np.testing.assert_array_equal(here[arm].score, fitted.score)
        assert here[arm].choice == fitted.choice


def test_a_steep_solved_read_keeps_the_ranking_it_was_chosen_on() -> None:
    # Far from every stored case, the strengths add up to sums far below the mean of the classes.
    rng = np.random.default_rng(23)
    level = rng.integers(0, 40, size=(30, 60))
    log_phi = kernel.log_profile(None, 100.0, 60)
    strength = rng.normal(size=60)
    read = methods.Solved(kernel.Setting("kvA", "", 100.0), 1.0, log_phi, 60, -0.8, strength)
    score = read.scores(level)
    assert 0 < np.abs(score).max() < 1e-30
    assert len(np.unique(score)) == 30
    assert len(np.unique(-0.8 + score)) == 1
    assert (read.answers(score) == 0).all()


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


# The run and its report


def test_the_run_takes_the_seeds_of_the_stress_benchmark() -> None:
    assert run.SEEDS == stress_run.SEEDS
    assert run.SYNTHETIC_SEEDS == stress_run.SYNTHETIC_SEEDS
    assert set(run.FAMILIES) <= set(stress_synthetic.FAMILIES)
    quick = run.tasks("quick")
    assert len(quick) == len(set(quick)) == 4 * (len(stress_run.QUICK_DATASETS) + len(run.FAMILIES))


def test_the_groups_of_datasets_are_datasets_of_the_benchmark() -> None:
    spec = report.full_spec()
    assert len(spec.rows) == 30
    assert len(spec.heavy) == 7
    assert len(spec.enough) == 18
    assert set(spec.heavy) | set(spec.enough) <= set(spec.rows)
    assert not set(spec.heavy) & set(spec.enough)
    assert set(spec.linear) == set(spec.heavy)
    assert set(spec.linear.values()) <= {"lr", "lr_raw"}
    assert len(spec.all_stored) == 21


@pytest.fixture(scope="module")
def quick_results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    results = tmp_path_factory.mktemp("ladder")
    assert run.main(["--quick", "--jobs", "1", "--output", str(results)]) == 0
    return results


def test_the_quick_run_writes_a_line_for_every_arm(quick_results: Path) -> None:
    table = stress_report.read(quick_results / "tabarena.csv.xz")
    made_up = stress_report.read(quick_results / "synthetic.csv.xz")
    assert {entry["arm"] for entry in table} == set(methods.TABLE_ARMS)
    assert {entry["arm"] for entry in made_up} == set(methods.SET_ARMS)
    assert {entry["dataset"] for entry in made_up} == set(run.FAMILIES)
    assert len(table) == 2 * 4 * 3 * len(methods.TABLE_ARMS)
    # The lines of an arm of the stress benchmark are those its own run writes.
    theirs = [
        {**line, "auc": float(line["auc"])}
        for line in stress_run.tabarena_repetition("quick_a", "noise", 9000, "quick")
    ]
    mine = [e for e in table if e["dataset"] == "quick_a" and e["seed"] == 9000]
    for field in ("tp", "fp", "fn", "tn", "n_train", "n_test", "fold", "seed"):
        for line in theirs:
            line[field] = int(line[field])
    shared, same = report.reproduced(mine, theirs)
    assert shared == same == 3 * len(methods.TABLE_BARS)
    assert report.check_reproduced(mine, theirs, methods.TABLE_BARS) == shared


def test_the_report_of_the_quick_run_has_every_prediction(quick_results: Path) -> None:
    text = report.report(quick_results, report.quick_spec(), None)
    for name in ("L1", "L2", "L3", "L4", "L5", "C1", "C2", "B1", "B2", "B3", "B4", "B5"):
        assert f"| {name} |" in text
    for name in ("M1", "M2", "M3", "M4", "M5", "M6"):
        assert f"| {name} |" in text
    for arm in methods.TABLE_ARMS:
        assert f"| {arm} |" in text
    assert "nan" not in text.replace("no gap to close", "")


def changed(lines: list[dict[str, object]], **fields: object) -> list[dict[str, object]]:
    return [{**lines[0], **fields}, *lines[1:]]


def test_the_report_refuses_lines_that_are_not_those_of_the_protocol(quick_results: Path) -> None:
    spec = report.quick_spec()
    table = stress_report.read(quick_results / "tabarena.csv.xz")
    made_up = stress_report.read(quick_results / "synthetic.csv.xz")
    report.check(table, spec, "tabarena")
    report.check(made_up, spec, "synthetic")

    with pytest.raises(report.ReportError, match="scale"):
        report.check(changed(table, scale="full"), spec, "tabarena")
    with pytest.raises(report.ReportError, match="add up"):
        report.check(changed(table, tp=table[0]["tp"] + 1), spec, "tabarena")
    with pytest.raises(report.ReportError):
        report.check(table[1:], spec, "tabarena")
    last = max(entry["fold"] for entry in table)
    with pytest.raises(report.ReportError, match="folds"):
        report.check([e for e in table if e["fold"] != last], spec, "tabarena")
    seed = table[0]["seed"]
    with pytest.raises(report.ReportError, match="repetitions"):
        report.check([e for e in table if e["seed"] != seed], spec, "tabarena")
    with pytest.raises(report.ReportError, match="conditions"):
        report.check([e for e in made_up if e["condition"] != "flipped=0.3"], spec, "synthetic")
    with pytest.raises(report.ReportError, match="cases to learn from"):
        report.check([{**e, "n_train": e["n_train"] + 1} for e in made_up], spec, "synthetic")


def test_the_report_refuses_a_run_that_is_not_that_of_the_protocol(quick_results: Path) -> None:
    described = json.loads((quick_results / "run.json").read_text(encoding="utf-8"))
    spec = report.quick_spec()
    report.check_run(described, spec)
    for field, other in (
        ("memory", 5),
        ("small", 5),
        ("table_arms", ["hcbr"]),
        ("n_splits", 5),
        ("penalties", [1.0]),
        ("rhos", [0.0]),
        ("rhos_of_the_solved_reads", [1.0]),
        ("neighbours", [1]),
        ("settings_of_the_tuned_trees", 3),
    ):
        with pytest.raises(report.ReportError, match=field):
            report.check_run({**described, field: other}, spec)
        with pytest.raises(report.ReportError, match=field):
            report.check_run({k: v for k, v in described.items() if k != field}, spec)

    full = {
        **run.provenance("full", 1.0, False, 2, "0" * 40),
        "datasets": list(report.full_spec().rows),
    }
    full = json.loads(json.dumps(full))
    report.check_run(full, report.full_spec())
    for changed_ in (True, None):
        with pytest.raises(report.ReportError, match="uncommitted"):
            report.check_run({**full, "uncommitted_changes": changed_}, report.full_spec())
    with pytest.raises(report.ReportError, match="uncommitted"):
        report.check_run(
            {k: v for k, v in full.items() if k != "uncommitted_changes"}, report.full_spec()
        )
    with pytest.raises(report.ReportError, match="datasets_list_sha256"):
        report.check_run({**full, "datasets_list_sha256": "0"}, report.full_spec())


def scores_of(spec: report.Spec, **arms: float) -> stress_report.Values:
    """Every arm at 0.7 on every dataset, but those given; the noise repetitions barely move."""
    rng = np.random.default_rng(0)
    return {
        (name, "", arm): {
            "noise": np.full(10, arms.get(arm, 0.7)) + rng.normal(scale=1e-6, size=10),
            "decision": np.full(10, arms.get(arm, 0.7)),
        }
        for name in spec.rows
        for arm in methods.TABLE_ARMS
    }


def held(spec: report.Spec, **arms: float) -> dict[str, bool]:
    return {p.name: p.held for p in report.table_predictions(scores_of(spec, **arms), spec)}


def test_the_predictions_on_the_datasets_hold_from_their_thresholds() -> None:
    spec = report.quick_spec()
    assert held(spec, t_kv2_ridge=0.711)["L1"]
    assert not held(spec, t_kv2_ridge=0.709)["L1"]
    assert held(spec, t_kv2_ridge=0.696)["L2"]
    assert not held(spec, t_kv2_ridge=0.694)["L2"]
    # L3: the trees gain 0.04 from their interactions; the read must gain half of it.
    assert held(spec, gbt_tuned_3k=0.74, t_kvA_ridge=0.721)["L3"]
    assert not held(spec, gbt_tuned_3k=0.74, t_kvA_ridge=0.719)["L3"]
    assert not held(spec, gbt_tuned_3k=0.704, t_kvA_ridge=0.75)["L3"]
    assert held(spec, gbt_tuned_3k=0.706, t_kvA_ridge=0.704)["L3"]
    assert not held(spec, gbt_add_3k=0.72, t_kvA_ridge=0.75)["L3"]
    assert held(spec, t_kvA_ridge=0.706)["L4"]
    assert not held(spec, t_kvA_ridge=0.704)["L4"]
    assert held(spec, tw_kvA_ridge=0.706)["L5"]
    assert not held(spec, tw_kvA_ridge=0.704)["L5"]
    assert held(spec, tw_kvA=0.721)["C1"]
    assert not held(spec, tw_kvA=0.719)["C1"]
    assert held(spec, tw_kvA=0.711)["C2"]
    assert not held(spec, tw_kvA=0.709)["C2"]
    assert held(spec, tw_kvA=0.721)["B1"]
    assert not held(spec, tw_kvA=0.719)["B1"]
    assert held(spec, tw_kvA=0.696)["B2"]
    assert not held(spec, tw_kvA=0.694)["B2"]
    # B3: from the better logistic regression of the dataset, here `lr`, to the tuned trees.
    assert held(spec, gbt_tuned=0.74, tw_kvA=0.721)["B3"]
    assert not held(spec, gbt_tuned=0.74, tw_kvA=0.719)["B3"]
    assert not held(spec, gbt_tuned=0.74, tw_kvA=0.721, lr=0.71)["B3"]
    assert not held(spec, gbt_tuned=0.704, tw_kvA=0.75)["B3"]
    assert held(spec, tw_kvA=0.691)["B4"]
    assert not held(spec, tw_kvA=0.689)["B4"]
    assert held(spec, tw_kvA_ridge=0.691)["B5"]
    assert not held(spec, tw_kvA_ridge=0.689)["B5"]


def test_a_difference_within_the_noise_of_the_folds_does_not_hold_by_3_standard_errors() -> None:
    spec = report.quick_spec()
    scores = scores_of(spec, t_kv2_ridge=0.72)
    rng = np.random.default_rng(1)
    for name in spec.rows:
        scores[name, "", "t_kv2_ridge"]["noise"] = 0.72 + rng.normal(scale=0.2, size=10)
    found = {p.name: p.held for p in report.table_predictions(scores, spec)}
    assert not found["L1"]
    assert found["L2"]


def test_a_line_that_differs_from_the_stress_benchmark_is_refused() -> None:
    line = {
        "dataset": "d", "condition": "", "set": "noise", "seed": 1, "fold": 0, "arm": "hcbr",
        "tp": 1, "fp": 0, "fn": 0, "tn": 1, "auc": 0.9, "choice": "", "n_train": 4, "n_test": 2,
    }  # fmt: skip
    assert report.check_reproduced([line], [dict(line)], ("hcbr",)) == 1
    with pytest.raises(report.ReportError, match="are the same"):
        report.check_reproduced([line], [{**line, "auc": 0.8}], ("hcbr",))
    with pytest.raises(report.ReportError, match="it wrote 0"):
        report.check_reproduced([line], [], ("hcbr",))


def test_a_difference_is_described_dataset_by_dataset() -> None:
    scores = {
        (name, "", arm): {"noise": np.full(3, 0.0), "decision": np.array([v - 0.01, v + 0.01])}
        for name, a, b in (("d1", 0.80, 0.70), ("d2", 0.60, 0.61), ("d3", 0.75, 0.73))
        for arm, v in (("a", a), ("b", b))
    }
    mean, median, up, down = report.across(scores, ["d1", "d2", "d3"], "a", "b")
    assert mean == pytest.approx((0.10 - 0.01 + 0.02) / 3)
    assert median == pytest.approx(0.02)
    assert (up, down) == (2, 1)
    assert report.across(scores, ["d2"], "a", "a") == (0.0, 0.0, 0, 0)


def test_the_differences_given_by_dataset_are_between_arms_of_the_run() -> None:
    assert {arm for pair in report.ACROSS for arm in pair} <= set(methods.TABLE_ARMS)
    spec = report.full_spec()
    assert len(spec.few_rows) == 10
    assert set(spec.few_rows) <= set(spec.all_stored)


def test_a_gap_is_closed_only_where_there_is_one() -> None:
    def values(
        low: float, arm: float, high: float
    ) -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
        return {
            ("d", "", name): {
                "noise": np.full(4, v) + np.arange(4) * 1e-4,
                "decision": np.full(4, v),
            }
            for name, v in (("low", low), ("arm", arm), ("high", high))
        }

    margin, whole, share = report.closed(
        values(0.70, 0.78, 0.80), ["d"], "arm", {"d": "low"}, "high"
    )
    assert whole == pytest.approx(0.10)
    assert share == pytest.approx(0.8)
    assert margin.mean == pytest.approx(0.03)
    _, whole, share = report.closed(values(0.80, 0.85, 0.75), ["d"], "arm", {"d": "low"}, "high")
    assert whole < 0
    assert math.isnan(share)
