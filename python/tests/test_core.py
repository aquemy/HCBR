"""The compiled core, against the definitions and on its own promises."""

from __future__ import annotations

import gc
import pickle

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import oracle
from conftest import to_csr
from hcbr import _core

RULE = _core.DecisionRule()

case_lists = st.lists(
    st.lists(st.integers(0, 14), unique=True, max_size=8).map(sorted), min_size=1, max_size=8
)


@st.composite
def samples(draw: st.DrawFn) -> tuple[list[list[int]], list[int]]:
    cases = draw(case_lists)
    labels = draw(st.lists(st.integers(0, 1), min_size=len(cases), max_size=len(cases)))
    return cases, labels


def fit(cases: list[list[int]], labels: list[int], **options: object) -> _core.Model:
    indptr, indices = to_csr(cases)
    return _core.Model.fit(indptr, indices, np.asarray(labels, dtype=np.uint8), **options)


def elements_of(model: _core.Model) -> list[frozenset[int]]:
    start = model.element_features_indptr
    features = model.element_features_indices
    return [frozenset(features[start[e] : start[e + 1]].tolist()) for e in range(model.n_elements)]


# ---- the paper's example ---------------------------------------------------------------------


def test_paper_example(paper: tuple[list[list[int]], list[int]]) -> None:
    cases, labels = paper
    model = fit(cases, labels)

    assert model.n_cases == 3
    assert model.n_elements == 7
    assert model.n_features == 14
    assert [len(e) for e in elements_of(model)] == [2, 1, 2, 3, 1, 2, 3]
    # Exact values from rational arithmetic; the paper prints them to four decimals.
    mu = [7 / 99, 7 / 99, 14 / 2343, 7 / 44, -971 / 28116, -575 / 7029, -27 / 142]
    np.testing.assert_allclose(model.mu_1 - model.mu_0, mu, rtol=1e-12)

    predicted, support, toward, unknown, basis = model.predict(*to_csr(cases), RULE)
    np.testing.assert_allclose(support, [425 / 49203, -7091 / 74976, 1231 / 16401], rtol=1e-12)
    np.testing.assert_allclose(support, [0.0086, -0.0946, 0.0751], atol=5e-5)
    np.testing.assert_allclose(toward[:, 1] - toward[:, 0], support, rtol=1e-12)
    assert predicted.tolist() == labels
    assert unknown.tolist() == [0, 0, 0]
    assert basis.tolist() == [_core.Basis.constraint_met.value] * 3
    assert model.mistakes_per_epoch.tolist() == [0]
    assert model.prevalence == pytest.approx(2 / 3)


# ---- against the definitions -----------------------------------------------------------------


@given(samples())
def test_partition_is_the_one_of_the_definition(sample: tuple[list[list[int]], list[int]]) -> None:
    cases, labels = sample
    model = fit(cases, labels, epochs=0)
    expected = oracle.partition([frozenset(c) for c in cases])
    assert elements_of(model) == expected

    # The three other views of the partition say the same thing.
    feature_map = model.feature_map
    for e, features in enumerate(expected):
        assert all(feature_map[f] == e for f in features)
    known = set().union(*expected) if expected else set()
    assert all(
        feature_map[f] == _core.NO_ELEMENT for f in range(feature_map.size) if f not in known
    )
    start, members = model.case_elements_indptr, model.case_elements_indices
    for c, case in enumerate(cases):
        mine = members[start[c] : start[c + 1]].tolist()
        assert mine == [e for e, features in enumerate(expected) if features <= frozenset(case)]
    start, members = model.element_cases_indptr, model.element_cases_indices
    for e, features in enumerate(expected):
        mine = members[start[e] : start[e + 1]].tolist()
        assert mine == [c for c, case in enumerate(cases) if features <= frozenset(case)]


@given(samples(), st.sampled_from(["all_cases", "same_class"]))
def test_strengths_before_training(sample: tuple[list[list[int]], list[int]], policy: str) -> None:
    cases, labels = sample
    model = fit(cases, labels, epochs=0, support=_core.SupportPolicy[policy])
    expected = oracle.fit([frozenset(c) for c in cases], labels, policy=policy, epochs=0)
    np.testing.assert_allclose(model.mu_0, expected.mu[0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(model.mu_1, expected.mu[1], rtol=1e-12, atol=1e-15)
    for mu in (model.mu_0, model.mu_1):
        assert mu.sum() == pytest.approx(1.0) or mu.sum() == 0.0


@given(samples(), st.sampled_from(["all_cases", "same_class"]), st.integers(1, 4))
def test_training(sample: tuple[list[list[int]], list[int]], policy: str, epochs: int) -> None:
    cases, labels = sample
    expected = oracle.fit([frozenset(c) for c in cases], labels, policy=policy, epochs=epochs)
    # On a support of exactly zero the two implementations may round to different sides, and
    # training then takes a different course. That is a property of the rule "s > 0", not a
    # disagreement; such samples are left out.
    assume(expected.margin > 1e-9)
    model = fit(cases, labels, epochs=epochs, support=_core.SupportPolicy[policy])
    assert model.mistakes_per_epoch.tolist() == expected.mistakes
    np.testing.assert_allclose(model.mu_0, expected.mu[0], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(model.mu_1, expected.mu[1], rtol=1e-10, atol=1e-13)


@given(samples(), st.lists(st.lists(st.integers(0, 20), unique=True, max_size=10).map(sorted)))
def test_support_of_new_cases(
    sample: tuple[list[list[int]], list[int]], queries: list[list[int]]
) -> None:
    cases, labels = sample
    expected = oracle.fit([frozenset(c) for c in cases], labels, epochs=0)
    model = fit(cases, labels, epochs=0)
    predicted, support, toward, unknown, basis = model.predict(*to_csr(queries), RULE)
    assert predicted.shape == support.shape == unknown.shape == basis.shape == (len(queries),)
    assert toward.shape == (len(queries), 2)
    for i, query in enumerate(queries):
        toward_0, toward_1, discretionary = oracle.support(expected, frozenset(query))
        assert toward[i, 0] == pytest.approx(toward_0, rel=1e-12, abs=1e-15)
        assert toward[i, 1] == pytest.approx(toward_1, rel=1e-12, abs=1e-15)
        assert support[i] == pytest.approx(toward_1 - toward_0, rel=1e-10, abs=1e-14)
        assert unknown[i] == discretionary
        if discretionary == len(query):
            assert basis[i] == _core.Basis.prevalence_draw.value
        elif abs(toward_1 - toward_0) > 1e-9:
            assert basis[i] == _core.Basis.constraint_met.value
            assert predicted[i] == (1 if toward_1 > toward_0 else 0)


@given(samples(), st.lists(st.integers(0, 20), unique=True, max_size=10).map(sorted))
def test_explanation_accounts_for_the_support(
    sample: tuple[list[list[int]], list[int]], query: list[int]
) -> None:
    cases, labels = sample
    model = fit(cases, labels, epochs=2)
    x = np.asarray(query, dtype=np.uint32)
    explained = model.explain(x, RULE)
    predicted, support, toward, unknown, basis = model.predict(*to_csr([query]), RULE)

    assert explained.label == predicted[0]
    assert explained.basis.value == basis[0]
    assert explained.support == support[0]
    assert explained.support_toward == tuple(toward[0])
    assert explained.n_features == len(query)
    assert explained.n_unknown == unknown[0]
    assert explained.values.sum() == pytest.approx(support[0], rel=1e-12, abs=1e-14)
    assert int(explained.shared.sum()) + explained.n_unknown == len(query)
    assert np.all(np.diff(np.abs(explained.values)) <= 0)
    np.testing.assert_allclose(
        explained.values, explained.weights * (explained.mu(1) - explained.mu(0)), rtol=1e-15
    )
    parts = elements_of(model)
    for label in (0, 1):
        counted = [
            sum(1 for c, y in zip(cases, labels, strict=True) if y == label and parts[e] <= set(c))
            for e in explained.elements
        ]
        assert explained.cases(label).tolist() == counted

    found, found_labels, shared = model.nearest_cases(x, 3)
    assert len(found) <= 3
    assert np.all(np.diff(shared) <= 0)
    assert np.all((shared > 0) & (shared <= 1 + 1e-12))
    assert found_labels.tolist() == [labels[c] for c in found]
    for c, value in zip(found, shared, strict=True):
        in_common = sum(len(p & set(query)) for p in parts if p <= set(cases[c]))
        assert value == pytest.approx(in_common / len(query), rel=1e-12)


# ---- views -----------------------------------------------------------------------------------


def test_views_are_read_only_and_keep_the_model_alive(
    paper: tuple[list[list[int]], list[int]],
) -> None:
    model = fit(*paper)
    views = {
        name: getattr(model, name)
        for name in (
            "mu_0",
            "mu_1",
            "labels",
            "mistakes_per_epoch",
            "feature_map",
            "case_elements_indptr",
            "case_elements_indices",
            "element_features_indptr",
            "element_features_indices",
            "element_cases_indptr",
            "element_cases_indices",
        )
    }
    expected = {name: array.copy() for name, array in views.items()}
    for name, array in views.items():
        assert not array.flags.writeable, name
        assert not array.flags.owndata, name
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    # The same memory each time, not a copy.
    assert np.shares_memory(model.mu_0, views["mu_0"])

    del model
    gc.collect()
    for name, array in views.items():
        np.testing.assert_array_equal(array, expected[name])
    assert views["labels"].tolist() == [1, 0, 1]
    assert views["mu_0"].dtype == np.float64
    assert views["feature_map"].dtype == np.uint32


def test_results_are_owned_by_the_caller(paper: tuple[list[list[int]], list[int]]) -> None:
    cases, labels = paper
    model = fit(cases, labels)
    predicted, support, toward, _, _ = model.predict(*to_csr(cases), RULE)
    support[0] = 42.0
    toward[0, 0] = 42.0
    predicted[0] = 7
    again = model.predict(*to_csr(cases), RULE)
    assert again[0].tolist() == labels
    assert again[1][0] != 42.0


# ---- persistence -----------------------------------------------------------------------------


@given(samples(), st.integers(0, 2**63))
def test_bytes_round_trip(sample: tuple[list[list[int]], list[int]], seed: int) -> None:
    cases, labels = sample
    model = fit(cases, labels, epochs=2, seed=seed, order=_core.VisitOrder.shuffled)
    data = model.to_bytes()
    restored = _core.Model.from_bytes(data)
    assert restored.to_bytes() == data
    assert restored.seed == seed
    assert restored.visit_order == _core.VisitOrder.shuffled
    assert restored.epochs == 2
    np.testing.assert_array_equal(restored.mu_1, model.mu_1)
    assert pickle.loads(pickle.dumps(model)).to_bytes() == data


def test_fitting_twice_gives_the_same_bytes(paper: tuple[list[list[int]], list[int]]) -> None:
    assert fit(*paper, seed=5).to_bytes() == fit(*paper, seed=5).to_bytes()
    assert fit(*paper, seed=5).to_bytes() != fit(*paper, seed=6).to_bytes()


def test_save_and_load(paper: tuple[list[list[int]], list[int]], tmp_path) -> None:
    model = fit(*paper)
    path = tmp_path / "model.hcbr"
    model.save(path)
    assert path.read_bytes() == model.to_bytes()
    assert _core.Model.load(path).to_bytes() == model.to_bytes()
    assert _core.Model.load(str(path)).n_elements == 7


# ---- errors ----------------------------------------------------------------------------------


def test_invalid_input_is_a_value_error(paper: tuple[list[list[int]], list[int]]) -> None:
    cases, labels = paper
    indptr, indices = to_csr(cases)
    good = np.asarray(labels, dtype=np.uint8)

    with pytest.raises(ValueError, match="not 0 or 1"):
        _core.Model.fit(indptr, indices, np.asarray([1, 2, 1], dtype=np.uint8))
    with pytest.raises(ValueError, match="size_mismatch"):
        _core.Model.fit(indptr, indices, good[:2])
    with pytest.raises(ValueError, match="indptr must start with 0"):
        _core.Model.fit(indptr + 1, indices, good)
    with pytest.raises(ValueError, match="indptr must not decrease"):
        _core.Model.fit(np.asarray([0, 9, 7, 22], dtype=np.int64), indices, good)
    with pytest.raises(ValueError, match="number of indices"):
        _core.Model.fit(indptr, indices[:-1], good)
    with pytest.raises(ValueError, match="invalid_case"):
        _core.Model.fit(indptr, indices[::-1].copy(), good)
    with pytest.raises(ValueError, match="invalid_argument"):
        _core.Model.fit(np.zeros(1, dtype=np.int64), indices[:0], good[:0])

    model = fit(cases, labels)
    with pytest.raises(ValueError, match="row 1 are not strictly increasing"):
        model.predict(*to_csr([[1, 2], [2, 2]]), RULE)
    with pytest.raises(ValueError, match="strictly increasing"):
        model.explain(np.asarray([3, 1], dtype=np.uint32), RULE)
    with pytest.raises(ValueError, match="invalid_model"):
        _core.Model.from_bytes(b"not a model")
    with pytest.raises(ValueError, match="invalid_model"):
        _core.Model.from_bytes(model.to_bytes()[:-1])
    with pytest.raises(ValueError, match="label must be 0 or 1"):
        model.explain(np.asarray([1], dtype=np.uint32), RULE).mu(2)


def test_a_file_that_cannot_be_read_is_an_os_error(tmp_path) -> None:
    with pytest.raises(OSError, match="nowhere"):
        _core.Model.load(tmp_path / "nowhere.hcbr")


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("eta_0", -0.1),
        ("eta_bar_1", 1.5),
        ("eta_bar_0", float("nan")),
        ("max_unknown_share", 2.0),
        ("otherwise_0", 2),
        ("otherwise_1", -1),
    ],
)
def test_decision_rule_is_validated(option: str, value: float) -> None:
    # The message names the keyword argument, as the caller wrote it.
    with pytest.raises(ValueError, match=rf"^{option}\b|otherwise_0 and otherwise_1"):
        _core.DecisionRule(**{option: value})


def test_version() -> None:
    import hcbr

    assert hcbr.__version__ == _core.version
    assert hcbr.__version__.count(".") == 2


def test_prediction_is_the_same_on_any_number_of_threads() -> None:
    rng = np.random.default_rng(11)
    rows = [np.flatnonzero(rng.random(30) < 0.3) for _ in range(4000)]
    indptr, indices = to_csr(rows)
    labels = rng.integers(0, 2, size=len(rows)).astype(np.uint8)
    model = _core.Model.fit(indptr, indices, labels)
    rule = _core.DecisionRule()
    expected = model.predict(indptr, indices, rule)
    for threads in (2, 5, 0):
        for got, wanted in zip(
            model.predict(indptr, indices, rule, threads), expected, strict=True
        ):
            assert np.array_equal(got, wanted)


def test_the_first_refused_row_is_reported_on_any_number_of_threads() -> None:
    rows = [np.array([1, 2, 3]) for _ in range(6000)]
    indptr, indices = to_csr(rows)
    model = _core.Model.fit(indptr, indices, np.zeros(len(rows), dtype=np.uint8))
    broken = indices.copy()
    for row in (5100, 1500, 3300):  # in three different blocks; 1500 is the first
        broken[3 * row : 3 * row + 3] = [3, 2, 1]
    for threads in (1, 2, 8):
        with pytest.raises(ValueError, match="row 1500 "):
            model.predict(indptr, broken, _core.DecisionRule(), threads)
