"""The scikit-learn estimator."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from hcbr import UNSEEN, Explanation, FeatureSetEncoder, HCBRClassifier, _core

WEATHER = [["sunny", "hot"], ["sunny", "mild"], ["rain", "mild"], ["rain", "cool"]]
OUTCOME = ["stay", "stay", "go", "go"]


def paper_matrix() -> tuple[sp.csr_array, np.ndarray]:
    cases = [[0, 1, 2, 3, 4, 9, 10], [3, 4, 8, 9, 10, 11, 12, 13], [2, 3, 4, 5, 6, 7, 8]]
    X = sp.lil_array((3, 14), dtype=np.int8)
    for i, case in enumerate(cases):
        X[i, case] = 1
    return X.tocsr(), np.array([1, -1, 1])


# ---- fitting and predicting ------------------------------------------------------------------


def test_paper_example_through_the_estimator() -> None:
    X, y = paper_matrix()
    model = HCBRClassifier(random_state=0).fit(X, y)

    assert model.classes_.tolist() == [-1, 1]
    assert model.encoding_ == "pattern"
    assert model.encoder_ is None
    assert model.n_features_in_ == 14
    assert model.n_elements_ == 7
    assert model.n_iter_ == 1
    assert model.mistakes_.tolist() == [0]
    np.testing.assert_allclose(
        model.decision_function(X), [425 / 49203, -7091 / 74976, 1231 / 16401], rtol=1e-12
    )
    assert model.predict(X).tolist() == [1, -1, 1]
    assert model.score(X, y) == 1.0
    assert not hasattr(model, "predict_proba")


def test_table_of_strings() -> None:
    model = HCBRClassifier(random_state=0).fit(WEATHER, OUTCOME)
    assert model.classes_.tolist() == ["go", "stay"]
    assert model.encoding_ == "values"
    assert isinstance(model.encoder_, FeatureSetEncoder)
    assert model.predict(WEATHER).tolist() == OUTCOME
    assert model.predict([["rain", "hot"], ["sunny", "cool"]]).tolist() == ["go", "stay"]
    # Positive support leans to classes_[1].
    assert (model.decision_function(WEATHER) > 0).tolist() == [True, True, False, False]


@pytest.mark.parametrize("container", [sp.csr_array, sp.csr_matrix, sp.csc_array, sp.coo_array])
def test_sparse_containers_agree(container: type) -> None:
    X, y = paper_matrix()
    reference = HCBRClassifier(random_state=0).fit(X, y)
    model = HCBRClassifier(random_state=0).fit(container(X), y)
    assert model.model_.to_bytes() == reference.model_.to_bytes()
    np.testing.assert_array_equal(model.predict(container(X)), reference.predict(X))


def test_sparse_input_is_read_as_its_non_zero_pattern_and_left_untouched() -> None:
    X, y = paper_matrix()
    # The same cases with other values, an explicit zero, a repeated entry and unsorted indices.
    data = np.array([5.0, -2.0, 0.0, 3.0, 1.0, 1.0])
    rows = np.array([0, 0, 0, 1, 1, 1])
    columns = np.array([4, 1, 2, 3, 0, 0])
    messy = sp.coo_array((data, (rows, columns)), shape=(2, 5)).tocsr()
    messy.has_canonical_format = False
    before = (messy.data.copy(), messy.indices.copy(), messy.indptr.copy())

    model = HCBRClassifier(random_state=0).fit(messy, [0, 1])
    clean = sp.csr_array(np.array([[0, 1, 0, 0, 1], [1, 0, 0, 1, 0]]))
    assert (
        model.model_.to_bytes()
        == HCBRClassifier(random_state=0).fit(clean, [0, 1]).model_.to_bytes()
    )
    for mine, original in zip((messy.data, messy.indices, messy.indptr), before, strict=True):
        np.testing.assert_array_equal(mine, original)
    assert y.size == X.shape[0]


def test_encodings() -> None:
    X = np.array([[1, 0, 2], [0, 0, 2], [1, 3, 0], [0, 3, 0]])
    y = [0, 0, 1, 1]

    pattern = HCBRClassifier(encoding="pattern", random_state=0).fit(X, y)
    assert pattern.encoding_ == "pattern"
    assert pattern.model_.n_features == 3  # the three columns
    as_sparse = HCBRClassifier(random_state=0).fit(sp.csr_array(X), y)
    assert pattern.model_.to_bytes() == as_sparse.model_.to_bytes()

    values = HCBRClassifier(encoding="values", random_state=0).fit(X, y)
    assert values.encoding_ == "values"
    assert values.model_.n_features == 6  # two values in each of the three columns
    assert HCBRClassifier(random_state=0).fit(X, y).model_.to_bytes() == values.model_.to_bytes()

    # The encoding is chosen when fitting and applies whatever the container at prediction.
    np.testing.assert_array_equal(values.predict(sp.csr_array(X)), values.predict(X))
    np.testing.assert_array_equal(as_sparse.predict(X), as_sparse.predict(sp.csr_array(X)))
    forced = HCBRClassifier(encoding="values", random_state=0).fit(sp.csr_array(X), y)
    assert forced.model_.to_bytes() == values.model_.to_bytes()


def test_missing_values_give_no_feature() -> None:
    X = np.array([[1.0, np.nan], [1.0, 2.0], [0.0, 2.0], [0.0, np.nan]])
    y = [1, 1, 0, 0]
    model = HCBRClassifier(random_state=0).fit(X, y)
    # Column 1 holds one value, 2.0; column 0 holds two.
    assert model.model_.n_features == 3
    assert np.diff(model.model_.case_elements_indptr).tolist() == [1, 2, 2, 1]
    assert model.predict(X).tolist() == y

    pattern = HCBRClassifier(encoding="pattern", random_state=0).fit(X, y)
    assert np.diff(pattern.model_.case_elements_indptr).tolist() == [1, 2, 1, 0]


def test_unseen_values_are_unknown_features() -> None:
    model = HCBRClassifier(random_state=0).fit(WEATHER, OUTCOME)
    explained = model.explain([["snow", "hot"], ["snow", "freezing"]])
    assert explained[0].n_features == 2
    assert explained[0].n_unknown == 1
    assert explained[1].n_unknown == 2
    # Nothing known: the model is not consulted.
    assert explained[1].basis == "prevalence_draw"
    assert explained[1].support == 0.0
    assert explained[1].contributions == ()
    assert explained[1].neighbors == ()
    assert model.decision_function([["snow", "freezing"]]).tolist() == [0.0]


def test_a_single_class_is_always_predicted() -> None:
    model = HCBRClassifier(random_state=0).fit(WEATHER, ["stay"] * 4)
    assert model.classes_.tolist() == ["stay"]
    assert model.predict(WEATHER).tolist() == ["stay"] * 4
    assert model.predict([["snow", "freezing"]]).tolist() == ["stay"]
    explained = model.explain(WEATHER[:1])[0]
    assert explained.classes == ("stay",)
    assert "'stay'" in str(explained)


def test_decision_rule_parameters() -> None:
    X, y = paper_matrix()
    default = HCBRClassifier(random_state=0).fit(X, y)
    assert default.predict(X).tolist() == [1, -1, 1]

    # classes_[1] must hold the whole support, which it never does: the fallback answers.
    strict = HCBRClassifier(eta_bar_1=1.0, otherwise_1=0, random_state=0).fit(X, y)
    assert strict.predict(X).tolist() == [-1, -1, -1]
    assert [e.basis for e in strict.explain(X)] == [
        "constraint_not_met",
        "constraint_met",
        "constraint_not_met",
    ]
    # The support itself does not depend on the rule.
    np.testing.assert_array_equal(strict.decision_function(X), default.decision_function(X))

    # The rule is read at prediction: it can be changed on a fitted model.
    default.set_params(eta_bar_1=1.0, otherwise_1=0)
    assert default.predict(X).tolist() == [-1, -1, -1]

    # A case needs more known features than it has: a draw.
    cautious = HCBRClassifier(min_known=100, random_state=0).fit(X, y)
    assert {e.basis for e in cautious.explain(X)} == {"prevalence_draw"}


def test_same_random_state_same_model() -> None:
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(60, 5))
    y = rng.integers(0, 2, size=60)
    kwargs = {"order": "shuffled", "epochs": 3}
    a = HCBRClassifier(random_state=7, **kwargs).fit(X, y)
    b = HCBRClassifier(random_state=7, **kwargs).fit(X, y)
    c = HCBRClassifier(random_state=8, **kwargs).fit(X, y)
    assert a.model_.to_bytes() == b.model_.to_bytes()
    assert a.model_.to_bytes() != c.model_.to_bytes()
    assert a.model_.visit_order == _core.VisitOrder.shuffled
    assert a.model_.epochs == 3


def test_support_policies_differ() -> None:
    X, y = paper_matrix()
    all_cases = HCBRClassifier(random_state=0).fit(X, y)
    same_class = HCBRClassifier(support_policy="same_class", random_state=0).fit(X, y)
    np.testing.assert_allclose(
        same_class.decision_function(X), [82 / 1197, -467 / 2736, 45 / 266], rtol=1e-12
    )
    assert not np.allclose(all_cases.decision_function(X), same_class.decision_function(X))


# ---- explanations ----------------------------------------------------------------------------


def test_explanation_of_the_paper_example() -> None:
    X, y = paper_matrix()
    model = HCBRClassifier(random_state=0).fit(X, y)
    explained = model.explain(X[[1]], n_neighbors=2)
    assert len(explained) == 1
    e = explained[0]
    assert isinstance(e, Explanation)
    assert e.classes == (-1, 1)
    assert e.label == -1
    assert e.basis == "constraint_met"
    assert e.support == pytest.approx(-7091 / 74976)
    assert e.support == pytest.approx(e.support_toward[1] - e.support_toward[0])
    assert (e.n_features, e.n_unknown) == (8, 0)

    assert [c.features for c in e.contributions] == [(11, 12, 13), (9, 10), (8,), (3, 4)]
    assert [c.shared for c in e.contributions] == [3, 2, 1, 2]
    assert [c.weight for c in e.contributions] == [0.375, 0.25, 0.125, 0.25]
    assert [c.n_cases for c in e.contributions] == [(1, 0), (1, 1), (1, 1), (1, 2)]
    assert sum(c.value for c in e.contributions) == pytest.approx(e.support)
    top = e.contributions[0]
    assert top.value == pytest.approx(0.375 * (-27 / 142))
    assert top.value == pytest.approx(top.weight * (top.strength[1] - top.strength[0]))

    assert [(n.index, n.label, n.shared) for n in e.neighbors] == [(1, -1, 1.0), (0, 1, 0.5)]
    assert model.explain(X[[1]], n_neighbors=0)[0].neighbors == ()

    text = str(e)
    assert text.splitlines()[0] == "predicted -1 (constraint_met)"
    assert "8 features, 0 unknown to the model, 4 elements met" in text
    assert "11, 12, 13" in text


def test_explanations_name_columns_and_values() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(WEATHER, columns=["sky", "temperature"])
    model = HCBRClassifier(random_state=0).fit(frame, OUTCOME)
    assert model.feature_names_in_.tolist() == ["sky", "temperature"]
    e = model.explain(pd.DataFrame([["rain", "hot"]], columns=["sky", "temperature"]))[0]
    assert {c.features for c in e.contributions} == {(("sky", "rain"),), (("temperature", "hot"),)}
    assert "sky='rain'" in str(e)


def test_explanations_without_column_names() -> None:
    model = HCBRClassifier(random_state=0).fit(WEATHER, OUTCOME)
    e = model.explain([["rain", "hot"]])[0]
    assert {c.features for c in e.contributions} == {((0, "rain"),), ((1, "hot"),)}
    assert e.label == "go"
    assert [n.label for n in e.neighbors] == ["stay", "go", "go"]
    # Shown under the names FeatureSetEncoder gives unnamed columns.
    assert "x0='rain'" in str(e)
    assert "x1='hot'" in str(e)


def test_binned_columns_are_explained_as_intervals() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] > 0).astype(int)
    model = HCBRClassifier(n_bins=4, random_state=0).fit(X, y)
    assert model.n_elements_ == 8
    e = model.explain(X[:1])[0]
    for contribution in e.contributions:
        ((column, (low, high)),) = contribution.features
        assert low <= X[0, column] < high
    assert " in [" in str(e)


# ---- inspection ------------------------------------------------------------------------------


def test_strengths_and_weights_reproduce_the_support() -> None:
    rng = np.random.default_rng(3)
    X = rng.integers(0, 4, size=(80, 6))
    y = rng.integers(0, 2, size=80)
    model = HCBRClassifier(epochs=2, random_state=0).fit(X, y)

    strengths, weights = model.strengths_, model.weights_
    assert strengths.shape == (2, model.n_elements_)
    assert weights.shape == (80, model.n_elements_)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        weights @ (strengths[1] - strengths[0]), model.decision_function(X), rtol=1e-12, atol=1e-15
    )


def test_weights_with_an_empty_case() -> None:
    X = sp.csr_array(np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1]]))
    model = HCBRClassifier(random_state=0).fit(X, [0, 1, 1])
    weights = model.weights_.toarray()
    np.testing.assert_allclose(weights.sum(axis=1), [1.0, 0.0, 1.0])


# ---- the scikit-learn machinery --------------------------------------------------------------


def test_pickle_and_clone() -> None:
    model = HCBRClassifier(epochs=2, n_bins=3, random_state=4).fit(WEATHER, OUTCOME)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.model_.to_bytes() == model.model_.to_bytes()
    assert restored.predict(WEATHER).tolist() == OUTCOME
    assert str(restored.explain(WEATHER[:1])[0]) == str(model.explain(WEATHER[:1])[0])

    fresh = clone(model)
    assert fresh.get_params() == model.get_params()
    assert not hasattr(fresh, "model_")


def test_works_in_cross_validation_and_pipelines() -> None:
    rng = np.random.default_rng(5)
    X = rng.integers(0, 3, size=(120, 4))
    y = (X[:, 0] + X[:, 1] > 2).astype(int)
    scores = cross_val_score(HCBRClassifier(random_state=0), X, y, cv=3)
    assert scores.shape == (3,)
    assert scores.mean() > 0.7

    pipeline = make_pipeline(FeatureSetEncoder(), HCBRClassifier(random_state=0)).fit(X, y)
    direct = HCBRClassifier(random_state=0).fit(X, y)
    np.testing.assert_array_equal(pipeline.predict(X), direct.predict(X))


@pytest.mark.parametrize(
    ("params", "error", "message"),
    [
        ({"support_policy": "sometimes"}, ValueError, "support_policy must be one of"),
        ({"order": "random"}, ValueError, "order must be one of"),
        ({"encoding": "one-hot"}, ValueError, "encoding must be one of"),
        ({"epochs": -1}, ValueError, "epochs must not be negative"),
        ({"epochs": 1.5}, TypeError, "epochs must be an integer"),
        ({"eta_0": -1.0}, ValueError, "eta_0 must be at least 0"),
        ({"eta_bar_1": 2.0}, ValueError, "eta_bar_1 must be between 0 and 1"),
        ({"otherwise_0": 2}, ValueError, "otherwise_0 must be 0 or 1"),
        ({"min_known": -1}, ValueError, "min_known must not be negative"),
        ({"max_unknown_share": 1.5}, ValueError, "max_unknown_share must be between 0 and 1"),
        ({"n_bins": 1}, ValueError, "n_bins must be None or an integer of at least 2"),
    ],
)
def test_invalid_parameters_are_refused_when_fitting(
    params: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        HCBRClassifier(**params).fit(WEATHER, OUTCOME)


def test_more_than_two_classes_are_refused() -> None:
    with pytest.raises(ValueError, match="Only binary classification is supported"):
        HCBRClassifier().fit(WEATHER, ["a", "b", "c", "a"])


def test_wrong_number_of_columns_is_refused() -> None:
    model = HCBRClassifier(random_state=0).fit(WEATHER, OUTCOME)
    with pytest.raises(ValueError, match="features"):
        model.predict([["rain"]])
    with pytest.raises(ValueError, match="n_neighbors must not be negative"):
        model.explain(WEATHER, n_neighbors=-1)


# ---- a known limitation of the training algorithm --------------------------------------------


def test_training_can_stall_on_two_column_tables() -> None:
    """Pins a property of the paper's algorithm, not a goal.

    A misclassified case moves each of its elements by ``w * |net strength|``. A case made of
    two elements of the same size has ``w = 1/2``, which puts an element that spoke for the
    wrong class at a net strength of exactly zero, where the step is zero too: it never moves
    again. On this table one pass leaves the model worse than no training, and further passes
    change nothing.
    """
    rng = np.random.default_rng(0)
    centre = np.where(rng.integers(0, 2, size=200)[:, None] == 1, 3.0, 1.5)
    X = np.round(np.clip(centre + rng.normal(scale=0.9, size=(200, 2)), 0, 5))
    y = (centre[:, 0] == 3.0).astype(int)

    untrained = HCBRClassifier(epochs=0, random_state=0).fit(X, y)
    trained = HCBRClassifier(epochs=1, random_state=0).fit(X, y)
    longer = HCBRClassifier(epochs=30, random_state=0).fit(X, y)

    net = trained.strengths_[1] - trained.strengths_[0]
    assert np.all(untrained.strengths_[1] != untrained.strengths_[0])
    assert np.count_nonzero(net == 0.0) > 0
    assert trained.score(X, y) < untrained.score(X, y)
    # Stalled: the same mistakes in every further pass, and the same strengths.
    assert longer.n_iter_ == 30
    assert len(set(longer.mistakes_[1:].tolist())) == 1
    np.testing.assert_array_equal(longer.strengths_, trained.strengths_)


def test_unseen_sentinel_survives_pickling() -> None:
    assert pickle.loads(pickle.dumps(UNSEEN)) is UNSEEN
    assert repr(UNSEEN) == "UNSEEN"


def test_answers_do_not_depend_on_n_jobs() -> None:
    rng = np.random.default_rng(3)
    # Several blocks of rows for the threads to share, with values unseen in training.
    X = rng.integers(0, 6, size=(5000, 5))
    y = (X[:, 0] + X[:, 1] + rng.integers(0, 3, size=5000) > 6).astype(int)
    X_new = rng.integers(0, 8, size=(4000, 5))
    model = HCBRClassifier(max_unknown_share=0.3, random_state=0).fit(X, y)
    expected_labels = model.predict(X_new)
    expected_support = model.decision_function(X_new)
    for n_jobs in (1, 2, 3, -1):
        model.set_params(n_jobs=n_jobs)
        assert np.array_equal(model.predict(X_new), expected_labels)
        assert np.array_equal(model.decision_function(X_new), expected_support)
    with pytest.raises(ValueError, match="n_jobs == 0"):
        model.set_params(n_jobs=0).predict(X_new)


def test_the_model_does_not_depend_on_n_jobs() -> None:
    rng = np.random.default_rng(8)
    X = rng.integers(0, 40, size=(3000, 6))
    y = (X[:, 0] + rng.integers(0, 20, size=3000) > 30).astype(int)
    expected = HCBRClassifier(random_state=4).fit(X, y).model_.to_bytes()
    for n_jobs in (2, -1):
        assert HCBRClassifier(random_state=4, n_jobs=n_jobs).fit(X, y).model_.to_bytes() == expected
