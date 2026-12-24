"""The encoder that turns a table into sets of features."""

from __future__ import annotations

import itertools
import pickle

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hcbr import UNSEEN, FeatureSetEncoder


def rows_of(encoded) -> list[list[int]]:
    return [
        encoded.indices[encoded.indptr[i] : encoded.indptr[i + 1]].tolist()
        for i in range(encoded.shape[0])
    ]


def test_one_feature_per_column_and_value() -> None:
    X = [["red", 1], ["blue", 1], ["red", 2]]
    encoder = FeatureSetEncoder().fit(X)

    assert encoder.n_features_in_ == 2
    assert encoder.categories_ == [["blue", "red"], [1, 2]]
    assert encoder.bin_edges_ == [None, None]
    assert encoder.n_features_out_ == 6
    assert encoder.feature_columns_.tolist() == [0, 0, 1, 1, 0, 1]
    assert encoder.feature_values_ == ["blue", "red", 1, 2, UNSEEN, UNSEEN]
    assert encoder.get_feature_names_out().tolist() == [
        "x0=blue",
        "x0=red",
        "x1=1",
        "x1=2",
        "x0=UNSEEN",
        "x1=UNSEEN",
    ]

    encoded = encoder.transform(X)
    assert encoded.shape == (3, 6)
    assert encoded.dtype == np.bool_
    assert rows_of(encoded) == [[1, 2], [0, 2], [1, 3]]


def test_unseen_values_get_the_reserved_feature_of_their_column() -> None:
    encoder = FeatureSetEncoder().fit([["red", 1], ["blue", 2]])
    encoded = encoder.transform([["green", 1], ["red", 7], ["green", 7]])
    # Ids stay strictly increasing even though an unseen value in column 0 has a larger id
    # than a known value in column 1.
    assert rows_of(encoded) == [[2, 4], [1, 5], [4, 5]]
    assert encoded.has_sorted_indices


def test_a_value_keeps_its_type_whatever_it_arrives_in() -> None:
    # A list that mixes text and numbers must not turn the number 1 into the text "1".
    encoder = FeatureSetEncoder().fit([["red", 1], ["blue", 2]])
    as_list = encoder.transform([["red", 1]])
    as_objects = encoder.transform(np.array([["red", 1]], dtype=object))
    assert rows_of(as_list) == rows_of(as_objects) == [[1, 2]]
    # The text "1" is another value: column 1 never took it.
    assert rows_of(encoder.transform(np.array([["red", "1"]], dtype=object))) == [[1, 5]]


def test_the_same_value_in_two_columns_is_two_features() -> None:
    encoded = FeatureSetEncoder().fit_transform([[1, 1], [1, 2]])
    assert rows_of(encoded) == [[0, 1], [0, 2]]


def test_missing_values_give_no_feature() -> None:
    X = np.array([[1.0, np.nan], [np.nan, 2.0], [np.nan, np.nan]])
    encoder = FeatureSetEncoder().fit(X)
    assert encoder.categories_ == [[1.0], [2.0]]
    assert rows_of(encoder.transform(X)) == [[0], [1], []]

    objects = np.array([["a", None], [None, 3.5], [float("nan"), "b"]], dtype=object)
    encoded = FeatureSetEncoder().fit_transform(objects)
    assert [len(row) for row in rows_of(encoded)] == [1, 1, 1]


def test_values_that_cannot_be_ordered_keep_their_order_of_appearance() -> None:
    X = np.array([["a"], [2], ["a"], [(1, 2)]], dtype=object)
    encoder = FeatureSetEncoder().fit(X)
    assert encoder.categories_ == [["a", 2, (1, 2)]]
    assert rows_of(encoder.transform(X)) == [[0], [1], [0], [2]]


def test_binning_cuts_numeric_columns_with_many_values() -> None:
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=400), rng.integers(0, 3, size=400)])
    encoder = FeatureSetEncoder(n_bins=4).fit(X)

    # Column 0 is cut into four intervals; column 1 has three values and stays categorical.
    assert encoder.categories_[0] is None
    assert encoder.bin_edges_[0].shape == (3,)
    assert encoder.categories_[1] == [0.0, 1.0, 2.0]
    assert encoder.bin_edges_[1] is None
    assert encoder.n_features_out_ == 4 + 3 + 2

    intervals = encoder.feature_values_[:4]
    assert intervals[0][0] == -np.inf
    assert intervals[-1][1] == np.inf
    assert all(a[1] == b[0] for a, b in itertools.pairwise(intervals))

    encoded = encoder.transform(X)
    counts = np.bincount(encoded.indices, minlength=encoder.n_features_out_)
    assert counts[:4].tolist() == [100, 100, 100, 100]
    # Every value lies in the interval it was given, lower end included.
    first = np.array([row[0] for row in rows_of(encoded)])
    for value, feature in zip(X[:, 0], first, strict=True):
        low, high = encoder.feature_values_[feature]
        assert low <= value < high

    # Values beyond the range seen in training fall in the outer intervals.
    assert rows_of(encoder.transform([[-1e9, 0.0], [1e9, 0.0]])) == [[0, 4], [3, 4]]
    assert "x0 in [-inf, " in encoder.get_feature_names_out()[0]


def test_binning_handles_text_in_a_binned_column() -> None:
    X = np.array([[float(i)] for i in range(10)], dtype=object)
    encoder = FeatureSetEncoder(n_bins=2).fit(X)
    assert encoder.bin_edges_[0] is not None
    # Text where numbers were learned: nothing like it was seen.
    assert rows_of(encoder.transform(np.array([["many"]], dtype=object))) == [[2]]


@pytest.mark.parametrize("n_bins", [0, 1, -3, 2.5, True, "4"])
def test_invalid_n_bins(n_bins: object) -> None:
    with pytest.raises(ValueError, match="n_bins must be None or an integer of at least 2"):
        FeatureSetEncoder(n_bins=n_bins).fit([[1.0], [2.0]])


def test_feature_names() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"sky": ["sunny", "rain"], "wind": [0, 1]})
    encoder = FeatureSetEncoder().fit(frame)
    assert encoder.get_feature_names_out().tolist() == [
        "sky=rain",
        "sky=sunny",
        "wind=0",
        "wind=1",
        "sky=UNSEEN",
        "wind=UNSEEN",
    ]
    assert encoder.get_feature_names_out(["a", "b"])[0] == "a=rain"
    with pytest.raises(ValueError, match="1 names for 2 columns"):
        encoder.get_feature_names_out(["a"])


def test_pickle() -> None:
    encoder = FeatureSetEncoder(n_bins=3).fit([[0.1, "a"], [0.5, "b"], [0.9, "a"], [0.7, "c"]])
    restored = pickle.loads(pickle.dumps(encoder))
    X = [[0.2, "b"], [5.0, "z"]]
    assert rows_of(restored.transform(X)) == rows_of(encoder.transform(X))
    assert restored.feature_values_[-1] is UNSEEN


cells = st.one_of(st.integers(-3, 3), st.sampled_from(["a", "b", "c"]), st.none())
tables = st.integers(1, 4).flatmap(
    lambda width: st.lists(st.lists(cells, min_size=width, max_size=width), min_size=1, max_size=12)
)


@given(tables, tables)
def test_encoding_is_faithful(train: list[list[object]], test: list[list[object]]) -> None:
    width = len(train[0])
    test = [row for row in test if len(row) == width] or train
    encoder = FeatureSetEncoder().fit(np.array(train, dtype=object))
    encoded = encoder.transform(np.array(test, dtype=object))

    assert encoded.shape == (len(test), encoder.n_features_out_)
    for row, features in zip(test, rows_of(encoded), strict=True):
        # Strictly increasing ids, one per cell that holds a value.
        assert features == sorted(set(features))
        assert len(features) == sum(cell is not None for cell in row)
        # Each id decodes to the cell it came from.
        decoded = {(int(encoder.feature_columns_[f]), encoder.feature_values_[f]) for f in features}
        seen = [{r[j] for r in train if r[j] is not None} for j in range(width)]
        expected = {
            (j, cell if cell in seen[j] else UNSEEN)
            for j, cell in enumerate(row)
            if cell is not None
        }
        assert decoded == expected


def test_any_nan_is_missing_not_only_numpy_s() -> None:
    encoder = FeatureSetEncoder().fit(np.array([["a", 1.5], ["b", 2.5]], dtype=object))
    fresh = float("nan")  # another object than numpy.nan
    encoded = encoder.transform(np.array([["a", fresh], [fresh, 2.5], [None, 9.0]], dtype=object))
    assert rows_of(encoded) == [[0], [3], [5]]


def test_numbers_match_across_numeric_types() -> None:
    encoder = FeatureSetEncoder().fit(np.array([[1], [2], [4]]))
    # 2.0 is the value 2; 3.0 and 2.5 were never seen; NaN is missing.
    encoded = encoder.transform(np.array([[2.0], [3.0], [2.5], [np.nan], [4.0]]))
    assert rows_of(encoded) == [[1], [3], [3], [], [2]]
    assert rows_of(encoder.transform(np.array([[True], [False]]))) == [[0], [3]]


def test_text_and_numbers_never_match() -> None:
    numbers = FeatureSetEncoder().fit(np.array([[1], [2]]))
    assert rows_of(numbers.transform(np.array([["1"], ["2"]]))) == [[2], [2]]
    text = FeatureSetEncoder().fit(np.array([["1"], ["2"]]))
    assert rows_of(text.transform(np.array([[1], [2]]))) == [[2], [2]]
    assert rows_of(text.transform(np.array([["2"], ["10"], ["1"]]))) == [[1], [2], [0]]


typed_tables = st.one_of(
    st.lists(st.lists(st.integers(-4, 4), min_size=3, max_size=3), min_size=1, max_size=15).map(
        lambda rows: np.array(rows, dtype=np.int64)
    ),
    st.lists(
        st.lists(st.sampled_from([0.0, 0.5, 1.0, -2.0, np.nan]), min_size=3, max_size=3),
        min_size=1,
        max_size=15,
    ).map(lambda rows: np.array(rows, dtype=np.float64)),
    st.lists(
        st.lists(st.sampled_from(["", "a", "b", "ab", "é", "10", "9"]), min_size=3, max_size=3),
        min_size=1,
        max_size=15,
    ).map(lambda rows: np.array(rows, dtype=np.str_)),
)


@given(typed_tables, typed_tables)
def test_typed_arrays_encode_like_arrays_of_objects(train: np.ndarray, test: np.ndarray) -> None:
    # The dictionary path, taken for arrays of objects, is the reference; the vectorised path,
    # taken for typed arrays, must give the same features. Every pair of types is tried, so
    # this also covers a column that changes type between fit and transform.
    typed = FeatureSetEncoder().fit(train)
    reference = FeatureSetEncoder().fit(train.astype(object))
    assert typed.categories_ == reference.categories_
    assert typed.feature_values_ == reference.feature_values_
    expected = rows_of(reference.transform(test.astype(object)))
    assert rows_of(typed.transform(test)) == expected
    assert rows_of(typed.transform(test.astype(object))) == expected
    assert rows_of(reference.transform(test)) == expected
