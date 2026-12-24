"""Turning a table into sets of features."""

from __future__ import annotations

import itertools
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class _Unseen:
    """The value of a feature that stands for "a value this column never took in training"."""

    _instance: _Unseen | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance  # type: ignore[return-value]

    def __repr__(self) -> str:
        return "UNSEEN"

    def __reduce__(self) -> str:
        return "UNSEEN"


UNSEEN = _Unseen()


_NO_TARGET = "no_validation"  # what scikit-learn's validate_data takes for "there is no y"


def validate_table(
    estimator: Any, X: Any, *, reset: bool, y: Any = _NO_TARGET, **options: Any
) -> Any:
    """Validate ``X`` (and ``y`` when given) for an estimator that takes values of any type.

    NumPy turns a list that mixes numbers and text into an array of text, in which the number
    1 and the text "1" are the same value. Such input is read again as an array of objects, so
    that a value keeps its type and means the same thing whatever it arrives with.
    """
    options = {"dtype": None, "ensure_all_finite": "allow-nan", "reset": reset, **options}
    with_target = not (isinstance(y, str) and y == _NO_TARGET)
    result = validate_data(estimator, X, y, **options)
    validated = result[0] if with_target else result
    if not hasattr(X, "dtype") and not sp.issparse(validated) and validated.dtype.kind in "US":
        result = validate_data(estimator, X, y, **{**options, "dtype": object})
    return result


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and value != value)


_NUMERIC = "fiub"  # the kinds of dtype whose values NumPy compares the way Python does


def _cells(column: npt.NDArray[Any]) -> list[Any]:
    """Return the cells of a column as Python objects."""
    # A column of a table is a strided view; NumPy converts text much faster from a
    # contiguous copy.
    cells: list[Any] = np.ascontiguousarray(column).tolist()
    return cells


def _missing(column: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Cells that hold no value: NaN and None."""
    if column.dtype.kind == "f":
        return np.isnan(column)
    if column.dtype.kind == "O":
        return np.fromiter(map(_is_missing, column.tolist()), dtype=np.bool_, count=column.size)
    return np.zeros(column.shape[0], dtype=np.bool_)


def _as_numbers(values: npt.NDArray[Any]) -> npt.NDArray[np.float64] | None:
    """Return the values as floats, or None when they are not all numbers."""
    if values.dtype.kind in "fiub":
        return values.astype(np.float64)
    if values.dtype.kind == "O" and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        for v in values
    ):
        return values.astype(np.float64)
    return None


def _distinct(values: npt.NDArray[Any]) -> list[Any]:
    """Return the distinct values, sorted if comparable and in order of appearance if not.

    Missing values are left out.
    """
    if values.dtype.kind in _NUMERIC:
        return list(np.unique(values[~_missing(values)]).tolist())
    # One pass in C over the column, then Python only on the distinct values.
    seen = [v for v in dict.fromkeys(_cells(values)) if not _is_missing(v)]
    try:
        return sorted(seen)
    except TypeError:
        return seen


# What the lookup of a column answers for a cell that gives no feature, and for a value it
# does not hold.
_NO_FEATURE = -1
_NOT_FOUND = -2


class FeatureSetEncoder(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Encode a table as sets of features: one feature per (column, value).

    A row becomes the set of the ``(column, value)`` pairs it holds, which is the input
    :class:`HCBRClassifier` works on. Nothing is assumed about the values: numbers, strings and
    other hashable objects are all categories, and two cells give the same feature only when
    they are in the same column and equal.

    A missing value (NaN or None) gives no feature: the row is simply a smaller set.

    A value that a column never took in the data the encoder was fitted on is encoded as one
    reserved feature per column. No training case contains it, so a model sees it as a feature
    it knows nothing about.

    Parameters
    ----------
    n_bins : int or None, default=None
        When set, a column of numbers with more than ``n_bins`` distinct values is cut into
        at most ``n_bins`` intervals holding about the same number of training rows, and the
        feature is the interval. Other columns are left as categories. When None, every
        distinct number is its own category, which only suits columns with few distinct values.

    Attributes
    ----------
    n_features_in_ : int
        Number of columns seen during ``fit``.
    feature_names_in_ : ndarray of str
        Names of the columns, when ``fit`` was given a data frame with string column names.
    n_features_out_ : int
        Number of features: one per (column, value) or (column, interval) seen in training,
        then one "unseen value" feature per column.
    categories_ : list
        For each column, its categories in feature order, or None when the column is binned.
    bin_edges_ : list
        For each column, the inner edges of its intervals, or None when it is not binned.
    feature_columns_ : ndarray of int
        Column of each feature.
    feature_values_ : list
        Value of each feature: a category, a ``(low, high)`` pair for an interval (``low``
        included, ``high`` excluded, infinite at both ends of the range), or ``UNSEEN``.

    Examples
    --------
    >>> from hcbr import FeatureSetEncoder
    >>> encoder = FeatureSetEncoder().fit([["red", 1], ["blue", 1], ["red", 2]])
    >>> encoder.transform([["blue", 2], ["green", 1]]).toarray().astype(int)
    array([[1, 0, 0, 1, 0, 0],
           [0, 0, 1, 0, 1, 0]])
    >>> encoder.get_feature_names_out()
    array(['x0=blue', 'x0=red', 'x1=1', 'x1=2', 'x0=UNSEEN', 'x1=UNSEEN'],
          dtype=object)
    """

    def __init__(self, *, n_bins: int | None = None) -> None:
        self.n_bins = n_bins

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: ARG002
        """Learn the categories and the intervals of each column.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The table. Any dtype.
        y : ignored

        Returns
        -------
        self
        """
        if self.n_bins is not None and (
            isinstance(self.n_bins, bool)
            or not isinstance(self.n_bins, (int, np.integer))
            or self.n_bins < 2
        ):
            raise ValueError(
                f"n_bins must be None or an integer of at least 2, got {self.n_bins!r}."
            )
        X = validate_table(self, X, reset=True)
        n_bins = None if self.n_bins is None else int(self.n_bins)

        categories: list[list[Any] | None] = []
        edges: list[npt.NDArray[np.float64] | None] = []
        lookups: list[dict[Any, int] | None] = []
        sorted_values: list[npt.NDArray[Any] | None] = []
        columns: list[int] = []
        values: list[Any] = []
        for j in range(X.shape[1]):
            column = X[:, j]
            numbers = None
            if n_bins is not None:
                numbers = _as_numbers(column[~_missing(column)])
            if n_bins is not None and numbers is not None and np.unique(numbers).size > n_bins:
                inner = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
                cuts = np.unique(np.quantile(numbers, inner))
                categories.append(None)
                edges.append(cuts)
                lookups.append(None)
                sorted_values.append(None)
                bounds = [-np.inf, *cuts.tolist(), np.inf]
                values.extend(itertools.pairwise(bounds))
                columns.extend([j] * (cuts.size + 1))
            else:
                distinct = _distinct(column)
                categories.append(distinct)
                edges.append(None)
                lookup = {value: code for code, value in enumerate(distinct)}
                lookup[None] = _NO_FEATURE
                lookups.append(lookup)
                # The same values as a sorted array, for columns of numbers: NumPy searches
                # those faster than Python looks them up. Text is faster through the dictionary.
                searchable = column.dtype.kind in _NUMERIC and len(distinct) > 0
                sorted_values.append(
                    np.asarray(distinct, dtype=column.dtype) if searchable else None
                )
                values.extend(distinct)
                columns.extend([j] * len(distinct))

        sizes = [
            len(c) if c is not None else e.size + 1  # type: ignore[union-attr]
            for c, e in zip(categories, edges, strict=True)
        ]
        self.categories_ = categories
        self.bin_edges_ = edges
        self._lookups = lookups
        self._sorted = sorted_values
        self._offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        self._n_known = int(self._offsets[-1])
        self.n_features_out_ = self._n_known + X.shape[1]
        self.feature_columns_ = np.asarray([*columns, *range(X.shape[1])], dtype=np.int64)
        self.feature_values_ = [*values, *([UNSEEN] * X.shape[1])]
        return self

    def transform(self, X: Any) -> sp.csr_array:
        """Encode a table.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The table, with the columns ``fit`` saw.

        Returns
        -------
        scipy.sparse.csr_array of bool, shape (n_samples, n_features_out_)
            One row per case; the stored entries of a row are its features.
        """
        check_is_fitted(self)
        X = validate_table(self, X, reset=False)
        n_rows, n_columns = X.shape

        codes = np.empty((n_rows, n_columns), dtype=np.int64)
        for j in range(n_columns):
            codes[:, j] = self._encode_column(j, X[:, j])

        kept = codes >= 0
        indptr = np.concatenate(([0], np.cumsum(kept.sum(axis=1)))).astype(np.int64)
        encoded = sp.csr_array(
            (np.ones(int(indptr[-1]), dtype=np.bool_), codes[kept], indptr),
            shape=(n_rows, self.n_features_out_),
        )
        # An unseen value has a larger id than the known values of the columns after it.
        encoded.sort_indices()
        return encoded

    def _encode_column(self, j: int, column: npt.NDArray[Any]) -> npt.NDArray[np.int64]:
        """Feature id of each cell of column ``j``; -1 for a cell that gives no feature."""
        unseen = self._n_known + j
        first = self._offsets[j]
        cuts = self.bin_edges_[j]
        if cuts is not None:
            missing = _missing(column)
            numbers = _as_numbers(column[~missing])
            binned = np.full(column.shape[0], _NO_FEATURE, dtype=np.int64)
            # Not numbers at all: nothing like it was seen in training.
            binned[~missing] = (
                unseen if numbers is None else first + np.searchsorted(cuts, numbers, side="right")
            )
            return binned

        known = self._sorted[j]
        if known is not None and column.dtype.kind in _NUMERIC:
            # A binary search over the sorted values, for the whole column at once.
            at = np.minimum(np.searchsorted(known, column), known.size - 1)
            found: npt.NDArray[np.int64] = np.where(known[at] == column, first + at, unseen)
            if column.dtype.kind == "f":
                found[np.isnan(column)] = _NO_FEATURE
            return found

        # One dictionary lookup per cell, in C. Only the values the dictionary does not hold
        # are looked at in Python: they are unseen, unless they are NaN.
        lookup = self._lookups[j]
        assert lookup is not None
        cells = _cells(column)
        local = np.fromiter(
            map(lookup.get, cells, itertools.repeat(_NOT_FOUND)), dtype=np.int64, count=len(cells)
        )
        result: npt.NDArray[np.int64] = np.where(local >= 0, first + local, _NO_FEATURE)
        for i in np.flatnonzero(local == _NOT_FOUND).tolist():
            result[i] = _NO_FEATURE if _is_missing(cells[i]) else unseen
        return result

    def get_feature_names_out(self, input_features: Any = None) -> npt.NDArray[np.object_]:
        """Names of the features, one per column of the output of ``transform``.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Names of the input columns. Defaults to ``feature_names_in_`` when ``fit`` saw
            named columns, and to ``x0``, ``x1``, ... otherwise.

        Returns
        -------
        ndarray of str objects
            ``column=value`` for a category, ``column in [low, high)`` for an interval.
        """
        check_is_fitted(self)
        if input_features is None:
            names = getattr(self, "feature_names_in_", None)
            if names is None:
                names = [f"x{j}" for j in range(self.n_features_in_)]
        else:
            names = list(input_features)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features has {len(names)} names for {self.n_features_in_} columns."
                )
        out = []
        for column, value in zip(self.feature_columns_, self.feature_values_, strict=True):
            if isinstance(value, tuple):
                out.append(f"{names[column]} in [{value[0]:.6g}, {value[1]:.6g})")
            else:
                out.append(f"{names[column]}={value}")
        return np.asarray(out, dtype=object)

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.transformer_tags.preserves_dtype = []
        return tags
