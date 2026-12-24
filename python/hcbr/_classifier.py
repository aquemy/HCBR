"""The scikit-learn estimator."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from joblib import effective_n_jobs
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted

from . import _core
from ._encoding import FeatureSetEncoder, validate_table
from ._explain import Contribution, Explanation, Neighbor

_SUPPORT_POLICIES = {
    "all_cases": _core.SupportPolicy.all_cases,
    "same_class": _core.SupportPolicy.same_class,
}
_ORDERS = {"given": _core.VisitOrder.as_given, "shuffled": _core.VisitOrder.shuffled}
_ENCODINGS = ("auto", "values", "pattern")
_MAX_FEATURE_ID = 2**32 - 2


def _choice(name: str, value: Any, allowed: Any) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}.")


class HCBRClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Hypergraph Case-Based Reasoning binary classifier.

    A case is a set of features. The training cases, seen as the edges of a hypergraph over
    the features, cut the features into *elements*: groups of features that occur in exactly
    the same training cases. Each element gets a strength toward each class, and the support
    of a new case for a class is the sum of the strengths of the elements it meets, each
    weighted by the share of the case that lies in it.

    The model makes no assumption about the features: no order, no distance, no scale. It is
    explained by construction: a prediction is a sum over elements, and each element is a set
    of features together with the training cases that contain it (see :meth:`explain`).

    Parameters
    ----------
    support_policy : {"all_cases", "same_class"}, default="all_cases"
        The cases an element's strength toward a class is summed over: every case that
        contains the element, or only those of that class. On the seven datasets of
        ``experiments/support_policy`` neither is preferred to the other.
    epochs : int, default=1
        Passes over the training set. In a pass, each case the current strengths misclassify
        moves strength between the classes of its elements. Training stops early after a pass
        without a mistake. More passes are not always better: the best number depends on the
        data, and on some datasets a second pass already lowers the score on held-out cases.
    order : {"given", "shuffled"}, default="given"
        The order in which a pass visits the cases. The result depends on it, sometimes more
        than on the two settings above: when the cases come grouped (many of one class, then
        many of the other), a pass in the order given can do worse than no training. Shuffle
        such data first, or set ``"shuffled"``.
    encoding : {"auto", "values", "pattern"}, default="auto"
        How a row becomes a set of features. ``"pattern"``: the features of a row are its
        columns with a non-zero value. ``"values"``: one feature per (column, value), learned
        from the training data by :class:`FeatureSetEncoder`. ``"auto"``: ``"pattern"`` for
        sparse input and ``"values"`` for arrays and data frames.
    n_bins : int or None, default=None
        With the ``"values"`` encoding, cut each column of numbers with more than ``n_bins``
        distinct values into at most that many intervals. See :class:`FeatureSetEncoder`.
    eta_0, eta_1 : float, default=0.0
        Least support toward ``classes_[0]`` (``classes_[1]``) for a case leaning to that class
        to be given it.
    eta_bar_0, eta_bar_1 : float, default=0.0
        Share of the total support, in [0, 1], that the class a case leans to must hold.
    otherwise_0, otherwise_1 : {0, 1}, default=0 and 1
        Index in ``classes_`` of the answer when a case leans to ``classes_[0]``
        (``classes_[1]``) without meeting the two thresholds above.
    min_known : int, default=1
        Number of features known to the model a case needs for the model to be consulted.
    max_unknown_share : float, default=1.0
        Largest share of features unknown to the model, in [0, 1], for the model to be
        consulted. A case for which the model is not consulted is answered by a draw with the
        prevalence of the classes in the training set; the draw depends only on the case and
        on ``random_state``.
    n_jobs : int or None, default=None
        Threads used to classify and, when fitting, to compute the strengths (building the
        partition and training are sequential). ``None`` means 1 and ``-1`` every processor, as
        elsewhere in scikit-learn. Neither the model nor the answers depend on it.
    random_state : int, RandomState instance or None, default=None
        Seeds the shuffled order and the draws. Pass an int for reproducible results.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels, sorted. Class 0 of the model is ``classes_[0]``.
    n_features_in_ : int
        Number of columns seen during ``fit``.
    feature_names_in_ : ndarray of str
        Names of the columns, when ``fit`` was given a data frame with string column names.
    encoding_ : {"values", "pattern"}
        The encoding in use.
    encoder_ : FeatureSetEncoder or None
        The fitted encoder of the ``"values"`` encoding.
    model_ : hcbr._core.Model
        The fitted model. Its array attributes (``mu_0``, ``mu_1``, ``feature_map``,
        ``case_elements_indptr``, ...) are read-only views of the model's memory.
    n_elements_ : int
        Number of elements of the partition.
    n_iter_ : int
        Number of passes that ran.
    mistakes_ : ndarray of int
        Number of training cases misclassified in each pass.

    Notes
    -----
    There is no ``predict_proba``: the support is not a probability, and the model does not
    estimate one.

    Training is the algorithm of the paper, and it is not guaranteed to converge or to help.
    A misclassified case moves the strength of each of its elements by a step proportional to
    the element's current net strength and to its share ``w`` of the case. An element whose net
    strength is zero therefore never moves again, and a step with ``w = 1/2`` (a case made of
    two elements of the same size, as in any table with two columns) puts an element that
    spoke for the wrong class exactly there. More passes can also lower the accuracy on the
    training set. Compare ``epochs=0`` (no training) with your setting on held-out data.

    ``decision_function`` returns the support itself; ``predict`` applies the decision rule
    to it. With the default rule the two agree (positive support gives ``classes_[1]``),
    except for a case the model is not consulted on.

    References
    ----------
    A. Quemy, "Binary Classification With Hypergraph Case-Based Reasoning", DOLAP 2018.

    Examples
    --------
    >>> from hcbr import HCBRClassifier
    >>> X = [["sunny", "hot"], ["sunny", "mild"], ["rain", "mild"], ["rain", "cool"]]
    >>> y = ["stay", "stay", "go", "go"]
    >>> model = HCBRClassifier().fit(X, y)
    >>> model.predict([["rain", "hot"], ["sunny", "cool"]])
    array(['go', 'stay'], dtype='<U4')
    """

    def __init__(
        self,
        *,
        support_policy: str = "all_cases",
        epochs: int = 1,
        order: str = "given",
        encoding: str = "auto",
        n_bins: int | None = None,
        eta_0: float = 0.0,
        eta_1: float = 0.0,
        eta_bar_0: float = 0.0,
        eta_bar_1: float = 0.0,
        otherwise_0: int = 0,
        otherwise_1: int = 1,
        min_known: int = 1,
        max_unknown_share: float = 1.0,
        n_jobs: int | None = None,
        random_state: Any = None,
    ) -> None:
        self.support_policy = support_policy
        self.epochs = epochs
        self.order = order
        self.encoding = encoding
        self.n_bins = n_bins
        self.eta_0 = eta_0
        self.eta_1 = eta_1
        self.eta_bar_0 = eta_bar_0
        self.eta_bar_1 = eta_bar_1
        self.otherwise_0 = otherwise_0
        self.otherwise_1 = otherwise_1
        self.min_known = min_known
        self.max_unknown_share = max_unknown_share
        self.n_jobs = n_jobs
        self.random_state = random_state

    # ---- fitting -----------------------------------------------------------------------------

    def fit(self, X: Any, y: Any) -> Self:
        """Fit the model.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The training cases. See the ``encoding`` parameter for how a row is read.
        y : array-like of shape (n_samples,)
            The class of each case. At most two distinct values.

        Returns
        -------
        self
        """
        _choice("support_policy", self.support_policy, _SUPPORT_POLICIES)
        _choice("order", self.order, _ORDERS)
        _choice("encoding", self.encoding, _ENCODINGS)
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, (int, np.integer)):
            raise TypeError(f"epochs must be an integer, got {self.epochs!r}.")
        if self.epochs < 0:
            raise ValueError(f"epochs must not be negative, got {self.epochs}.")
        self._rule()  # fails now, not at the first prediction, when the rule is invalid

        X, y = validate_table(self, X, y=y, reset=True, accept_sparse=("csr", "csc", "coo"))
        check_classification_targets(y)
        y_type = type_of_target(y, input_name="y", raise_unknown=True)
        if y_type != "binary":
            raise ValueError(
                f"Only binary classification is supported. The type of the target is {y_type}."
            )
        self.classes_, labels = np.unique(y, return_inverse=True)

        if self.encoding == "auto":
            self.encoding_ = "pattern" if sp.issparse(X) else "values"
        else:
            self.encoding_ = self.encoding
        self.encoder_ = (
            FeatureSetEncoder(n_bins=self.n_bins).fit(self._dense(X))
            if self.encoding_ == "values"
            else None
        )
        indptr, indices = self._cases(X)

        seed = int(check_random_state(self.random_state).randint(0, 2**31 - 1))
        self.model_ = _core.Model.fit(
            indptr,
            indices,
            labels.astype(np.uint8),
            support=_SUPPORT_POLICIES[self.support_policy],
            epochs=int(self.epochs),
            order=_ORDERS[self.order],
            seed=seed,
            threads=self._threads(),
        )
        self.n_elements_ = self.model_.n_elements
        self.mistakes_ = np.array(self.model_.mistakes_per_epoch, dtype=np.int64)
        self.n_iter_ = int(self.mistakes_.size)
        return self

    def _rule(self) -> _core.DecisionRule:
        """Build the decision rule the parameters describe, or raise when they are invalid."""
        for name in ("otherwise_0", "otherwise_1"):
            value = getattr(self, name)
            if isinstance(value, bool) or value not in (0, 1):
                raise ValueError(f"{name} must be 0 or 1, got {value!r}.")
        if isinstance(self.min_known, bool) or not isinstance(self.min_known, (int, np.integer)):
            raise TypeError(f"min_known must be an integer, got {self.min_known!r}.")
        if self.min_known < 0:
            raise ValueError(f"min_known must not be negative, got {self.min_known}.")
        return _core.DecisionRule(
            eta_0=float(self.eta_0),
            eta_1=float(self.eta_1),
            eta_bar_0=float(self.eta_bar_0),
            eta_bar_1=float(self.eta_bar_1),
            otherwise_0=int(self.otherwise_0),
            otherwise_1=int(self.otherwise_1),
            min_known=int(self.min_known),
            max_unknown_share=float(self.max_unknown_share),
        )

    @staticmethod
    def _dense(X: Any) -> npt.NDArray[Any]:
        return X.toarray() if sp.issparse(X) else X  # type: ignore[no-any-return]

    def _cases(self, X: Any) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint32]]:
        """Return the rows of validated data as sets of feature ids, in CSR form."""
        if self.encoding_ == "values":
            assert self.encoder_ is not None
            cases = self.encoder_.transform(self._dense(X))
        elif sp.issparse(X):
            # A copy: the next three calls change the matrix in place.
            cases = sp.csr_array(X, copy=True)
            cases.sum_duplicates()
            cases.eliminate_zeros()
            cases.sort_indices()
        else:
            present = X != 0
            if X.dtype.kind == "f":
                present &= ~np.isnan(X)
            elif X.dtype.kind == "O":
                present &= np.frompyfunc(lambda v: v is not None and v == v, 1, 1)(X).astype(bool)
            cases = sp.csr_array(present)
        if cases.shape[1] > _MAX_FEATURE_ID:
            raise ValueError(f"{cases.shape[1]} features: at most {_MAX_FEATURE_ID} are supported.")
        return (
            np.ascontiguousarray(cases.indptr, dtype=np.int64),
            np.ascontiguousarray(cases.indices, dtype=np.uint32),
        )

    # ---- prediction --------------------------------------------------------------------------

    def _validated(self, X: Any) -> Any:
        check_is_fitted(self)
        return validate_table(self, X, reset=False, accept_sparse=("csr", "csc", "coo"))

    def predict(self, X: Any) -> npt.NDArray[Any]:
        """Classify cases.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The cases.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted class of each case.
        """
        indptr, indices = self._cases(self._validated(X))
        labels = self.model_.predict(indptr, indices, self._rule(), self._threads())[0]
        result: npt.NDArray[Any] = self.classes_[labels]
        return result

    def decision_function(self, X: Any) -> npt.NDArray[np.float64]:
        """Support of each case: toward ``classes_[1]`` minus toward ``classes_[0]``.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The cases.

        Returns
        -------
        ndarray of shape (n_samples,)
            Positive values lean to ``classes_[1]``. Zero for a case that shares no feature
            with the training set.
        """
        indptr, indices = self._cases(self._validated(X))
        support: npt.NDArray[np.float64] = self.model_.predict(
            indptr, indices, self._rule(), self._threads()
        )[1]
        return support

    def _threads(self) -> int:
        """Return the number of threads ``n_jobs`` stands for, by scikit-learn's conventions."""
        return int(effective_n_jobs(self.n_jobs))

    # ---- explanation -------------------------------------------------------------------------

    def explain(self, X: Any, *, n_neighbors: int = 5) -> list[Explanation]:
        """Explain the prediction for each case.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The cases.
        n_neighbors : int, default=5
            Number of nearest training cases to report for each case.

        Returns
        -------
        list of Explanation
            One per case, in order.
        """
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
            raise TypeError(f"n_neighbors must be an integer, got {n_neighbors!r}.")
        if n_neighbors < 0:
            raise ValueError(f"n_neighbors must not be negative, got {n_neighbors}.")
        indptr, indices = self._cases(self._validated(X))
        rule = self._rule()
        model = self.model_
        element_start = model.element_features_indptr
        element_features = model.element_features_indices
        names = self._feature_names()

        explanations = []
        for i in range(indptr.size - 1):
            row = indices[indptr[i] : indptr[i + 1]]
            core = model.explain(row, rule)
            mu = (core.mu(0), core.mu(1))
            cases = (core.cases(0), core.cases(1))
            contributions = tuple(
                Contribution(
                    features=tuple(
                        names(int(f))
                        for f in element_features[element_start[e] : element_start[e + 1]]
                    ),
                    shared=int(shared),
                    weight=float(weight),
                    strength=(float(mu[0][k]), float(mu[1][k])),
                    value=float(value),
                    n_cases=(int(cases[0][k]), int(cases[1][k])),
                )
                for k, (e, shared, weight, value) in enumerate(
                    zip(core.elements, core.shared, core.weights, core.values, strict=True)
                )
            )
            found, found_labels, found_shared = model.nearest_cases(row, int(n_neighbors))
            neighbors = tuple(
                Neighbor(index=int(c), label=self.classes_[label].item(), shared=float(s))
                for c, label, s in zip(found, found_labels, found_shared, strict=True)
            )
            explanations.append(
                Explanation(
                    classes=tuple(c.item() for c in self.classes_),
                    label=self.classes_[core.label].item(),
                    basis=core.basis.name,
                    support=core.support,
                    support_toward=core.support_toward,
                    n_features=core.n_features,
                    n_unknown=core.n_unknown,
                    contributions=contributions,
                    neighbors=neighbors,
                )
            )
        return explanations

    def _feature_names(self) -> Any:
        """Return a function from a feature id to what the feature is, as explanations show it."""
        columns = getattr(self, "feature_names_in_", None)

        def column(j: int) -> Any:
            return j if columns is None else str(columns[j])

        if self.encoder_ is None:
            return column
        feature_columns = self.encoder_.feature_columns_
        feature_values = self.encoder_.feature_values_
        return lambda f: (column(int(feature_columns[f])), feature_values[f])

    # ---- the model, for inspection -----------------------------------------------------------

    @property
    def strengths_(self) -> npt.NDArray[np.float64]:
        """Strength of each element toward each class, of shape (2, n_elements_)."""
        check_is_fitted(self)
        return np.stack([self.model_.mu_0, self.model_.mu_1])

    @property
    def weights_(self) -> sp.csr_array:
        """Weight of each element in each training case, of shape (n_samples, n_elements_).

        ``weights_[i, e]`` is the share of training case ``i`` that element ``e`` makes up, so
        every non-empty row sums to 1 and ``weights_ @ (strengths_[1] - strengths_[0])`` is the
        support of the training cases.
        """
        check_is_fitted(self)
        model = self.model_
        indptr = np.asarray(model.case_elements_indptr, dtype=np.int64)
        indices = np.asarray(model.case_elements_indices, dtype=np.int64)
        sizes = np.diff(np.asarray(model.element_features_indptr, dtype=np.int64))
        in_case = sizes[indices].astype(np.float64)
        case_sizes = np.add.reduceat(in_case, indptr[:-1]) if in_case.size else np.zeros(0)
        counts = np.diff(indptr)
        # reduceat gives a wrong value for an empty row; such a row holds no entry to divide.
        data = in_case / np.repeat(case_sizes[: counts.size], counts)
        return sp.csr_array((data, indices, indptr), shape=(model.n_cases, model.n_elements))

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.classifier_tags.multi_class = False
        # Training can leave the model worse than it found it (see Notes in the class
        # docstring), which happens on the small table scikit-learn's checks train on.
        tags.classifier_tags.poor_score = True
        return tags
