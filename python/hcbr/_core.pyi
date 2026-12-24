"""Hypergraph Case-Based Reasoning: the compiled core."""

import enum
import os
from typing import Annotated

import numpy
from numpy.typing import NDArray


version: str = '0.2.0'

NO_ELEMENT: int = 4294967295

class SupportPolicy(enum.Enum):
    """The cases an element's intrinsic strength is summed over."""

    all_cases = 0
    """Every case that contains the element."""

    same_class = 1
    """Only the cases of the class the strength is toward."""

class VisitOrder(enum.Enum):
    """The order in which an epoch visits the cases."""

    as_given = 0

    shuffled = 1

class Basis(enum.Enum):
    """What a prediction rests on."""

    constraint_met = 0
    """The class the support leans to met its constraint."""

    constraint_not_met = 1
    """It did not; the answer is the rule's fallback."""

    prevalence_draw = 2
    """The model was not consulted; the answer was drawn with the prevalence."""

class DecisionRule:
    """The hyper-parameters of the decision rule."""

    def __init__(self, *, eta_0: float = 0.0, eta_1: float = 0.0, eta_bar_0: float = 0.0, eta_bar_1: float = 0.0, otherwise_0: int = 0, otherwise_1: int = 1, min_known: int = 1, max_unknown_share: float = 1.0) -> None: ...

class Explanation:
    """
    A prediction and the contribution of every element behind it. The arrays have one entry per element, the largest contribution first.
    """

    @property
    def label(self) -> int: ...

    @property
    def basis(self) -> Basis: ...

    @property
    def support(self) -> float: ...

    @property
    def support_toward(self) -> tuple[float, float]: ...

    @property
    def n_features(self) -> int: ...

    @property
    def n_unknown(self) -> int: ...

    @property
    def elements(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,))]: ...

    @property
    def shared(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,))]: ...

    @property
    def weights(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]: ...

    @property
    def values(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]: ...

    def mu(self, label: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]:
        """The strength of each element toward class `label`."""

    def cases(self, label: int) -> Annotated[NDArray[numpy.uint64], dict(shape=(None,))]:
        """The training cases of class `label` that contain each element."""

class Model:
    """A fitted model. Immutable."""

    @staticmethod
    def fit(indptr: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], indices: Annotated[NDArray[numpy.uint32], dict(shape=(None,), order='C', device='cpu', writable=False)], labels: Annotated[NDArray[numpy.uint8], dict(shape=(None,), order='C', device='cpu', writable=False)], *, support: SupportPolicy = SupportPolicy.all_cases, epochs: int = 1, order: VisitOrder = VisitOrder.as_given, seed: int = 0, threads: int = 1) -> Model:
        """
        Fits a model on cases given as the `indptr` and `indices` arrays of a CSR matrix (ids strictly increasing in each row) and one 0/1 label per case. The strengths are computed on up to `threads` threads (0: one per hardware thread); the model does not depend on their number.
        """

    def predict(self, indptr: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], indices: Annotated[NDArray[numpy.uint32], dict(shape=(None,), order='C', device='cpu', writable=False)], rule: DecisionRule, threads: int = 1) -> tuple[Annotated[NDArray[numpy.uint8], dict(shape=(None,))], Annotated[NDArray[numpy.float64], dict(shape=(None,))], Annotated[NDArray[numpy.float64], dict(shape=(None, 2))], Annotated[NDArray[numpy.uint64], dict(shape=(None,))], Annotated[NDArray[numpy.uint8], dict(shape=(None,))]]:
        """
        Classifies each row, on up to `threads` threads (0: one per hardware thread). Returns `(labels, support, support_toward, n_unknown, basis)`, one entry per row; `support_toward` has one column per class. The answers do not depend on `threads`.
        """

    def explain(self, features: Annotated[NDArray[numpy.uint32], dict(shape=(None,), order='C', device='cpu', writable=False)], rule: DecisionRule) -> Explanation:
        """Explains the prediction for one case."""

    def nearest_cases(self, features: Annotated[NDArray[numpy.uint32], dict(shape=(None,), order='C', device='cpu', writable=False)], count: int) -> tuple[Annotated[NDArray[numpy.uint32], dict(shape=(None,))], Annotated[NDArray[numpy.uint8], dict(shape=(None,))], Annotated[NDArray[numpy.float64], dict(shape=(None,))]]:
        """
        The training cases that share the most with a case: `(cases, labels, shared)`.
        """

    @property
    def n_cases(self) -> int: ...

    @property
    def n_elements(self) -> int: ...

    @property
    def n_features(self) -> int:
        """Number of distinct features in the training cases."""

    @property
    def prevalence(self) -> float: ...

    @property
    def support_policy(self) -> SupportPolicy: ...

    @property
    def visit_order(self) -> VisitOrder: ...

    @property
    def epochs(self) -> int: ...

    @property
    def seed(self) -> int: ...

    @property
    def mu_0(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), writable=False)]:
        """Strength of each element toward class 0."""

    @property
    def mu_1(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), writable=False)]:
        """Strength of each element toward class 1."""

    @property
    def labels(self) -> Annotated[NDArray[numpy.uint8], dict(shape=(None,), writable=False)]:
        """Label of each training case."""

    @property
    def mistakes_per_epoch(self) -> Annotated[NDArray[numpy.uint64], dict(shape=(None,), writable=False)]: ...

    @property
    def feature_map(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,), writable=False)]:
        """
        Element of each feature id, or NO_ELEMENT for a feature in no training case.
        """

    @property
    def case_elements_indptr(self) -> Annotated[NDArray[numpy.uint64], dict(shape=(None,), writable=False)]: ...

    @property
    def case_elements_indices(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,), writable=False)]: ...

    @property
    def element_features_indptr(self) -> Annotated[NDArray[numpy.uint64], dict(shape=(None,), writable=False)]: ...

    @property
    def element_features_indices(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,), writable=False)]: ...

    @property
    def element_cases_indptr(self) -> Annotated[NDArray[numpy.uint64], dict(shape=(None,), writable=False)]: ...

    @property
    def element_cases_indices(self) -> Annotated[NDArray[numpy.uint32], dict(shape=(None,), writable=False)]: ...

    def to_bytes(self) -> bytes:
        """The model as the bytes of a model file."""

    @staticmethod
    def from_bytes(data: bytes) -> Model: ...

    def save(self, path: str | os.PathLike) -> None: ...

    @staticmethod
    def load(path: str | os.PathLike) -> Model: ...

    def __getstate__(self) -> bytes: ...

    def __setstate__(self, arg: bytes, /) -> None: ...
