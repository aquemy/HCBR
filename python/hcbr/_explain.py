"""What an explanation of a prediction is made of."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Contribution:
    """The part one element of the partition plays in the support of a case.

    Attributes
    ----------
    features : tuple
        The features the element is made of. A feature is a column (name or index) when the
        model was fitted on the non-zero pattern of the data, and a ``(column, value)`` pair
        when it was fitted on values.
    shared : int
        How many features of the case lie in the element.
    weight : float
        ``shared`` divided by the number of features of the case.
    strength : tuple of float
        Strength of the element toward ``classes_[0]`` and ``classes_[1]``.
    value : float
        ``weight * (strength[1] - strength[0])``. Positive speaks for ``classes_[1]``. Over
        all the contributions of a case the values sum to its support.
    n_cases : tuple of int
        Training cases of ``classes_[0]`` and of ``classes_[1]`` that contain the element.
    """

    features: tuple[Any, ...]
    shared: int
    weight: float
    strength: tuple[float, float]
    value: float
    n_cases: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Neighbor:
    """A training case that has elements in common with an explained case.

    Attributes
    ----------
    index : int
        Row of the case in the training data.
    label : object
        Its class.
    shared : float
        Share of the explained case that lies in elements this training case contains,
        between 0 and 1.
    """

    index: int
    label: Any
    shared: float


@dataclass(frozen=True, slots=True)
class Explanation:
    """Why a case was classified the way it was.

    Attributes
    ----------
    classes : tuple
        The classes of the model, as in ``classes_``: one when the training set held a single
        class, two otherwise.
    label : object
        The predicted class.
    basis : {"constraint_met", "constraint_not_met", "prevalence_draw"}
        What the prediction rests on: the class the support leans to met its constraint; it
        did not and the answer is the rule's fallback; or the model was not consulted and the
        answer was drawn with the prevalence of the classes.
    support : float
        ``support_toward[1] - support_toward[0]``, the value of ``decision_function``.
    support_toward : tuple of float
        Support toward ``classes_[0]`` and toward ``classes_[1]``.
    n_features : int
        Number of features of the case.
    n_unknown : int
        How many of them occur in no training case.
    contributions : tuple of Contribution
        One per element the case meets, the largest ``abs(value)`` first.
    neighbors : tuple of Neighbor
        The training cases that share the most with the case, the closest first.
    """

    classes: tuple[Any, ...]
    label: Any
    basis: str
    support: float
    support_toward: tuple[float, float]
    n_features: int
    n_unknown: int
    contributions: tuple[Contribution, ...]
    neighbors: tuple[Neighbor, ...]

    def __str__(self) -> str:
        # With a single class there is no class 1: its column shows a dash.
        negative = repr(self.classes[0])
        positive = repr(self.classes[1]) if len(self.classes) > 1 else "-"
        lines = [
            f"predicted {self.label!r} ({self.basis})",
            f"support {self.support:+.6g}  (toward {positive}: {self.support_toward[1]:.6g}, "
            f"toward {negative}: {self.support_toward[0]:.6g})",
            f"{self.n_features} features, {self.n_unknown} unknown to the model, "
            f"{len(self.contributions)} elements met",
        ]
        if self.contributions:
            in_positive = f"in {positive}"
            in_negative = f"in {negative}"
            width = max(len(in_positive), len(in_negative), 7)
            lines.append("")
            lines.append(
                f"{'contribution':>12}  {'weight':>7}  {in_positive:>{width}}  "
                f"{in_negative:>{width}}  features"
            )
            lines.extend(
                f"{c.value:>+12.6g}  {c.weight:>7.4f}  {c.n_cases[1]:>{width}}  "
                f"{c.n_cases[0]:>{width}}  " + ", ".join(_show(feature) for feature in c.features)
                for c in self.contributions
            )
        if self.neighbors:
            lines.append("")
            lines.append("nearest training cases (share of this case they have in common)")
            lines.extend(
                f"  row {n.index:<8} {n.label!r:<12} {n.shared:.4f}" for n in self.neighbors
            )
        return "\n".join(lines)


def _show(feature: Any) -> str:
    if isinstance(feature, tuple) and len(feature) == 2:
        column, value = feature
        if isinstance(column, int):
            column = f"x{column}"  # an unnamed column, as FeatureSetEncoder names it
        if isinstance(value, tuple) and len(value) == 2:
            return f"{column} in [{value[0]:.6g}, {value[1]:.6g})"
        return f"{column}={value!r}" if isinstance(value, str) else f"{column}={value}"
    return str(feature)
