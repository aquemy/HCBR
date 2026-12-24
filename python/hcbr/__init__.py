"""Hypergraph Case-Based Reasoning: a binary classifier for unstructured feature spaces.

Each training case is a set of features. The intersections of these sets partition the
features into elements, and the support for each class is a weighted sum of the strengths of
the elements a case meets. See :class:`HCBRClassifier`.
"""

from ._classifier import HCBRClassifier
from ._core import version as __version__
from ._encoding import UNSEEN, FeatureSetEncoder
from ._explain import Contribution, Explanation, Neighbor

__all__ = [
    "UNSEEN",
    "Contribution",
    "Explanation",
    "FeatureSetEncoder",
    "HCBRClassifier",
    "Neighbor",
    "__version__",
]
