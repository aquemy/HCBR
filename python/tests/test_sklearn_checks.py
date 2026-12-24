"""scikit-learn's own checks of what an estimator must do."""

from __future__ import annotations

from sklearn.utils.estimator_checks import parametrize_with_checks

from hcbr import FeatureSetEncoder, HCBRClassifier


@parametrize_with_checks([HCBRClassifier(), FeatureSetEncoder()])
def test_scikit_learn_contract(estimator, check) -> None:
    check(estimator)
