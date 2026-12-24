"""The examples in the docstrings run and print what they say."""

from __future__ import annotations

import doctest
from types import ModuleType

import pytest

import hcbr._classifier
import hcbr._encoding


@pytest.mark.parametrize("module", [hcbr._classifier, hcbr._encoding], ids=lambda m: m.__name__)
def test_docstring_examples(module: ModuleType) -> None:
    results = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert results.attempted > 0
    assert results.failed == 0
