from __future__ import annotations

import numpy as np
import pytest
from hypothesis import settings

settings.register_profile("default", deadline=None, max_examples=200)
settings.load_profile("default")


def to_csr(cases: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Cases as the indptr and indices arrays the core takes."""
    indptr = np.zeros(len(cases) + 1, dtype=np.int64)
    np.cumsum([len(case) for case in cases], out=indptr[1:])
    indices = np.fromiter((f for case in cases for f in case), dtype=np.uint32)
    return indptr, indices


@pytest.fixture
def paper() -> tuple[list[list[int]], list[int]]:
    """The worked example of the paper: three cases over seven elements."""
    cases = [[0, 1, 2, 3, 4, 9, 10], [3, 4, 8, 9, 10, 11, 12, 13], [2, 3, 4, 5, 6, 7, 8]]
    return cases, [1, 0, 1]
