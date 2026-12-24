"""The type stub of the compiled module is generated, and committed so that type checkers see it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import hcbr


def test_committed_stub_matches_the_module(tmp_path: Path) -> None:
    pytest.importorskip("nanobind")
    committed = Path(hcbr.__file__).with_name("_core.pyi")
    if not committed.exists():
        pytest.skip("the package is installed without its sources")
    generated = tmp_path / "_core.pyi"
    subprocess.run(
        [sys.executable, "-m", "nanobind.stubgen", "-m", "hcbr._core", "-o", str(generated), "-q"],
        check=True,
    )
    assert committed.read_text() == generated.read_text(), (
        "python/hcbr/_core.pyi is out of date; regenerate it with\n"
        "  python -m nanobind.stubgen -m hcbr._core -o python/hcbr/_core.pyi"
    )
