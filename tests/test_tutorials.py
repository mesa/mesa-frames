"""Run the tutorials."""

import runpy
from pathlib import Path

import pytest

TUTORIALS = sorted((Path(__file__).parents[1] / "docs/general/tutorials").glob("*.py"))


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda path: path.stem)
def test_tutorial_runs(path: Path):
    pytest.importorskip("mesa")
    pytest.importorskip("numba")
    runpy.run_path(str(path))
