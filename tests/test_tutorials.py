"""Run the tutorials."""

import runpy
from pathlib import Path

import pytest

TUTORIALS = sorted((Path(__file__).parents[1] / "docs/general/tutorials").glob("*.py"))


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda path: path.stem)
def test_tutorial_runs(path: Path):
    pytest.importorskip("mesa")
    if "import njit" in path.read_text(encoding="utf-8"):
        # Numba is often late with support for a new NumPy, which is an ImportError
        pytest.importorskip("numba", exc_type=ImportError)
    runpy.run_path(str(path))
