"""Run the examples in the README and the API reference as printed."""

import re
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs/api/reference").rglob("*.rst"))]
MARKDOWN = re.compile(r"^ *```python\n(.*?)^ *```", re.S | re.M)
RST = re.compile(r"code-block:: python\n\n((?: {4}.*\n|\n)+)")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_examples_run(page: Path):
    pattern = MARKDOWN if page.suffix == ".md" else RST
    blocks = pattern.findall(page.read_text(encoding="utf-8"))
    assert blocks
    for block in blocks:
        exec(dedent(block), {"__name__": "example"})
