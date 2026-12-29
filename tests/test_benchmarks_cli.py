from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("typer", reason="needs the docs dependencies")

from typer.testing import CliRunner

from benchmarks import cli

runner = CliRunner()


def test_benchmarks_cli_runs_minimal(tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "--models",
            "all",
            "--agents",
            "10",
            "--steps",
            "1",
            "--repeats",
            "1",
            "--seed",
            "1",
            "--no-save",
            "--no-plot",
            "--results-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Finished benchmarking model boltzmann" in result.stdout
