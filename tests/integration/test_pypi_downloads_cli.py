"""Run ``python -m tools.pypi_downloads`` as a user would, without network access."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.pypi_downloads", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_cli_prints_partition_filtered_sql() -> None:
    result = run_cli(
        "--source", "bigquery", "--by", "installer", "--since", "2026-10-01", "--until",
        "2026-10-31", "--print-sql",
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "details.installer.name AS label" in result.stdout
    assert "DATE(timestamp) BETWEEN '2026-10-01' AND '2026-10-31'" in result.stdout


def test_cli_rejects_reversed_dates() -> None:
    result = run_cli(
        "--source", "bigquery", "--since", "2026-12-01", "--until", "2026-11-01", "--print-sql"
    )
    assert result.returncode == 2
    assert "before --since" in result.stderr


def test_cli_help_mentions_both_sources() -> None:
    result = run_cli("--help")
    assert result.returncode == 0
    assert "pypistats" in result.stdout and "bigquery" in result.stdout
