from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from typing import Any

import pytest

from tools.pypi_downloads import (
    bigquery_report,
    bigquery_sql,
    bq_command,
    main,
    markdown_table,
    monthly_overall,
    parse_bq_json,
    pypistats_report,
    pypistats_url,
    sorted_rows,
    totals_by,
)

OVERALL = {
    "data": [
        {"category": "with_mirrors", "date": "2026-10-09", "downloads": 100},
        {"category": "without_mirrors", "date": "2026-10-09", "downloads": 30},
        {"category": "with_mirrors", "date": "2026-11-01", "downloads": 50},
        {"category": "without_mirrors", "date": "2026-11-01", "downloads": 5},
        {"category": "with_mirrors", "date": "2026-11-02", "downloads": 7},
    ],
    "package": "nitid",
    "type": "overall_downloads",
}
SYSTEM = {
    "data": [
        {"category": "Linux", "date": "2026-10-09", "downloads": 4},
        {"category": "null", "date": "2026-10-09", "downloads": 20},
        {"category": "Linux", "date": "2026-10-10", "downloads": 6},
        {"category": "Darwin", "date": "2026-10-10", "downloads": 5},
    ]
}
PYTHON = {"data": [{"category": "3.12", "date": "2026-10-09", "downloads": 9}]}

D1, D2 = dt.date(2026, 10, 1), dt.date(2026, 12, 13)


def fake_fetch(url: str) -> Any:
    return {"overall": OVERALL, "system": SYSTEM, "python_minor": PYTHON}[url.rsplit("/", 1)[1]]


# ── pypistats ────────────────────────────────────────────────────────────────────────


def test_pypistats_url_lowercases_the_package() -> None:
    assert pypistats_url("Nitid", "overall") == "https://pypistats.org/api/packages/nitid/overall"


def test_monthly_overall_sums_days_per_month_and_category() -> None:
    assert monthly_overall(OVERALL) == {
        "2026-10": {"with_mirrors": 100, "without_mirrors": 30},
        "2026-11": {"with_mirrors": 57, "without_mirrors": 5},
    }


def test_totals_by_maps_null_to_unknown() -> None:
    assert totals_by(SYSTEM, "category") == {"Linux": 10, "unknown": 20, "Darwin": 5}


def test_totals_by_handles_missing_data() -> None:
    assert totals_by({}, "category") == {}


def test_pypistats_report_has_every_section_and_totals() -> None:
    report = pypistats_report("nitid", fake_fetch)
    assert "# PyPI downloads of `nitid` (pypistats.org)" in report
    assert "| 2026-10 | 100 | 30 |" in report
    assert "| **Total** | 157 | 35 |" in report
    # Sorted by downloads, unknown first because it is the largest.
    assert report.index("| unknown | 20 |") < report.index("| Linux | 10 |")
    assert "| 3.12 | 9 |" in report


# ── BigQuery ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("by", "expression"),
    [
        ("month", "FORMAT_TIMESTAMP('%Y-%m', timestamp)"),
        ("version", "file.version"),
        ("installer", "details.installer.name"),
        ("system", "details.system.name"),
        ("ci", "CAST(details.ci AS STRING)"),
        ("country", "country_code"),
    ],
)
def test_bigquery_sql_groups_by_each_dimension(by: str, expression: str) -> None:
    sql = bigquery_sql("nitid", by, D1, D2)
    assert sql.startswith(f"SELECT {expression} AS label, COUNT(*) AS downloads")
    assert "FROM `bigquery-public-data.pypi.file_downloads`" in sql


def test_bigquery_sql_always_filters_the_partition_and_project() -> None:
    sql = bigquery_sql("Nitid", "month", D1, D2)
    assert "WHERE file.project = 'nitid'" in sql
    assert "DATE(timestamp) BETWEEN '2026-10-01' AND '2026-12-13'" in sql


@pytest.mark.parametrize(
    ("package", "by", "since", "until", "message"),
    [
        ("nitid", "weather", D1, D2, "unknown breakdown"),
        ("nitid", "month", D2, D1, "before --since"),
        ("nitid'; DROP TABLE x; --", "month", D1, D2, "invalid package name"),
        ("", "month", D1, D2, "invalid package name"),
    ],
)
def test_bigquery_sql_rejects_bad_input(
    package: str, by: str, since: dt.date, until: dt.date, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        bigquery_sql(package, by, since, until)


def test_bq_command_bills_the_project_and_can_dry_run() -> None:
    command = bq_command("SELECT 1", "my-project", dry_run=True)
    assert command[:3] == ["bq", "--project_id=my-project", "query"]
    assert "--use_legacy_sql=false" in command and "--format=json" in command
    assert "--dry_run" in command and command[-1] == "SELECT 1"
    assert "--dry_run" not in bq_command("SELECT 1", "my-project")


def test_parse_bq_json_reads_string_counts_and_null_labels() -> None:
    output = json.dumps([{"label": "pip", "downloads": "12"}, {"label": None, "downloads": "3"}])
    assert parse_bq_json(output) == [("pip", 12), ("unknown", 3)]
    assert parse_bq_json("") == []


def test_bigquery_report_runs_bq_and_adds_a_total() -> None:
    calls: list[Sequence[str]] = []

    def run(command: Sequence[str]) -> str:
        calls.append(command)
        return json.dumps(
            [{"label": "uv", "downloads": "1500"}, {"label": "pip", "downloads": "2"}]
        )

    report = bigquery_report("nitid", "installer", D1, D2, "proj", run)
    assert calls[0][1] == "--project_id=proj"
    assert "| uv | 1,500 |" in report
    assert "| **Total** | 1,502 |" in report


# ── Helpers ──────────────────────────────────────────────────────────────────────────


def test_sorted_rows_orders_by_count_then_label() -> None:
    assert sorted_rows({"b": 1, "a": 1, "c": 5}) == [("c", 5), ("a", 1), ("b", 1)]


def test_markdown_table_formats_ints_with_separators() -> None:
    assert markdown_table(("A", "B"), [("x", 1234)]) == "| A | B |\n|---|---|\n| x | 1,234 |"


# ── CLI ──────────────────────────────────────────────────────────────────────────────


def test_main_defaults_to_pypistats(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([], fetch=fake_fetch) == 0
    assert "(pypistats.org)" in capsys.readouterr().out


def test_main_print_sql_needs_no_project(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--source", "bigquery", "--by", "version", "--print-sql"], today=D2) == 0
    out = capsys.readouterr().out
    # Default window is the last 90 days.
    assert "BETWEEN '2026-09-14' AND '2026-12-13'" in out
    assert "file.version AS label" in out


def test_main_bigquery_without_project_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--source", "bigquery"])
    assert excinfo.value.code == 2


def test_main_dry_run_passes_the_flag_to_bq(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Sequence[str]] = []

    def run(command: Sequence[str]) -> str:
        seen.append(command)
        return "Query successfully validated. This query will process 1234 bytes.\n"

    argv = ["--source", "bigquery", "--project", "p", "--dry-run"]
    assert main(argv, run=run, today=D2) == 0
    assert "--dry_run" in seen[0]
    assert "1234 bytes" in capsys.readouterr().out


def test_main_bigquery_prints_the_report(capsys: pytest.CaptureFixture[str]) -> None:
    def run(command: Sequence[str]) -> str:
        return json.dumps([{"label": "2026-11", "downloads": "7"}])

    argv = ["--source", "bigquery", "--project", "p", "--since", "2026-11-01"]
    assert main(argv, run=run, today=D2) == 0
    assert "| 2026-11 | 7 |" in capsys.readouterr().out


def test_main_reports_value_errors_with_exit_code_2(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--source", "bigquery", "--print-sql", "--package", "bad name"]
    assert main(argv) == 2
    assert "invalid package name" in capsys.readouterr().err
