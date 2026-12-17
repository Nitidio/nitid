"""Count PyPI downloads of ``nitid`` (or any package) and print them as Markdown tables.

PyPI's web page shows no download counts. Every download is logged into the public
BigQuery table ``bigquery-public-data.pypi.file_downloads`` and services such as
pypistats.org read from it. This tool reads either source:

* ``--source pypistats`` (default): free, no account. Daily totals with and without
  mirrors, plus breakdowns by operating system and Python version, for about the
  last 180 days.
* ``--source bigquery``: needs a Google Cloud project (``--project``) and ``bq`` signed
  in. Breaks downloads down by month, package version, installer (pip, uv,
  bandersnatch...), operating system, CI flag, or country.

Usage::

    python -m tools.pypi_downloads
    python -m tools.pypi_downloads --source bigquery --project my-gcp-project \\
        --by installer --since 2026-10-01
    python -m tools.pypi_downloads --source bigquery --by version --print-sql

A download is not a user: mirrors, CI runs, scanners and reinstalls all count.
``docs/pypi-downloads.md`` explains how to read the numbers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

PACKAGE = "nitid"
PYPISTATS_URL = "https://pypistats.org/api/packages/{package}/{endpoint}"
BIGQUERY_TABLE = "bigquery-public-data.pypi.file_downloads"

# Each BigQuery breakdown maps to the SQL expression it groups by. Column names follow
# linehaul, the service that loads PyPI's logs into BigQuery.
DIMENSIONS: dict[str, str] = {
    "month": "FORMAT_TIMESTAMP('%Y-%m', timestamp)",
    "version": "file.version",
    "installer": "details.installer.name",
    "system": "details.system.name",
    "ci": "CAST(details.ci AS STRING)",
    "country": "country_code",
}

_PACKAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

Fetcher = Callable[[str], Any]
Runner = Callable[[Sequence[str]], str]
Row = tuple[str, int]


# ── pypistats.org ────────────────────────────────────────────────────────────────────


def _http_json(url: str) -> Any:
    # The URL is always PYPISTATS_URL (fixed https host), never user-supplied.
    request = urllib.request.Request(url, headers={"User-Agent": "nitid-tools"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return json.load(response)


def pypistats_url(package: str, endpoint: str) -> str:
    """Return the pypistats.org API URL for ``endpoint`` (overall, system, python_minor...)."""
    return PYPISTATS_URL.format(package=_check_package(package).lower(), endpoint=endpoint)


def totals_by(data: Mapping[str, Any], key: str) -> dict[str, int]:
    """Sum the ``downloads`` of every row in a pypistats payload, grouped by ``row[key]``.

    Missing or ``None`` keys are reported as ``"unknown"``.
    """
    totals: dict[str, int] = defaultdict(int)
    for row in data.get("data", []):
        label = row.get(key)
        totals["unknown" if label in (None, "null", "") else str(label)] += int(row["downloads"])
    return dict(totals)


def monthly_overall(data: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Return ``{"YYYY-MM": {"with_mirrors": n, "without_mirrors": m}}`` from the overall endpoint."""
    months: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in data.get("data", []):
        months[str(row["date"])[:7]][str(row["category"])] += int(row["downloads"])
    return {month: dict(values) for month, values in sorted(months.items())}


def pypistats_report(package: str, fetch: Fetcher = _http_json) -> str:
    """Build the Markdown report from pypistats.org."""
    overall = fetch(pypistats_url(package, "overall"))
    system = fetch(pypistats_url(package, "system"))
    python = fetch(pypistats_url(package, "python_minor"))

    months = monthly_overall(overall)
    month_rows = [
        (month, values.get("with_mirrors", 0), values.get("without_mirrors", 0))
        for month, values in months.items()
    ]
    totals = (
        "**Total**",
        sum(row[1] for row in month_rows),
        sum(row[2] for row in month_rows),
    )
    parts = [
        f"# PyPI downloads of `{package}` (pypistats.org)",
        "",
        "## By month",
        "",
        markdown_table(("Month", "With mirrors", "Without mirrors"), [*month_rows, totals]),
        "",
        "## By operating system (without mirrors)",
        "",
        markdown_table(("System", "Downloads"), sorted_rows(totals_by(system, "category"))),
        "",
        "## By Python version (without mirrors)",
        "",
        markdown_table(("Python", "Downloads"), sorted_rows(totals_by(python, "category"))),
        "",
        "`unknown`: the client sent no operating system or Python version, so it was not "
        "pip or uv (scanners, browsers, scripts).",
    ]
    return "\n".join(parts) + "\n"


# ── BigQuery ─────────────────────────────────────────────────────────────────────────


def bigquery_sql(
    package: str, by: str, since: dt.date, until: dt.date, table: str = BIGQUERY_TABLE
) -> str:
    """Return the Standard SQL that counts downloads of ``package`` grouped by ``by``.

    The table is partitioned by ``timestamp``: the date filter is what keeps the scan
    (and the bill) small, so it is always present.
    """
    if by not in DIMENSIONS:
        raise ValueError(f"unknown breakdown {by!r}; choose from {', '.join(DIMENSIONS)}")
    if until < since:
        raise ValueError(f"--until ({until}) is before --since ({since})")
    package = _check_package(package)
    return (
        f"SELECT {DIMENSIONS[by]} AS label, COUNT(*) AS downloads\n"
        f"FROM `{table}`\n"
        f"WHERE file.project = '{package.lower()}'\n"
        f"  AND DATE(timestamp) BETWEEN '{since.isoformat()}' AND '{until.isoformat()}'\n"
        "GROUP BY label\n"
        "ORDER BY downloads DESC, label\n"
    )


def bq_command(sql: str, project: str, dry_run: bool = False) -> list[str]:
    """Return the ``bq query`` command line that runs ``sql`` billed to ``project``."""
    command = [
        "bq",
        f"--project_id={project}",
        "query",
        "--use_legacy_sql=false",
        "--format=json",
        "--max_rows=10000",
    ]
    if dry_run:
        command.append("--dry_run")
    return [*command, sql]


def _run(command: Sequence[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout  # noqa: S603


def parse_bq_json(output: str) -> list[Row]:
    """Parse ``bq --format=json`` output into ``(label, downloads)`` rows."""
    rows = json.loads(output) if output.strip() else []
    return [
        ("unknown" if row.get("label") in (None, "") else str(row["label"]), int(row["downloads"]))
        for row in rows
    ]


def bigquery_report(
    package: str,
    by: str,
    since: dt.date,
    until: dt.date,
    project: str,
    run: Runner = _run,
) -> str:
    """Run the BigQuery breakdown and return it as Markdown."""
    rows = parse_bq_json(run(bq_command(bigquery_sql(package, by, since, until), project)))
    total = ("**Total**", sum(count for _, count in rows))
    return (
        f"# PyPI downloads of `{package}` by {by} (BigQuery, {since} to {until})\n\n"
        + markdown_table((by.capitalize(), "Downloads"), [*rows, total])
        + "\n"
    )


# ── Shared helpers ───────────────────────────────────────────────────────────────────


def _check_package(package: str) -> str:
    # The name is interpolated into SQL and a URL, so accept only valid PyPI names.
    if not _PACKAGE_RE.match(package):
        raise ValueError(f"invalid package name: {package!r}")
    return package


def sorted_rows(totals: Mapping[str, int]) -> list[Row]:
    """Rows sorted by downloads (descending), then label."""
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Render a simple Markdown table; numbers get thousands separators."""

    def cell(value: object) -> str:
        return f"{value:,}" if isinstance(value, int) else str(value)

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    fetch: Fetcher = _http_json,
    run: Runner = _run,
    today: dt.date | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--package", default=PACKAGE)
    parser.add_argument("--source", choices=("pypistats", "bigquery"), default="pypistats")
    parser.add_argument("--by", choices=tuple(DIMENSIONS), default="month")
    parser.add_argument("--since", type=dt.date.fromisoformat, help="first day (BigQuery)")
    parser.add_argument("--until", type=dt.date.fromisoformat, help="last day (BigQuery)")
    parser.add_argument("--project", help="Google Cloud project billed for the BigQuery query")
    parser.add_argument("--print-sql", action="store_true", help="print the SQL and stop")
    parser.add_argument(
        "--dry-run", action="store_true", help="ask BigQuery how many bytes it would scan"
    )
    args = parser.parse_args(argv)

    try:
        if args.source == "pypistats":
            sys.stdout.write(pypistats_report(args.package, fetch))
            return 0

        until = args.until or (today or dt.date.today())
        since = args.since or until - dt.timedelta(days=90)
        sql = bigquery_sql(args.package, args.by, since, until)
        if args.print_sql:
            sys.stdout.write(sql)
            return 0
        if not args.project:
            parser.error("--source bigquery needs --project (a Google Cloud project with BigQuery)")
        if args.dry_run:
            sys.stdout.write(run(bq_command(sql, args.project, dry_run=True)))
            return 0
        sys.stdout.write(bigquery_report(args.package, args.by, since, until, args.project, run))
        return 0
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
