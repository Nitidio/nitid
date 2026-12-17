# How many people install nitid?

PyPI's own page shows no download counts. This page explains where the numbers come from, what they really measure, and how to get fresh ones with `tools/pypi_downloads.py`.

## The idea in one picture

Think of PyPI as a library with no turnstile at the door. Nobody counts *people*. The library only writes down every book that leaves the building. That log is public: it goes into the Google BigQuery table `bigquery-public-data.pypi.file_downloads`, one row per file downloaded ([PyPI docs](https://docs.pypi.org/api/bigquery/), [Python Packaging guide](https://packaging.python.org/guides/analyzing-pypi-package-downloads/)).

Each row also records who asked, as far as the client says: the installer (pip, uv, or a mirror tool such as bandersnatch), the Python version, the operating system and, for recent pip and uv, whether it ran in CI. These fields come from linehaul, the service that parses PyPI's logs ([`UserAgent` fields](https://github.com/pypi/linehaul-cloud-function/blob/main/linehaul/ua/datastructures.py)).

So a "download" is a book leaving the library. It is not a reader. Three things inflate the count:

- **Mirrors.** Some organisations copy the whole of PyPI. A mirror downloads *every file of every release* as soon as it appears, whether anyone wants nitid or not.
- **Robots.** Security scanners, indexers and scripts fetch files without installing them. They usually send no operating system or Python version.
- **Repeats.** Each CI run and each fresh virtual environment downloads again. One developer can be dozens of downloads. Pip's cache works the other way and hides some repeats.

## Snapshot: 2026-12-14

nitid was first published on 2026-10-09 (0.9.1). Figures cover 2026-10-09 to 2026-12-13, read from [pypistats.org](https://pypistats.org/packages/nitid) (API endpoints `overall`, `system`, `python_minor`) and cross-checked with [pepy.tech](https://pepy.tech/project/nitid).

| Month | All downloads (with mirrors) | Without mirrors |
|---|---:|---:|
| 2026-10 (from the 9th) | 802 | 262 |
| 2026-11 | 2,406 | 570 |
| 2026-12 (to the 13th) | 1,407 | 264 |
| **Total** | **4,615** | **1,096** |

pepy.tech reported 4,624 all-time on the same day, which agrees with the "with mirrors" total plus part of the 14th.

Of the 1,096 non-mirror downloads, this is who said what they were:

| Operating system | Downloads | | Python | Downloads |
|---|---:|---|---|---:|
| unknown (no client info) | 912 | | unknown | 912 |
| Linux | 141 | | 3.12 | 82 |
| macOS | 40 | | 3.11 | 54 |
| Windows | 3 | | 3.9 | 25 |
| | | | 3.13 | 18 |
| | | | 3.10 | 5 |

### How to read it

Peel the onion from the outside in:

1. **4,615 downloads** is the number badges show. About three out of four are mirrors.
2. **1,096** is what is left without mirrors. 912 of those sent no operating system or Python version, which pip and uv always send, so they are robots, not installs.
3. **184** downloads came from a real installer (141 Linux, 40 macOS, 3 Windows) in about two months. That is the closest public number to "installs". Some are CI, including our own weekly [fresh-install workflow](https://github.com/Nitidio/nitid/blob/main/.github/workflows/fresh-install.yml) (one Linux / Python 3.12 download a week since December 2026).

Two clues confirm the mirror story:

- **Spikes land on release days.** The biggest days with mirrors (Oct 10, Nov 5–6, Nov 17–18, Nov 23, Dec 3–4) match the uploads of 0.9.2, 0.9.3–0.9.4, 0.9.5–0.9.6, 0.10.0 and 0.10.1–0.11.0. Mirrors pull every new file at once.
- **Old versions are downloaded as much as new ones.** pepy.tech's last 63 days show every version between 465 and 624 downloads, including 0.9.1, which nobody would install on purpose today. People pick the newest version; mirrors take them all.

A careful reading is therefore: **on the order of 100 to 200 real installs** between October and mid-December 2026, mostly on Linux with Python 3.11–3.12. We cannot turn that into a count of people: one person in CI can be many installs. GitHub stars, forks and the "Used by" list are better signals of people.

The 25 downloads tagged Python 3.9 are a curiosity: nitid needs Python 3.10 or newer, so these are tools that download without installing (or resolvers checking metadata).

## Getting fresh numbers

### Quick (no account): pypistats.org

```bash
python -m tools.pypi_downloads
```

It prints the monthly table and the operating-system and Python tables above, for about the last 180 days (pypistats.org keeps no older data). The tool only needs the Python standard library.

### Detailed: BigQuery

pypistats.org does not split by package version, installer or CI. BigQuery does. You need a Google Cloud project with the BigQuery API enabled and the `bq` command signed in (`gcloud auth login`). The first 1 TB scanned each month is free ([Python Packaging guide](https://packaging.python.org/guides/analyzing-pypi-package-downloads/)).

```bash
# See the SQL first; nothing is sent.
python -m tools.pypi_downloads --source bigquery --by installer --print-sql

# Ask BigQuery how many bytes it would scan, without running it.
python -m tools.pypi_downloads --source bigquery --by installer --project MY_PROJECT --dry-run

# Run it. --by accepts: month, version, installer, system, ci, country.
python -m tools.pypi_downloads --source bigquery --by installer --project MY_PROJECT \
    --since 2026-10-09 --until 2026-12-13
```

The default window is the last 90 days. Every query filters on `timestamp`, because the table is partitioned by it: the filter is what keeps the scan small. Without it a query reads the whole history of PyPI.

Useful readings:

- `--by installer`: `bandersnatch` and similar are mirrors; `pip` and `uv` are installs; an empty installer is a robot.
- `--by ci`: `true` means the client said it runs in CI.
- `--by version`: a flat line across all versions is the mirror signature.

## Tests

- `tests/unit/test_pypi_downloads.py`: parsing of pypistats payloads, the SQL for every breakdown, input validation, the `bq` command line and the CLI, all with fake network.
- `tests/integration/test_pypi_downloads_cli.py`: runs `python -m tools.pypi_downloads` as a subprocess (no network).
