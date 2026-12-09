"""Lint of .github/workflows/fresh-install.yml: weekly, read-only, installs without a lock."""

from __future__ import annotations

from pathlib import Path

import yaml

TEXT = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "fresh-install.yml"
).read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)


def triggers() -> dict:
    return WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as True


def test_runs_weekly_and_by_hand_only():
    assert set(triggers()) == {"schedule", "workflow_dispatch"}
    assert len(triggers()["schedule"]) == 1
    cron = triggers()["schedule"][0]["cron"].split()
    assert len(cron) == 5 and cron[4] != "*" and cron[2:4] == ["*", "*"]  # one weekday, weekly


def test_token_is_read_only_and_no_secret_is_used():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    assert "secrets." not in TEXT


def test_installs_the_published_package_without_the_lock():
    for name, job in WORKFLOW["jobs"].items():
        steps = " ".join(str(step) for step in job["steps"])
        assert "nitid[studio]" in steps, name
        assert "uv sync" not in steps and "uv.lock" not in steps and "--frozen" not in steps, name
        assert "verify_install.py" in steps and "--require-ui" in steps, name


def test_the_published_check_fails_the_run_and_the_cap_check_never_does():
    jobs = WORKFLOW["jobs"]
    assert "continue-on-error" not in jobs["published"]
    assert jobs["newest-opentelemetry"]["continue-on-error"] is True


def test_cap_check_names_the_files_to_change_when_it_passes():
    assert "pyproject.toml" in TEXT and "test_project_metadata.py" in TEXT
