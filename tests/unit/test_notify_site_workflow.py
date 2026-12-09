"""Lint of .github/workflows/notify-site.yml and its call from release.yml.

The site (Nitidio/nitid-site) re-renders https://nitid.io/llms.txt when it gets a
`nitid-release` repository_dispatch. See docs/site-release-sync.md.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
TEXT = (WORKFLOWS / "notify-site.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
RELEASE = yaml.safe_load((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))


def triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as True


def test_triggers_cover_our_releases_manual_releases_and_reruns():
    on = triggers(WORKFLOW)
    assert set(on) == {"workflow_call", "release", "workflow_dispatch"}
    # `published` also fires for pre-releases and for drafts made public.
    assert on["release"]["types"] == ["published"]
    assert on["workflow_call"]["secrets"]["SITE_DISPATCH_TOKEN"]["required"] is True


def test_sends_the_event_type_the_site_listens_for():
    run = WORKFLOW["jobs"]["dispatch"]["steps"][0]["run"]
    assert "repos/Nitidio/nitid-site/dispatches" in run
    assert "event_type=nitid-release" in run
    assert "--method POST" in run


def test_uses_the_dedicated_secret_and_no_default_token():
    env = WORKFLOW["jobs"]["dispatch"]["steps"][0]["env"]
    assert env["GH_TOKEN"] == "${{ secrets.SITE_DISPATCH_TOKEN }}"
    assert "github.token" not in TEXT and "secrets.GITHUB_TOKEN" not in TEXT
    assert WORKFLOW["permissions"] == {}, "the job needs no permission on this repository"


def test_no_literal_credentials():
    assert not re.search(r"(ghp|github_pat)_[A-Za-z0-9_]{20,}", TEXT)


def test_release_calls_the_notifier_after_the_github_release():
    # The GitHub Release is created with GITHUB_TOKEN, which starts no `release`
    # workflow runs, so release.yml must call the notifier itself.
    job = RELEASE["jobs"]["notify-site"]
    assert job["uses"] == "./.github/workflows/notify-site.yml"
    assert job["needs"] == "github-release"
    assert job["if"] == "github.ref_type == 'tag'"
    assert job["secrets"] == {"SITE_DISPATCH_TOKEN": "${{ secrets.SITE_DISPATCH_TOKEN }}"}
