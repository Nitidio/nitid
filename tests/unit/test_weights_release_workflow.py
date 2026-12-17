"""Lint of .github/workflows/weights-release.yml (nitid's own weights release)."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
TEXT = (WORKFLOWS / "weights-release.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
RELEASE = yaml.safe_load((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))


def triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as True


def steps_text() -> str:
    return "\n".join(str(step.get("run", "")) for step in WORKFLOW["jobs"]["publish"]["steps"])


def test_runs_on_weights_tags_only_and_never_on_package_tags():
    on = triggers(WORKFLOW)
    assert on["push"]["tags"] == ["weights-v*"]
    assert "workflow_dispatch" in on
    # The package release must not fire for a weights tag, and vice versa.
    assert triggers(RELEASE)["push"]["tags"] == ["v*"]
    assert not "weights-v1".startswith("v")


def test_needs_only_contents_write():
    assert WORKFLOW["permissions"] == {"contents": "write"}


def test_checks_the_tag_builds_publishes_and_verifies_in_order():
    run = steps_text()
    order = [
        "tools.mirror_weights tag",
        "tools.mirror_weights build --out dist-weights",
        "gh release create",
        "tools.mirror_weights verify",
    ]
    positions = [run.index(fragment) for fragment in order]
    assert positions == sorted(positions)


def test_published_assets_are_never_overwritten():
    run = steps_text()
    assert "--clobber" not in run
    assert "gh release upload" in run  # only missing assets are added
    assert "--prerelease" in run and "--latest=false" in run


def test_release_notes_are_not_uploaded_as_an_asset():
    assert "!(release-notes.md)" in steps_text()
    assert "--notes-file dist-weights/release-notes.md" in steps_text()
