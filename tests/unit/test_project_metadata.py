"""Guards the public metadata that search engines and PyPI show for Nitid."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAGLINE = "Nitid Object detection that's actually open source"


def _url(name: str) -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(rf'^{name} = "([^"]+)"', text, flags=re.MULTILINE)
    assert match, f"{name} missing from [project.urls]"
    return match.group(1)


def test_homepage_is_the_canonical_site():
    assert _url("Homepage") == "https://nitid.io"


def test_documentation_points_to_the_docs_site():
    assert _url("Documentation") == "https://nitidio.github.io/nitid/"


def test_tagline_is_consistent_across_readme_docs_and_mkdocs():
    for name in ("README.md", "docs/index.md", "mkdocs.yml"):
        assert TAGLINE in (ROOT / name).read_text(), name


def _project_minor() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(r'^version = "(\d+)\.(\d+)\.\d+', text, flags=re.MULTILINE)
    assert match, "version missing from pyproject.toml"
    return f"{match.group(1)}.{match.group(2)}"


def test_security_policy_supports_the_current_minor():
    """A release that bumps the minor must also update SECURITY.md."""
    policy = (ROOT / "SECURITY.md").read_text()
    rows = re.findall(r"^\|\s*(\d+\.\d+)\.x\s*\|\s*(Yes|No)\s*\|", policy, flags=re.MULTILINE)
    supported = {version for version, answer in rows if answer == "Yes"}
    assert _project_minor() in supported, (
        f"SECURITY.md does not list {_project_minor()}.x as supported: {sorted(supported)}"
    )


def test_studio_extra_caps_opentelemetry_api_below_1_46():
    """opentelemetry-api 1.46.0 breaks FastAPI's telemetry (every request returns HTTP 500).

    A fresh ``pip install nitid[studio]`` resolves the newest versions, so the cap in the
    ``studio`` extra is what keeps Studio working. Remove it, and this test, together once
    FastAPI supports 1.46; the "Installed wheel acceptance" CI job proves it still works.
    """
    text = (ROOT / "pyproject.toml").read_text()
    studio = re.search(r"^studio = \[(.*?)^\]", text, flags=re.MULTILINE | re.DOTALL)
    assert studio, "studio extra missing from pyproject.toml"
    assert re.search(r'"opentelemetry-api<1\.46"', studio.group(1))
