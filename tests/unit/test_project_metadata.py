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


def _studio_extra() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    studio = re.search(r"^studio = \[(.*?)^\]", text, flags=re.MULTILINE | re.DOTALL)
    assert studio, "studio extra missing from pyproject.toml"
    return studio.group(1)


def test_studio_extra_excludes_opentelemetry_api_1_46_0():
    """opentelemetry-api 1.46.0 with FastAPI <= 0.165.1 makes every Studio request return HTTP 500.

    A fresh ``pip install nitid[studio]`` resolves the newest versions, so the ``studio`` extra
    must keep 1.46.0 out. 1.46.1 fixes it on the opentelemetry side and FastAPI 0.166.0 on its
    side, so excluding only 1.46.0 is enough.
    """
    assert re.search(r'"opentelemetry-api!=1\.46\.0"', _studio_extra())


def test_studio_extra_does_not_cap_opentelemetry_api():
    """The old ``<1.46`` cap is gone: it would hold back every later fix and security release."""
    assert not re.search(r'"opentelemetry-api[^"]*<', _studio_extra())
