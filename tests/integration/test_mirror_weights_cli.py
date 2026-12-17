"""Run ``python -m tools.mirror_weights`` as a maintainer would, and (opt-in) the real mirror.

The network test downloads the nano COCO checkpoint (15 MB) from nitid's ``weights-v1``
release through the public download path. It is skipped unless ``NITID_NETWORK_TESTS=1``,
because tests must not download pretrained weights by default (CLAUDE.md, Testing).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.mirror_weights", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_cli_prints_the_release_tag() -> None:
    result = run_cli("tag")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "weights-v1"


def test_cli_build_offline_fails_on_a_missing_upstream_file(tmp_path: Path) -> None:
    result = run_cli("build", "--out", str(tmp_path / "out"), "--offline-from", str(tmp_path))
    assert result.returncode != 0
    assert "dfine_n_coco.pth is missing" in result.stderr


def test_cli_build_offline_rejects_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    (tmp_path / "dfine_n_coco.pth").write_bytes(b"not the checkpoint")
    result = run_cli("build", "--out", str(tmp_path / "out"), "--offline-from", str(tmp_path))
    assert result.returncode != 0
    assert "expected sha256" in result.stderr
    assert not (tmp_path / "out" / "dfine_n_coco.pth").exists()


@pytest.mark.skipif(
    os.environ.get("NITID_NETWORK_TESTS") != "1", reason="set NITID_NETWORK_TESTS=1"
)
def test_nano_detection_weights_download_from_nitids_release(tmp_path: Path, capsys) -> None:
    from dfine.utils.checkpoint import load_checkpoint_state
    from dfine.utils.downloads import NITID_WEIGHTS_RELEASE_ROOT, download_model

    out = download_model("n", output=tmp_path)

    printed = capsys.readouterr().out
    assert f"from {NITID_WEIGHTS_RELEASE_ROOT}/dfine_n_coco.pth" in printed
    state = load_checkpoint_state(out)
    assert state["task"] == "detect"
    assert len(state["names"]) == 80
