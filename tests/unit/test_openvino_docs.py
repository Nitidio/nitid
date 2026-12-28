"""The OpenVINO facts stated in the docs must match the repository."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_intel_guide_names_the_locked_openvino_version():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    locked = re.search(r'^name = "openvino"\nversion = "([^"]+)"', lock, re.MULTILINE)
    guide = (ROOT / "docs" / "training_cuda_openvino.md").read_text(encoding="utf-8")
    stated = re.search(r"OpenVINO extra resolves to OpenVINO (\d+(?:\.\d+)+)", guide)

    assert locked is not None
    assert stated is not None
    assert stated.group(1) == locked.group(1)


def test_openvino_gpu_bug_does_not_link_an_unrelated_pull_request():
    # Number 52 in Nitidio/nitid is a Studio pull request, not the OpenVINO bug.
    for name in ("export.md", "deployment.md"):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert "Nitidio/nitid/issues/52" not in text, name
