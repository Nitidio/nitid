"""Unit tests for tools/mirror_weights.py (nitid's own copy of the COCO detection weights)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dfine.utils import downloads
from dfine.utils.downloads import NITID_WEIGHTS_RELEASE_ROOT, ModelAsset
from tools import mirror_weights as mw

UPSTREAM = "https://upstream.example/rel"


def fake_asset(model: str, payload: bytes) -> ModelAsset:
    name = f"{model}_coco.pth"
    return ModelAsset(
        model=model,
        task="detect",
        weights="coco",
        url=f"{NITID_WEIGHTS_RELEASE_ROOT}/{name}",
        filename=f"{model}_coco_wrapped.pth",
        sha256=hashlib.sha256(payload).hexdigest(),
        upstream_url=f"{UPSTREAM}/{name}",
    )


@pytest.fixture
def fake_registry(monkeypatch):
    payloads = {"dfine_n": b"nano", "dfine_s": b"small"}
    assets = [fake_asset(model, data) for model, data in payloads.items()]
    monkeypatch.setattr(mw, "mirrored_assets", lambda: assets)
    by_name = {f"{model}_coco.pth": data for model, data in payloads.items()}

    def fetch(url: str, target: Path) -> None:
        target.write_bytes(by_name[url.rsplit("/", 1)[1]])

    return assets, by_name, fetch


def test_real_registry_mirrors_exactly_the_five_coco_detection_checkpoints():
    assets = mw.mirrored_assets()
    assert [mw.asset_filename(a) for a in assets] == [f"dfine_{size}_coco.pth" for size in "nsmlx"]
    assert all(a.weights == "coco" and a.task == "detect" for a in assets)
    assert all(a.sha256 and a.upstream_url for a in assets)
    assert mw.NITID_WEIGHTS_TAG == downloads.NITID_WEIGHTS_TAG == "weights-v1"


def test_build_downloads_upstream_verifies_and_writes_licence_notice_and_sums(
    fake_registry, tmp_path
):
    _, by_name, fetch = fake_registry
    urls = []

    def recording_fetch(url, target):
        urls.append(url)
        fetch(url, target)

    written = mw.build(tmp_path, fetch=recording_fetch)

    assert urls == [f"{UPSTREAM}/dfine_n_coco.pth", f"{UPSTREAM}/dfine_s_coco.pth"]
    assert [p.name for p in written] == [
        "dfine_n_coco.pth",
        "dfine_s_coco.pth",
        mw.LICENSE_NAME,
        mw.NOTICE_NAME,
        mw.CHECKSUMS_NAME,
    ]
    for name, data in by_name.items():
        assert (tmp_path / name).read_bytes() == data
    assert "Apache License" in (tmp_path / mw.LICENSE_NAME).read_text()
    notice = (tmp_path / mw.NOTICE_NAME).read_text()
    assert "Peterande/storage" in notice and "obj2coco" in notice
    sums = (tmp_path / mw.CHECKSUMS_NAME).read_text().splitlines()
    assert len(sums) == 4  # every asset except SHA256SUMS itself
    assert f"{hashlib.sha256(b'nano').hexdigest()}  dfine_n_coco.pth" in sums
    notes = (tmp_path / mw.NOTES_NAME).read_text()
    assert "`nitid1n` (D-FINE-N)" in notes and "not a library release" in notes


def test_build_refuses_a_file_with_the_wrong_hash_and_removes_it(fake_registry, tmp_path):
    def bad_fetch(url, target):
        target.write_bytes(b"tampered")

    with pytest.raises(RuntimeError, match="expected sha256"):
        mw.build(tmp_path, fetch=bad_fetch)
    assert not (tmp_path / "dfine_n_coco.pth").exists()


def test_build_offline_copies_from_a_folder_and_needs_every_file(fake_registry, tmp_path):
    _, by_name, _ = fake_registry
    source = tmp_path / "src"
    source.mkdir()
    (source / "dfine_n_coco.pth").write_bytes(by_name["dfine_n_coco.pth"])

    with pytest.raises(FileNotFoundError, match="dfine_s_coco.pth"):
        mw.build(tmp_path / "out", offline_from=source)

    (source / "dfine_s_coco.pth").write_bytes(by_name["dfine_s_coco.pth"])
    mw.build(tmp_path / "out", offline_from=source, fetch=pytest.fail)
    assert (tmp_path / "out" / "dfine_s_coco.pth").read_bytes() == b"small"


def test_build_refuses_an_asset_without_a_pinned_hash(monkeypatch, tmp_path):
    unpinned = ModelAsset(
        "dfine_s", "detect", "coco", f"{NITID_WEIGHTS_RELEASE_ROOT}/dfine_s_coco.pth", "x.pth"
    )
    monkeypatch.setattr(mw, "mirrored_assets", lambda: [unpinned])
    with pytest.raises(ValueError, match="unverified"):
        mw.build(tmp_path, fetch=pytest.fail)


def test_verify_downloads_from_the_mirror_and_reports_problems(fake_registry):
    _, _, fetch = fake_registry
    urls = []

    def recording_fetch(url, target):
        urls.append(url)
        fetch(url, target)

    assert mw.verify(fetch=recording_fetch) == []
    assert all(url.startswith(f"{NITID_WEIGHTS_RELEASE_ROOT}/") for url in urls)

    def broken_fetch(url, target):
        if url.endswith("dfine_n_coco.pth"):
            raise OSError("HTTP Error 404: Not Found")
        target.write_bytes(b"wrong")

    problems = mw.verify(fetch=broken_fetch)
    assert len(problems) == 2
    assert "404" in problems[0] and "expected sha256" in problems[1]


def test_cli_tag_prints_the_registry_tag(capsys):
    assert mw.main(["tag"]) == 0
    assert capsys.readouterr().out.strip() == "weights-v1"


def test_cli_verify_returns_non_zero_on_problems(monkeypatch, capsys):
    monkeypatch.setattr(mw, "verify", lambda: ["dfine_n_coco.pth: missing"])
    assert mw.main(["verify"]) == 1
    assert "missing" in capsys.readouterr().err
