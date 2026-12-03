"""Unit tests for ``train(export_on_end=...)``: validation and failure isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dfine import model as model_module
from dfine.model import DFINE, _normalize_export_on_end


def _bare_model(task: str = "detect") -> DFINE:
    """A DFINE instance without a checkpoint: enough for validation and export plumbing."""
    instance = object.__new__(DFINE)
    instance._backend = "torch"
    instance._task = task
    instance._device_str = "cpu"
    return instance


# ── _normalize_export_on_end ────────────────────────────────────────────────


def test_normalize_none_means_no_export():
    assert _normalize_export_on_end(None, task="detect") == []


def test_normalize_accepts_single_format_and_ignores_case():
    assert _normalize_export_on_end("ONNX", task="detect") == ["onnx"]


def test_normalize_accepts_list_keeps_order_and_drops_duplicates():
    assert _normalize_export_on_end(["openvino", "onnx", "OpenVINO"], task="segment") == [
        "openvino",
        "onnx",
    ]


def test_normalize_rejects_unknown_format():
    with pytest.raises(ValueError, match="Unsupported export_on_end format"):
        _normalize_export_on_end("pdf", task="detect")


def test_normalize_rejects_non_string_items():
    with pytest.raises(TypeError, match="export_on_end"):
        _normalize_export_on_end(["onnx", 3], task="detect")  # type: ignore[list-item]


@pytest.mark.parametrize("fmt", ["torchscript", "tensorrt"])
def test_normalize_semantic_only_supports_onnx_and_openvino(fmt):
    with pytest.raises(ValueError, match="Semantic segmentation"):
        _normalize_export_on_end([fmt], task="semantic")
    assert _normalize_export_on_end(["onnx", "openvino"], task="semantic") == ["onnx", "openvino"]


# ── train() fails before doing any work ────────────────────────────────────


def test_train_rejects_bad_format_before_training():
    with pytest.raises(ValueError, match="Unsupported export_on_end format"):
        _bare_model().train(data="never-read.yaml", export_on_end="pdf")


def test_train_rejects_export_on_end_without_save():
    with pytest.raises(ValueError, match="requires save=True"):
        _bare_model().train(data="never-read.yaml", export_on_end="onnx", save=False)


# ── _export_after_training ─────────────────────────────────────────────────


class _FakeExporter:
    calls: list[dict[str, Any]] = []
    failing: set[str] = set()
    loaded_from: list[Path] = []

    def __init__(self, checkpoint, **kwargs):
        type(self).loaded_from.append(Path(checkpoint))

    def export(self, *, format, save_dir, **kwargs):
        type(self).calls.append({"format": format, "save_dir": Path(save_dir), **kwargs})
        if format in type(self).failing:
            raise RuntimeError(f"{format} is broken")
        out = Path(save_dir) / f"dfine_640.{format}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return out


@pytest.fixture
def fake_exporter(monkeypatch):
    _FakeExporter.calls = []
    _FakeExporter.failing = set()
    _FakeExporter.loaded_from = []
    monkeypatch.setattr(model_module, "DFINE", _FakeExporter)
    return _FakeExporter


def test_export_after_training_prefers_best_over_last(tmp_path, fake_exporter):
    (tmp_path / "best.pth").write_bytes(b"b")
    (tmp_path / "last.pth").write_bytes(b"l")

    result = _bare_model()._export_after_training(tmp_path, ["onnx"], imgsz=320, device=None)

    assert fake_exporter.loaded_from == [tmp_path / "best.pth"]
    assert result == {"onnx": str(tmp_path / "export" / "dfine_640.onnx")}
    assert fake_exporter.calls[0]["imgsz"] == 320
    assert fake_exporter.calls[0]["exist_ok"] is True


def test_export_after_training_falls_back_to_last(tmp_path, fake_exporter):
    (tmp_path / "last.pth").write_bytes(b"l")

    _bare_model()._export_after_training(tmp_path, ["onnx"], imgsz=640, device=None)

    assert fake_exporter.loaded_from == [tmp_path / "last.pth"]


def test_export_failure_warns_and_does_not_hide_other_formats(tmp_path, fake_exporter):
    (tmp_path / "best.pth").write_bytes(b"b")
    fake_exporter.failing = {"onnx"}

    with pytest.warns(RuntimeWarning, match="failed for format 'onnx'"):
        result = _bare_model()._export_after_training(
            tmp_path, ["onnx", "torchscript"], imgsz=640, device=None
        )

    assert result["onnx"] == "error: onnx is broken"
    assert result["torchscript"].endswith("dfine_640.torchscript")


def test_export_without_any_checkpoint_warns_and_reports_error(tmp_path, fake_exporter):
    with pytest.warns(RuntimeWarning, match="no best.pth or last.pth"):
        result = _bare_model()._export_after_training(
            tmp_path, ["onnx", "openvino"], imgsz=640, device=None
        )

    assert set(result) == {"onnx", "openvino"}
    assert all(value.startswith("error:") for value in result.values())
    assert fake_exporter.loaded_from == []


def test_export_when_checkpoint_cannot_be_loaded_reports_error(tmp_path, monkeypatch):
    (tmp_path / "best.pth").write_bytes(b"corrupt")

    def boom(*args, **kwargs):
        raise OSError("cannot read")

    monkeypatch.setattr(model_module, "DFINE", boom)

    with pytest.warns(RuntimeWarning, match="could not load"):
        result = _bare_model()._export_after_training(tmp_path, ["onnx"], imgsz=640, device=None)

    assert result == {"onnx": "error: cannot read"}
