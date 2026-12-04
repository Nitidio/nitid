"""Tests for the maintainer checkpoint converter's command-line parsing."""

from __future__ import annotations

import pytest

import nitid.convert_checkpoint as convert_checkpoint
from dfine.nn.configs import make_model_config


@pytest.fixture()
def captured(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(
        convert_checkpoint, "convert", lambda *args, **kwargs: calls.append(args + (kwargs,))
    )
    return calls


def _run(model: str) -> None:
    convert_checkpoint.main(
        [
            "--weights",
            "raw.pth",
            "--model",
            model,
            "--task",
            "detect",
            "--names",
            "names.yml",
            "--output",
            "out.pth",
        ]
    )


@pytest.mark.parametrize(
    ("model", "backend"),
    [
        ("nitid1l", "dfine_l"),
        ("NITID1S", "dfine_s"),
        ("model1l", "dfine_l"),
        ("d-fine-m", "dfine_m"),
        ("nitid1n", "dfine_n"),
        ("dfine_m", "dfine_m"),
    ],
)
def test_model_accepts_public_and_dfine_names(captured, model, backend):
    _run(model)

    assert len(captured) == 1
    weights, config, names, output, kwargs = captured[0]
    assert kwargs == {"trust_checkpoint": False}
    assert (weights, names, output) == ("raw.pth", "names.yml", "out.pth")
    assert config == make_model_config(backend, task="detect")


@pytest.mark.parametrize("model", ["nitid2l", "nitid1q", "model2l", "model1q", "yolo11l"])
def test_model_rejects_unknown_names(captured, capsys, model):
    with pytest.raises(SystemExit) as exc:
        _run(model)

    assert exc.value.code == 2
    assert "--model" in capsys.readouterr().err
    assert captured == []


def test_names_default_to_bundled_coco_names(monkeypatch):
    calls: list[tuple] = []

    def fake_convert(weights, config, names_file, output, trust_checkpoint=False):
        # The bundled resource is only guaranteed to be a real file inside as_file().
        with open(names_file) as f:
            calls.append((names_file, f.read()))

    monkeypatch.setattr(convert_checkpoint, "convert", fake_convert)
    convert_checkpoint.main(["--weights", "raw.pth", "--model", "nitid1s", "--output", "out.pth"])

    assert len(calls) == 1
    names_file, content = calls[0]
    assert names_file.endswith("coco_names.yml")
    assert "79: toothbrush" in content


def test_trust_checkpoint_flag_is_forwarded(captured):
    convert_checkpoint.main(
        [
            "--weights",
            "raw.pth",
            "--model",
            "nitid1s",
            "--names",
            "names.yml",
            "--output",
            "out.pth",
            "--trust-checkpoint",
        ]
    )

    assert captured[0][-1] == {"trust_checkpoint": True}
