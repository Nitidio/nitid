"""Checkpoint loading refuses arbitrary-code unpickling unless the caller opts in."""

from __future__ import annotations

import pytest
import torch

import nitid.convert_checkpoint as convert_checkpoint
from dfine.nitid import NITID
from dfine.utils.checkpoint import (
    TRUST_CHECKPOINTS_ENV,
    UnsafeCheckpointError,
    load_checkpoint,
    load_checkpoint_state,
    torch_load,
)

EXECUTED: list[str] = []


def _record(marker: str) -> str:
    """Stand-in for hostile code: unpickling a ``Payload`` calls this."""
    EXECUTED.append(marker)
    return marker


class Payload:
    """Pickles to a call of ``_record``, as a malicious checkpoint would to ``os.system``."""

    def __reduce__(self):
        return (_record, ("payload ran",))


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    EXECUTED.clear()
    monkeypatch.delenv(TRUST_CHECKPOINTS_ENV, raising=False)
    yield
    EXECUTED.clear()


@pytest.fixture()
def hostile_checkpoint(tiny_checkpoint, tmp_path):
    """A valid nitid checkpoint that also carries a pickled call."""
    state = load_checkpoint_state(tiny_checkpoint)
    state["extra"] = Payload()
    path = tmp_path / "hostile.pth"
    torch.save(state, path)
    EXECUTED.clear()  # saving does not run the payload, but make the intent explicit
    return path


def test_checkpoints_written_by_nitid_load_without_trust(tiny_checkpoint):
    state = load_checkpoint_state(tiny_checkpoint)

    assert state["task"] == "detect"
    assert set(state) >= {"format_version", "model", "config", "names"}


def test_unsafe_checkpoint_is_refused_and_the_payload_never_runs(hostile_checkpoint):
    with pytest.raises(UnsafeCheckpointError, match="trust_checkpoint=True"):
        load_checkpoint_state(hostile_checkpoint)

    assert EXECUTED == []


def test_the_error_names_the_file_and_both_ways_to_opt_in(hostile_checkpoint):
    with pytest.raises(UnsafeCheckpointError) as exc:
        torch_load(hostile_checkpoint)

    message = str(exc.value)
    assert str(hostile_checkpoint) in message
    assert "trust_checkpoint=True" in message
    assert TRUST_CHECKPOINTS_ENV in message


def test_trust_allows_the_full_pickle_load_with_a_warning(hostile_checkpoint):
    with pytest.warns(UserWarning, match="full pickle"):
        state = load_checkpoint_state(hostile_checkpoint, trust=True)

    assert state["extra"] == "payload ran"
    assert EXECUTED == ["payload ran"]


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_environment_variable_opts_in(hostile_checkpoint, monkeypatch, value):
    monkeypatch.setenv(TRUST_CHECKPOINTS_ENV, value)

    with pytest.warns(UserWarning, match="full pickle"):
        torch_load(hostile_checkpoint)

    assert EXECUTED == ["payload ran"]


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_environment_variable_values_that_do_not_opt_in(hostile_checkpoint, monkeypatch, value):
    monkeypatch.setenv(TRUST_CHECKPOINTS_ENV, value)

    with pytest.raises(UnsafeCheckpointError):
        torch_load(hostile_checkpoint)

    assert EXECUTED == []


def test_load_checkpoint_propagates_the_refusal(hostile_checkpoint):
    with pytest.raises(UnsafeCheckpointError):
        load_checkpoint(hostile_checkpoint)

    assert EXECUTED == []


def test_public_api_refuses_by_default_and_accepts_trust_checkpoint(hostile_checkpoint):
    with pytest.raises(UnsafeCheckpointError):
        NITID(str(hostile_checkpoint), verbose=False)
    assert EXECUTED == []

    with pytest.warns(UserWarning, match="full pickle"):
        model = NITID(str(hostile_checkpoint), verbose=False, trust_checkpoint=True)

    assert model.task == "detect"


def test_missing_file_still_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint_state(tmp_path / "missing.pth")


def test_converter_refuses_unsafe_raw_weights_unless_trusted(tmp_path):
    from dfine.nn.configs import make_model_config

    raw = tmp_path / "raw.pth"
    torch.save({"model": {}, "extra": Payload()}, raw)
    EXECUTED.clear()
    names = tmp_path / "names.yml"
    names.write_text("names:\n  0: thing\n")
    config = make_model_config("dfine_n", task="detect")

    with pytest.raises(UnsafeCheckpointError):
        convert_checkpoint.convert(str(raw), config, str(names), str(tmp_path / "out.pth"))
    assert EXECUTED == []
