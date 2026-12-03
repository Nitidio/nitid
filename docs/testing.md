# Testing and coverage

*Measured on 2026-12-03 at `develop` 0.10.1, Python 3.13, with `dfine`, `train` and `studio` extras.*

## Run it

```bash
uv sync --extra dev --extra train --extra studio
uv run pytest --cov=dfine --cov=nitid --cov-report=term tests/unit tests/integration
```

Result at that date: **1791 passed, 28 skipped**, 87 % coverage over 9301 statements
(`dfine/` and `nitid/` together). CI uploads the same report to Codecov (`codecov.yml`).

## Where coverage is thin

| Module | Coverage | Note |
| --- | --- | --- |
| `nitid/convert_checkpoint.py` | 51 % | Maintainer tool; the converter's main path is only exercised through download tests |
| `nitid/studio/__main__.py` | 0 % | Three-line entry point |
| `nitid/cli.py` | 82 % | Some command branches |
| `dfine/validator.py` | 84 % | |
| `dfine/utils/dataset_converter.py` | 83 % | |
| `dfine/nn/postprocessor.py` | 82 % | |

The rest of `nitid/studio/` is between 94 % and 100 %.

## Skipped tests: why, and does CI run them?

The 28 skips of that run, grouped by cause. CI installs `dev`, `train` and `studio` only, so a skip
caused by a missing extra is also a skip in CI.

| Cause | Tests | Runs in CI? | How to run locally |
| --- | --- | --- | --- |
| No NVIDIA GPU (`CUDA`) | 1 + 3 + 2 (half inference, training on CUDA) | No: the runners have no GPU | Needs a CUDA machine |
| No CUDA or XPU device | 1 (`test_train.py`) | No | Needs a CUDA or Intel XPU machine |
| `openvino` not installed | 10 (export, predict, concurrency) | **No** | `uv sync --extra openvino` |
| `tensorrt` not installed | 3 (export) | No: needs an NVIDIA environment | Needs TensorRT |
| `trackers` not installed | 3 + 3 (tracking, predict) | **No** | `uv sync --extra track` |
| `mlflow` not installed | 1 | **No** | `uv sync --extra mlflow` |
| `gradio` not installed | 1 (`spaces/demo`) | **No** | `pip install gradio` (not an extra) |
| `studio/node_modules` missing | 1 (`test_publish_models.py`) | Depends on the job | `pnpm install` in `studio/` |

The rows in bold are code paths with tests that nobody runs automatically. The OpenVINO, tracking
and MLflow ones can run on a normal CI runner; they only need their extras installed.
