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
| `openvino` not installed | 9 (export, predict, concurrency) | Yes, in the `optional-extras` job | `uv sync --extra openvino` |
| `tensorrt` not installed | 3 (export) | No: needs an NVIDIA environment | Needs TensorRT |
| `trackers` not installed | 3 + 3 (tracking, predict) | Yes, in the `optional-extras` job | `uv sync --extra track` |
| `mlflow` not installed | 1 | Yes, in the `optional-extras` job | `uv sync --extra mlflow` |
| `gradio` not installed | 1 (`spaces/demo`) | **No** | `pip install gradio` (not an extra) |
| `studio/node_modules` missing | 1 (`test_publish_models.py`) | Depends on the job | `pnpm install` in `studio/` |

The `optional-extras` job in `ci.yml` installs the `track`, `openvino` and `mlflow` extras on one Python
version and runs the test files that use them. Gradio (`spaces/demo`) is not an extra and still has no
CI job; CUDA, TensorRT and XPU tests need hardware CI does not have.

## OpenVINO precision

With the extras installed, `tests/integration/test_predict_openvino.py` failed on a CPU with AMX/AVX512-BF16:
OpenVINO compiled the model in bfloat16 by default and the logits differed from PyTorch by 0.02
(1e-6 with `INFERENCE_PRECISION_HINT=f32`). The parity test now pins float32. Whether `nitid` should
expose the precision for `backend="openvino"` is an open product question, because bfloat16 is faster
and slightly less exact.

## Fresh install check (weekly)

Every other CI job installs from `uv.lock`, which pins dependency versions and so cannot see a broken release of a dependency. The `Fresh install` workflow (`.github/workflows/fresh-install.yml`, Mondays and on demand) installs the latest published `nitid[studio]` with no lock and runs `scripts/verify_install.py --require-ui` against it, the same script the wheel acceptance job uses. A red run means a new dependency release broke a fresh install: reproduce it in a clean virtual environment before blaming a recent change. This is how the `opentelemetry-api` 1.46 incident would have been caught a week earlier.

A second job, which never fails the run, installs the newest `opentelemetry-api` over the capped one and prints a notice when Studio works again with it, meaning the cap in the `studio` extra can be removed.
