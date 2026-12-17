# CLAUDE.md

This file provides repository guidance to coding agents.

## Project overview

nitid provides a unified API for object detection, instance segmentation, and
semantic segmentation. The public entry point is `NITID` from the `nitid` package;
model construction, losses, and postprocessing are implemented internally in
the `dfine` package.

```python
from nitid import NITID

detector = NITID("nitid1s", task="detect")
segmenter = NITID("nitid1s", task="segment")
```

## Commands

```bash
uv sync --extra dev --extra train
uv run pytest tests/unit
uv run pytest tests/integration
uv run ruff check .
uv run ruff format --check .
uv run mypy dfine nitid tools
```

## Architecture

- `dfine/model.py`: the internal D-FINE model class and task/checkpoint validation.
- `dfine/nitid.py`: the public `NITID` class and model-name mapping.
- `dfine/predictor.py`: detection and instance-mask inference.
- `dfine/trainer.py`: detection and segmentation fine-tuning.
- `dfine/validator.py`: COCO bounding-box and mask evaluation.
- `dfine/exporter.py`: ONNX, OpenVINO, TorchScript, and TensorRT export.
- `dfine/results.py`: public `Results`, `Boxes`, and `Masks` types.
- `dfine/nn/architecture/`: backbone, encoder, transformer decoder, and mask head.
- `dfine/nn/openvino_runtime.py`: OpenVINO Runtime inference backend (Intel CPU/iGPU/NPU), used when `DFINE`/`NITID` is constructed with `backend="openvino"`.
- `dfine/nn/losses/`: matching and detection/mask criteria.
- `dfine/nn/configs.py`: supported model-size configurations.
- `dfine/utils/data.py`: COCO and YOLO detection/segmentation datasets.

`NITID("nitid1s", task="detect")` and `NITID("nitid1s", task="segment")`
resolve separate pretrained registries. Explicit checkpoint paths must contain
a self-contained `config`, `model`, and `names`, and their embedded task must
match the requested task.

## Checkpoint conversion

Raw checkpoints can be wrapped without a separate model config:

```bash
uv run python -m nitid.convert_checkpoint \
    --weights dfine_l.pth \
    --model nitid1l \
    --task detect \
    --output nitid1l_detect.pth
```

`--model` takes the public `nitid1{n,s,m,l,x}` names or their `dfine_*` equivalents.

The converter prefers EMA weights when present. Model weights always come from the checkpoint, and class names come from `--names` (a YAML file with a `names` mapping), defaulting to the COCO names bundled in `dfine/data/coco_names.yml`.

## Testing

Integration tests build compact detection and segmentation checkpoints at runtime, so tests do not download pretrained weights. Add focused unit coverage for parsing and utilities, and integration coverage for public prediction, training, validation, and export behavior.

Some exporters require platform-specific runtimes. TensorRT needs a compatible NVIDIA environment; OpenVINO tests require the optional OpenVINO dependencies.

## Release to nitid.io

`release.yml` ends with the `notify-site` job, which calls `.github/workflows/notify-site.yml`. That workflow sends `repository_dispatch` `nitid-release` to Nitidio/nitid-site using the secret `SITE_DISPATCH_TOKEN`. Do not replace the direct call with `on: release` alone, because a release created with `GITHUB_TOKEN` starts no workflows. Keep the event name in step with the site's `deploy.yml`. Tests: `tests/unit/test_notify_site_workflow.py`. Human guide: `docs/site-release-sync.md`.

## PyPI download counts

PyPI shows no download counts. `tools/pypi_downloads.py` reads pypistats.org (default, no account) or BigQuery `bigquery-public-data.pypi.file_downloads` (`--source bigquery --project P`, needs `bq` signed in; `--by month|version|installer|system|ci|country`; `--print-sql` and `--dry-run` cost nothing). Every query must keep the `timestamp` filter: the table is partitioned by it. Downloads are not users: mirrors download every file of every release, and rows with no operating system are robots. Snapshot 2026-12-14: 4,615 with mirrors, 1,096 without, 184 with a real installer. From cloud sessions pypistats.org and pepy.tech are blocked by the proxy; WebFetch reaches them. Tests: `tests/unit/test_pypi_downloads.py`, `tests/integration/test_pypi_downloads_cli.py`. Human guide: `docs/pypi-downloads.md`.

## Pretrained weights mirror

The default `coco` detection checkpoints (`dfine_{n,s,m,l,x}_coco.pth`) download from the GitHub Release `weights-v1` of Nitidio/nitid (`NITID_WEIGHTS_RELEASE_ROOT` in `dfine/utils/downloads.py`), byte-identical to `Peterande/storage@dfinev1.0`, each with a pinned SHA-256 that must match `studio/models.lock.json`. `obj2coco` is never mirrored (ADR-0006, ADR-0007); segmentation weights stay on Hugging Face. The release is built by `.github/workflows/weights-release.yml` on a `weights-v*` tag with `tools/mirror_weights.py` (`build`, `verify`, `tag`). Never overwrite a published asset: released versions pin its hash; a changed file needs a new tag. This session type cannot create releases through the API, so publish by pushing the tag. Tests: `tests/unit/test_mirror_weights.py`, `tests/unit/test_weights_release_workflow.py`, `tests/integration/test_mirror_weights_cli.py` (`NITID_NETWORK_TESTS=1` downloads the nano model from the mirror). Human guide: `docs/pretrained-weights.md`.
