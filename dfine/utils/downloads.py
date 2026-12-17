"""Download official D-FINE checkpoints and wrap them for nitid."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from importlib.resources import as_file
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve

from dfine.data import COCO_NAMES
from dfine.nn.configs import make_model_config
from dfine.tasks import normalize_task
from nitid.convert_checkpoint import convert as convert_checkpoint

#: Upstream D-FINE release that publishes the official checkpoints (Apache-2.0).
_UPSTREAM_RELEASE_ROOT = "https://github.com/Peterande/storage/releases/download/dfinev1.0"
#: GitHub Release of this repository that mirrors the COCO detection checkpoints, byte for
#: byte. A release tag is immutable in practice (``tools/mirror_weights.py`` refuses to
#: overwrite an asset), and every file is checked against the SHA-256 pinned below.
NITID_WEIGHTS_TAG = "weights-v1"
NITID_WEIGHTS_RELEASE_ROOT = (
    f"https://github.com/Nitidio/nitid/releases/download/{NITID_WEIGHTS_TAG}"
)
# Pinned to a commit so that the files (and the SHA-256 values in studio/models.lock.json)
# cannot change under a release; ``resolve/main`` would follow every later push.
_SEGMENT_REVISION = "79572c466448db97aa2b2f029c907d8e6b2a42fc"
_SEGMENT_RELEASE_ROOT = f"https://huggingface.co/ArgoSA/D-FINE-seg/resolve/{_SEGMENT_REVISION}"


@dataclass(frozen=True)
class ModelAsset:
    """One pretrained-weight variant for a D-FINE architecture."""

    model: str
    task: str
    weights: str
    url: str
    filename: str
    sha256: str | None = None
    notice: str | None = None
    #: Where the file was first published when ``url`` is a mirror of it (provenance only;
    #: nitid never downloads from here when ``url`` is set to the mirror).
    upstream_url: str | None = None

    @property
    def name(self) -> str:
        """Compatibility label used in messages and checkpoint metadata."""
        return self.model


def _asset(
    model: str,
    weights: str,
    checkpoint: str,
    *,
    task: str = "detect",
    release_root: str = _UPSTREAM_RELEASE_ROOT,
    sha256: str | None = None,
    notice: str | None = None,
    upstream_root: str | None = None,
) -> ModelAsset:
    return ModelAsset(
        model=model,
        task=task,
        weights=weights,
        url=f"{release_root}/{checkpoint}",
        filename=(
            f"dfine_seg_{model.removeprefix('dfine_')}_{weights}_wrapped.pth"
            if task == "segment"
            else (
                f"dfine_semantic_{model.removeprefix('dfine_')}_{weights}_init_wrapped.pth"
                if task == "semantic"
                else f"{model}_{weights}_wrapped.pth"
            )
        ),
        sha256=sha256,
        notice=notice,
        upstream_url=None if upstream_root is None else f"{upstream_root}/{checkpoint}",
    )


def _mirrored_coco(model: str, sha256: str, *, notice: str | None = None) -> ModelAsset:
    """COCO detection checkpoint served from nitid's own ``weights-v1`` release."""
    return _asset(
        model,
        "coco",
        f"{model}_coco.pth",
        release_root=NITID_WEIGHTS_RELEASE_ROOT,
        upstream_root=_UPSTREAM_RELEASE_ROOT,
        sha256=sha256,
        notice=notice,
    )


_OBJECTS365_NOTICE = (
    "These obj2coco weights were pre-trained on Objects365. The D-FINE authors say such "
    "checkpoints may be subject to the Objects365 dataset terms and should not be assumed to "
    "be commercially cleared; nitid has not established what those terms allow (see "
    "THIRD_PARTY_NOTICES.md). The default weights (coco) carry no such note."
)

_NANO_DETECT_NOTICE = (
    "nitid1n detection weights are trained on COCO train2017 only: there is no "
    "Objects365 pre-trained variant, unlike nitid1s/m/l/x."
)

MODEL_REGISTRY: dict[str, dict[str, ModelAsset]] = {
    "dfine_n": {
        "coco": _mirrored_coco(
            "dfine_n",
            "41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c",
            notice=_NANO_DETECT_NOTICE,
        ),
    },
    "dfine_s": {
        "obj2coco": _asset(
            "dfine_s",
            "obj2coco",
            "dfine_s_obj2coco.pth",
            notice=_OBJECTS365_NOTICE,
        ),
        "coco": _mirrored_coco(
            "dfine_s",
            "48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89",
        ),
    },
    "dfine_m": {
        "obj2coco": _asset(
            "dfine_m",
            "obj2coco",
            "dfine_m_obj2coco.pth",
            notice=_OBJECTS365_NOTICE,
        ),
        "coco": _mirrored_coco(
            "dfine_m",
            "b44a7586bf490858c7b8bce9e44bd025cb88724df9a07a8deb3ae1c12e608195",
        ),
    },
    "dfine_l": {
        "obj2coco": _asset(
            "dfine_l",
            "obj2coco",
            "dfine_l_obj2coco_e25.pth",
            notice=_OBJECTS365_NOTICE,
        ),
        "coco": _mirrored_coco(
            "dfine_l",
            "f1d76b20c06610e03fa833ac9524337635e5e74204f22f4f8721174f19303d78",
        ),
    },
    "dfine_x": {
        "obj2coco": _asset(
            "dfine_x",
            "obj2coco",
            "dfine_x_obj2coco.pth",
            notice=_OBJECTS365_NOTICE,
        ),
        "coco": _mirrored_coco(
            "dfine_x",
            "9a82252f2d0426b2c24e99905c36c33a4ea850f247c247bda76fb5f76daea123",
        ),
    },
}

SEGMENT_MODEL_REGISTRY: dict[str, dict[str, ModelAsset]] = {
    model: {
        "coco": _asset(
            model,
            "coco",
            f"dfine_seg_{model.removeprefix('dfine_')}_coco.pt",
            task="segment",
            release_root=_SEGMENT_RELEASE_ROOT,
        )
    }
    for model in ("dfine_n", "dfine_s", "dfine_m", "dfine_l", "dfine_x")
}
SEMANTIC_MODEL_REGISTRY: dict[str, dict[str, ModelAsset]] = {
    model: {
        "coco": _asset(
            model,
            "coco",
            f"dfine_seg_{model.removeprefix('dfine_')}_coco.pt",
            task="semantic",
            release_root=_SEGMENT_RELEASE_ROOT,
        )
    }
    for model in ("dfine_n", "dfine_s", "dfine_m", "dfine_l", "dfine_x")
}

DEFAULT_WEIGHTS = "coco"
_MODEL_ALIASES = {
    "n": "dfine_n",
    "s": "dfine_s",
    "m": "dfine_m",
    "l": "dfine_l",
    "x": "dfine_x",
    "d_fine_n": "dfine_n",
    "d_fine_s": "dfine_s",
    "d_fine_m": "dfine_m",
    "d_fine_l": "dfine_l",
    "d_fine_x": "dfine_x",
}
_WEIGHT_ALIASES = {
    "default": DEFAULT_WEIGHTS,
    "objects365_coco": "obj2coco",
    "objects365_to_coco": "obj2coco",
    "coco_only": "coco",
}


def _normalize_model(model: str) -> str:
    key = model.lower().replace("-", "_")
    return _MODEL_ALIASES.get(key, key)


def _normalize_weights(weights: str) -> str:
    if not isinstance(weights, str):
        raise TypeError("weights must be a string")
    key = weights.lower().replace("-", "_")
    return _WEIGHT_ALIASES.get(key, key)


def _registry(task: str) -> dict[str, dict[str, ModelAsset]]:
    resolved_task = normalize_task(task)
    if resolved_task == "detect":
        return MODEL_REGISTRY
    if resolved_task == "segment":
        return SEGMENT_MODEL_REGISTRY
    return SEMANTIC_MODEL_REGISTRY


def list_models(task: str = "detect") -> list[str]:
    """Return supported D-FINE architecture names."""
    return sorted(_registry(task))


def list_weights(model: str, *, task: str = "detect") -> list[str]:
    """Return canonical pretrained-weight variants for an architecture."""
    model_key = _normalize_model(model)
    registry = _registry(task)
    if model_key not in registry:
        choices = ", ".join(list_models(task))
        raise ValueError(f"Unknown model {model!r}. Choose one of: {choices}")
    return sorted(registry[model_key])


def get_model_asset(
    model: str,
    weights: str = "default",
    *,
    task: str = "detect",
) -> ModelAsset:
    """Resolve a model architecture and pretrained-weight variant."""
    model_key = _normalize_model(model)
    resolved_task = normalize_task(task)
    registry = _registry(resolved_task)
    if model_key not in registry:
        choices = ", ".join(list_models(resolved_task))
        raise ValueError(f"Unknown model {model!r}. Choose one of: {choices}")

    weights_key = _normalize_weights(weights)
    variants = registry[model_key]
    if weights_key not in variants:
        choices = ", ".join(sorted(variants))
        raise ValueError(
            f"Unknown weights {weights!r} for {model_key}. Choose one of: {choices}, default"
        )
    return variants[weights_key]


def _verify_sha256(path: Path, expected: str | None) -> None:
    if expected is None:
        return
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != expected:
        raise RuntimeError(
            f"Checksum mismatch for downloaded checkpoint {path.name}: "
            f"expected {expected}, got {digest}"
        )


def resolve_output_path(asset: ModelAsset, output: str | Path | None = None) -> Path:
    """Resolve output file path from a file path, directory path, or None."""
    if output is None:
        return Path(asset.filename)

    path = Path(output)
    if path.suffix == ".pth":
        return path
    return path / asset.filename


def download_model(
    model: str,
    *,
    task: str = "detect",
    weights: str = "default",
    output: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Download and wrap an official checkpoint for ``model`` and ``weights``."""
    asset = get_model_asset(model, weights, task=task)
    out_path = resolve_output_path(asset, output)

    if out_path.exists() and not force:
        print(f"{out_path} already exists. Use force=true to overwrite.")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_filename = Path(urlparse(asset.url).path).name
    with (
        as_file(COCO_NAMES) as names,
        tempfile.TemporaryDirectory(prefix="nitid-download-") as tmp_dir,
    ):
        raw_path = Path(tmp_dir) / raw_filename
        print(f"Downloading {asset.model} weights={asset.weights} from {asset.url}")
        if asset.notice:
            print(f"Notice: {asset.notice}")
        urlretrieve(asset.url, raw_path)  # noqa: S310 - the URL is pinned in the model registry
        _verify_sha256(raw_path, asset.sha256)
        print(f"Converting to nitid checkpoint: {out_path}")
        if asset.task == "semantic":
            _wrap_semantic_initialization(raw_path, asset, names, out_path)
        else:
            convert_checkpoint(
                weights=str(raw_path),
                config=make_model_config(asset.model, task=asset.task),
                names_file=str(names),
                output=str(out_path),
                trust_checkpoint=asset.sha256 is not None,
            )

    return out_path


def _wrap_semantic_initialization(
    raw_path: Path,
    asset: ModelAsset,
    names_path: Path,
    output_path: Path,
) -> None:
    """Build a semantic checkpoint initialized from compatible instance weights."""
    from collections.abc import Mapping

    from dfine.nn.build import build_model
    from dfine.nn.transfer import compatible_pretrained_state
    from dfine.utils.checkpoint import save_checkpoint, torch_load

    # The download was checked against the SHA-256 pinned in the registry, so a full-pickle
    # fallback is acceptable here; without a pinned hash the load stays safe-only.
    raw_checkpoint = torch_load(raw_path, trust=asset.sha256 is not None)
    if not isinstance(raw_checkpoint, Mapping):
        raise TypeError("Downloaded checkpoint must contain a state mapping")
    ema = raw_checkpoint.get("ema")
    if isinstance(ema, Mapping) and isinstance(ema.get("module"), Mapping):
        state = dict(ema["module"])
    else:
        model_state = raw_checkpoint.get("model", raw_checkpoint)
        if not isinstance(model_state, Mapping):
            raise TypeError("Downloaded checkpoint has no model state mapping")
        state = dict(model_state)

    with names_path.open() as names_file:
        import yaml

        names_config = yaml.safe_load(names_file) or {}
    raw_names = names_config.get("names", {})
    names = (
        {index: str(name) for index, name in enumerate(raw_names)}
        if isinstance(raw_names, list)
        else {int(index): str(name) for index, name in raw_names.items()}
    )
    config = make_model_config(asset.model, task="semantic", num_classes=len(names))
    model = build_model(config)
    compatible = compatible_pretrained_state(state, model)
    load_result = model.load_state_dict(compatible, strict=False)
    mask_fuser_keys = {key for key in model.state_dict() if key.startswith("decoder.mask_decoder.")}
    if not mask_fuser_keys.issubset(compatible):
        raise RuntimeError(
            "Instance checkpoint is incompatible with the semantic feature-fusion head"
        )
    if load_result.unexpected_keys:
        raise RuntimeError(
            f"Unexpected semantic initialization keys: {load_result.unexpected_keys}"
        )
    save_checkpoint(output_path, model, config, names)
