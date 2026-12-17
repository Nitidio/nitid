"""Build and check nitid's own mirror of the COCO detection checkpoints.

``NITID("nitid1s")`` and ``nitid download`` fetch the default ``coco`` detection weights from
the GitHub Release ``weights-v1`` of Nitidio/nitid (``NITID_WEIGHTS_RELEASE_ROOT`` in
``dfine/utils/downloads.py``), not from the upstream D-FINE storage. This tool produces the
files of that release and checks the published release afterwards::

    python -m tools.mirror_weights build --out dist-weights        # download upstream, verify
    python -m tools.mirror_weights build --out dist-weights --offline-from ~/weights
    python -m tools.mirror_weights verify                          # download from the mirror

``build`` writes, for every registry entry whose ``url`` points at the mirror:

    dfine_<size>_coco.pth   the upstream file, byte for byte (SHA-256 checked before it is kept)
    LICENSE-D-FINE.txt      the Apache-2.0 text of Peterande/D-FINE (studio/notices/...)
    NOTICE.md               where the files come from and why obj2coco is not mirrored
    SHA256SUMS              ``sha256sum -c`` compatible, every file except itself
    release-notes.md        body of the GitHub Release (not uploaded as an asset)

``verify`` downloads every mirrored file from the published release and checks its SHA-256,
so a missing or wrong asset fails loudly. The workflow ``.github/workflows/weights-release.yml``
runs both on a ``weights-v*`` tag. Human guide: ``docs/pretrained-weights.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve

from dfine.utils.downloads import (
    MODEL_REGISTRY,
    NITID_WEIGHTS_RELEASE_ROOT,
    NITID_WEIGHTS_TAG,
    ModelAsset,
)

ROOT = Path(__file__).resolve().parents[1]
LICENSE_SOURCE = ROOT / "studio" / "notices" / "Peterande-D-FINE" / "LICENSE"
LICENSE_NAME = "LICENSE-D-FINE.txt"
NOTICE_NAME = "NOTICE.md"
CHECKSUMS_NAME = "SHA256SUMS"
NOTES_NAME = "release-notes.md"

Fetch = Callable[[str, Path], object]

NOTICE_TEXT = f"""# nitid pretrained weights, release {NITID_WEIGHTS_TAG}

These files are unmodified copies of the official D-FINE COCO checkpoints published by the
D-FINE authors (Peng et al.) at
https://github.com/Peterande/storage/releases/tag/dfinev1.0
(source code: https://github.com/Peterande/D-FINE).

They are redistributed by the nitid project under the Apache License 2.0
({LICENSE_NAME}, the licence text of Peterande/D-FINE and Peterande/storage). The files are
byte-identical to the upstream assets: {CHECKSUMS_NAME} lists their SHA-256, which match the
values pinned in nitid's dfine/utils/downloads.py and studio/models.lock.json.

Training data: COCO train2017 only. The Objects365-pretrained "obj2coco" checkpoints are NOT
mirrored here; nitid still downloads them from the upstream release when asked for with
weights="obj2coco" (see THIRD_PARTY_NOTICES.md in the nitid repository).

nitid downloads these files, checks their SHA-256 and wraps them into self-contained nitid
checkpoints (config + model + names) on the user's machine.
"""


def mirrored_assets() -> list[ModelAsset]:
    """Registry entries served from nitid's release, in size order (n, s, m, l, x)."""
    order = {"dfine_n": 0, "dfine_s": 1, "dfine_m": 2, "dfine_l": 3, "dfine_x": 4}
    assets = [
        asset
        for variants in MODEL_REGISTRY.values()
        for asset in variants.values()
        if asset.url.startswith(f"{NITID_WEIGHTS_RELEASE_ROOT}/")
    ]
    return sorted(assets, key=lambda asset: order.get(asset.model, 99))


def asset_filename(asset: ModelAsset) -> str:
    """File name of the asset in the release (the last segment of its URL)."""
    return Path(urlparse(asset.url).path).name


def sha256_of(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _check_pinned(asset: ModelAsset) -> str:
    if asset.sha256 is None or asset.upstream_url is None:
        raise ValueError(
            f"{asset.model}/{asset.weights} points at the mirror but has no pinned sha256 "
            "or upstream_url; refusing to publish an unverified file"
        )
    if asset_filename(asset) != Path(urlparse(asset.upstream_url).path).name:
        raise ValueError(f"{asset.model}/{asset.weights}: mirror and upstream names differ")
    return asset.sha256


def release_notes(assets: Sequence[ModelAsset]) -> str:
    """Markdown body of the GitHub Release."""
    rows = "\n".join(
        f"| `{asset_filename(a)}` | `nitid1{a.model.removeprefix('dfine_')}` "
        f"(D-FINE-{a.model.removeprefix('dfine_').upper()}) | {a.task} | COCO train2017 | "
        f"`{a.sha256}` |"
        for a in assets
    )
    return f"""Pretrained detection weights that `nitid` downloads. This is not a library release: \
it does not change the `nitid` package by itself.

## Assets

| File | Model | Task | Training data | SHA-256 |
|---|---|---|---|---|
{rows}

`{CHECKSUMS_NAME}` lists the SHA-256 of every file (`sha256sum -c {CHECKSUMS_NAME}`). The same \
values are pinned in `dfine/utils/downloads.py` and `studio/models.lock.json`, and nitid refuses \
a download that does not match.

## Where it is used

From nitid 0.12.0, `NITID("nitid1s")`, `nitid download model=nitid1s` and Nitid Studio download \
the default `coco` detection weights from this release instead of from the upstream D-FINE \
storage. Segmentation weights and the opt-in `obj2coco` weights still come from their upstream \
hosts. See `docs/pretrained-weights.md`.

## Licences and attribution

- The `.pth` files are unmodified copies of the official D-FINE checkpoints from \
https://github.com/Peterande/storage/releases/tag/dfinev1.0 (D-FINE: Peng et al., \
https://github.com/Peterande/D-FINE), byte-identical to the upstream assets.
- Licence: Apache License 2.0, `{LICENSE_NAME}`. `{NOTICE_NAME}` records the source.
- The Objects365-pretrained `obj2coco` checkpoints are deliberately not mirrored \
(see `THIRD_PARTY_NOTICES.md`).

Built by `tools/mirror_weights.py` from the registry in `dfine/utils/downloads.py`.
"""


def build(
    out: Path,
    *,
    offline_from: Path | None = None,
    fetch: Fetch = urlretrieve,
    license_source: Path = LICENSE_SOURCE,
) -> list[Path]:
    """Write the release files into ``out`` and return the asset paths (notes excluded)."""
    assets = mirrored_assets()
    if not assets:
        raise ValueError("No registry entry points at the nitid weights release")
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for asset in assets:
        expected = _check_pinned(asset)
        name = asset_filename(asset)
        target = out / name
        if offline_from is not None:
            source = offline_from / name
            if not source.is_file():
                raise FileNotFoundError(f"{source} is missing (--offline-from)")
            shutil.copyfile(source, target)
        else:
            print(f"Downloading {asset.upstream_url}")
            fetch(str(asset.upstream_url), target)
        digest = sha256_of(target)
        if digest != expected:
            target.unlink()
            raise RuntimeError(f"{name}: expected sha256 {expected}, got {digest}")
        print(f"  ok {name} {digest}")
        written.append(target)

    license_path = out / LICENSE_NAME
    shutil.copyfile(license_source, license_path)
    notice_path = out / NOTICE_NAME
    notice_path.write_text(NOTICE_TEXT, encoding="utf-8")
    written += [license_path, notice_path]

    sums = "".join(f"{sha256_of(path)}  {path.name}\n" for path in written)
    checksums = out / CHECKSUMS_NAME
    checksums.write_text(sums, encoding="utf-8")
    written.append(checksums)
    (out / NOTES_NAME).write_text(release_notes(assets), encoding="utf-8")
    return written


def verify(*, fetch: Fetch = urlretrieve) -> list[str]:
    """Download every mirrored asset from the release; return the problems found."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="nitid-mirror-") as tmp:
        for asset in mirrored_assets():
            name = asset_filename(asset)
            target = Path(tmp) / name
            try:
                fetch(asset.url, target)
            except Exception as error:  # noqa: BLE001 - every failure is reported, not raised
                problems.append(f"{name}: download failed from {asset.url}: {error}")
                continue
            digest = sha256_of(target)
            if digest != asset.sha256:
                problems.append(f"{name}: expected sha256 {asset.sha256}, got {digest}")
            else:
                print(f"  ok {asset.url} {digest}")
            target.unlink()
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="write the release files")
    build_parser.add_argument("--out", type=Path, required=True)
    build_parser.add_argument(
        "--offline-from", type=Path, help="take the upstream files from this folder"
    )
    sub.add_parser("verify", help="download from the published release and check sha256")
    sub.add_parser("tag", help="print the release tag the registry points at")
    args = parser.parse_args(argv)

    if args.command == "tag":
        print(NITID_WEIGHTS_TAG)
        return 0
    if args.command == "build":
        for path in build(args.out, offline_from=args.offline_from):
            print(path)
        return 0
    problems = verify()
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
