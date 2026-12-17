# ADR-0007: nitid serves the COCO detection weights from its own release

- **Status**: Accepted (2026-12-17, by the project owner)
- **Date**: 2026-12-17
- **Deciders**: Jorge Abrines (Vaelsys)
- **Related**: [ADR-0006](0006-coco-default-detection-weights.md),
  [`docs/pretrained-weights.md`](../pretrained-weights.md),
  [`docs/licensing/studio-weights.md`](../licensing/studio-weights.md)

## Context

- Up to 0.11.0, `NITID("nitid1s")` and `nitid download` fetched the default `coco` detection
  checkpoints from the D-FINE authors' release `Peterande/storage@dfinev1.0`. nitid did not
  control that host: if the files moved or the release were deleted, every default download would
  break, and only `nitid1n` had a SHA-256 pinned, so a changed file would load unnoticed for s/m/l/x.
- The licence audit of 2026-11-18 (`studio/models.lock.json`) marks the five COCO detection
  checkpoints `hostable: true` (Apache-2.0, pinned tag, SHA-256 verified, licence carried) and says
  "a legal decision by the owner is still required". The `obj2coco` ones are `hostable: false`.
- The owner asked on 2026-12-17 to keep the COCO weights in the nitid repository and download them
  from there, like the code did from Peterande.

## Options considered

1. **Keep downloading from upstream.** No work; keeps the dependency on a host nitid does not control.
2. **Commit the files to git (or Git LFS).** 515 MB in the history of every clone, or an LFS quota.
   Rejected.
3. **Mirror the files, byte for byte, in a GitHub Release of Nitidio/nitid (`weights-v1`).** Free,
   served by GitHub's CDN, same mechanism as `datasets-v1`. Chosen.
4. **Also mirror `obj2coco`.** Rejected: redistributing Objects365-pretrained weights is exactly
   what ADR-0006 avoided.

## Decision

- Release `weights-v1` holds `dfine_{n,s,m,l,x}_coco.pth` (unmodified), `LICENSE-D-FINE.txt`,
  `NOTICE.md` and `SHA256SUMS`. It is built and published by `.github/workflows/weights-release.yml`
  with `tools/mirror_weights.py`, which downloads from upstream and checks every file against the
  SHA-256 pinned in the registry, then downloads the release again to verify it.
- `dfine/utils/downloads.py` points the `coco` detection entries at that release
  (`NITID_WEIGHTS_RELEASE_ROOT`), pins the SHA-256 of all five and keeps `upstream_url` as provenance.
- `obj2coco` and the segmentation weights (Hugging Face `ArgoSA/D-FINE-seg`) are unchanged.
- Published assets are never overwritten; a changed file means a new tag (`weights-v2`).

## Consequences

- Default downloads depend on Nitidio/nitid only, and every one of them is hash-checked.
- Because the hash is pinned, the wrapper may use the full-pickle fallback for these files
  (`trust_checkpoint=True`), as it already did for `nitid1n`.
- Older nitid versions keep downloading from upstream; only 0.12.0 and later use the mirror.
- Deleting the `weights-v1` release, or one of its assets, breaks downloads for every released
  version that points at it. Treat it as immutable.
- Revisit if the D-FINE authors publish new COCO checkpoints, or to mirror the segmentation weights.
