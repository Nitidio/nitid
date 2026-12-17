# Pretrained weights: where nitid downloads them from

`NITID("nitid1s")`, `nitid download model=nitid1s` and Nitid Studio download the official
pretrained checkpoint the first time you use a model, wrap it into a self-contained nitid checkpoint
(config + weights + class names) and reuse that file afterwards.

## The short version

Think of the weights as a book that the D-FINE authors printed. Until 0.11.0 nitid sent every user
to the authors' shop to buy a copy. From 0.12.0 nitid keeps its own copies of the same printing on
its own shelf (a GitHub Release of this repository) and checks every page against a fingerprint
(SHA-256) before handing it over. Same book, our shelf, and a fingerprint check every time.

## Where each file comes from

| Task | Weights | Sizes | Downloaded from | SHA-256 checked |
|---|---|---|---|---|
| `detect` | `coco` (default) | n, s, m, l, x | [Nitidio/nitid release `weights-v1`](https://github.com/Nitidio/nitid/releases/tag/weights-v1) | yes |
| `detect` | `obj2coco` (opt-in) | s, m, l, x | [Peterande/storage `dfinev1.0`](https://github.com/Peterande/storage/releases/tag/dfinev1.0) | no |
| `segment`, `semantic` | `coco` | n, s, m, l, x | Hugging Face `ArgoSA/D-FINE-seg` (pinned commit) | no |

The `weights-v1` files are byte-identical copies of the D-FINE authors' COCO checkpoints
(`dfine_<size>_coco.pth`), redistributed under their Apache-2.0 licence, which ships in the
release as `LICENSE-D-FINE.txt` with a `NOTICE.md`. The `obj2coco` checkpoints are not mirrored:
they were pretrained on Objects365, whose terms nitid has not cleared
(see [ADR-0006](adr/0006-coco-default-detection-weights.md) and `THIRD_PARTY_NOTICES.md`).

Network: a machine that downloads the default weights needs HTTPS to `github.com` and
`release-assets.githubusercontent.com` (GitHub redirects release downloads there; older setups
used `objects.githubusercontent.com`).

## Checking a download yourself

```bash
curl -LO https://github.com/Nitidio/nitid/releases/download/weights-v1/dfine_s_coco.pth
curl -LO https://github.com/Nitidio/nitid/releases/download/weights-v1/SHA256SUMS
sha256sum -c SHA256SUMS --ignore-missing
```

nitid does the same check before it wraps the file and stops with `Checksum mismatch` if it fails.

## For maintainers: how the release is made

The release is produced by a workflow, not by hand, so anyone can reproduce it:

1. `dfine/utils/downloads.py` names the tag (`NITID_WEIGHTS_TAG = "weights-v1"`) and pins, for each
   mirrored file, the SHA-256 and the `upstream_url` it was copied from. These hashes match
   `studio/models.lock.json` (a unit test checks it).
2. Pushing the tag `weights-v1` runs `.github/workflows/weights-release.yml`:
   - `python -m tools.mirror_weights build --out dist-weights` downloads every file from upstream,
     refuses any whose SHA-256 differs, and adds the licence, the notice and `SHA256SUMS`;
   - the workflow creates the release (marked pre-release and never "latest", so it does not hide
     the package releases) or uploads only the assets that are missing;
   - `python -m tools.mirror_weights verify` downloads every file from the published release and
     checks its hash.
3. Assets are never overwritten (`--clobber` is not used): released nitid versions pin their hashes.
   To change a file, add a new tag (`weights-v2`) in `downloads.py`, push it, and release nitid.

The tag pattern `weights-v*` does not match the package release pattern `v*`, so a weights tag never
publishes to PyPI, and the package release never touches the weights.

Run the opt-in network test to download the nano model from the release through the public API:

```bash
NITID_NETWORK_TESTS=1 uv run pytest tests/integration/test_mirror_weights_cli.py
```

Decision record: [ADR-0007](adr/0007-host-coco-detection-weights.md).
