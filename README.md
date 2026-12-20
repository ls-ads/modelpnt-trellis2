# modelpnt · TRELLIS.2

Source package for a research or evaluation run of TRELLIS.2 at 512. The input is one cropped RGBA cutout named `source.png`. The main output is a textured `candidate.glb`. The recipe also returns `result.json`, `validation.json` and two previews when rendering is available. Review geometry before use. A successful file transfer is no guarantee of a watertight mesh.

## Install and verify

Clone this repository at a reviewed revision. Install the [modelpnt CLI](https://github.com/ls-ads/modelpnt) separately. Keep the directory structure intact. No copy into the CLI installation is necessary. The CLI reads `recipes/trellis2-512/recipe.ini` directly. The manifest `modelpnt.json` describes this package. The website import file `registry.json` contains restricted metadata only. Public hosted execution is disabled.

From this directory, use Python 3.10 or newer to check the snapshot without network access.

~~~sh
python -B -m unittest -v test_package
~~~

`SHA256SUMS` covers the manifest, registry entry, source license and recipe payload. Check the repository revision separately before trusting the checksums. Only source files are included. No wheels, engines, trained weights, sample assets or account configuration ship in this package.

## Research run

Use a compatible NVIDIA card with at least 24 GB and CUDA compute capability up to 9.0. The native code targets PyTorch 2.6.0 and CUDA 12.4. Request permission for [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) before staging. Use your own private bucket, a staged weights prefix and a fresh run prefix. Replace uppercase placeholders. Configure modelpnt locally following its own documentation.

~~~sh
modelpnt --recipe recipes/trellis2-512/recipe.ini input plan --bucket BUCKET --prefix WEIGHTS
modelpnt --recipe recipes/trellis2-512/recipe.ini podsession plan --bucket BUCKET --prefix RUN --weights-prefix WEIGHTS --ssh-files --direct-weights --worker-https --worker-base-image --secure --gpu "NVIDIA GeForce RTX 4090" --max-life-s 3600 --idle-s 600 --first-job-grace-s 600
~~~

Plans can contact providers. Neither command rents a GPU. Review staged file access, price, placement and hard stop before any paid start. The example uses a stock image and prepares the dependencies on the Pod. The resident worker needs SSH. Keep the API private. Stop the test session and confirm the provider has removed it when finished.

## Benchmark method

1. Record package revision, recipe checksum, CLI revision, card, provider, price and hard limits. Measure allocation to SSH and SSH to readiness separately. Capture install, weights and pipeline load seconds.
2. Use an authorized RGBA cutout for a separate warm-up. Supply the same input bytes in each comparison. Use seed 42, decimation target 700 and texture size 512. Measure at least three warm repetitions per variant.
3. Compare admission, sampling, export, collection, end-to-end latency and cost per successful output. Report failed jobs too. Confirm input and output digests, material references, triangle count, degenerate faces and open boundaries. Inspect both previews. Do not assume deterministic output hashes across runs.
4. Share only aggregate measurements with model version, hardware, units and sample count. Keep inputs and provider receipts private.

## Optional native wheels

Version 1.1.0 includes source tools for an experimental private RTX 4090 wheel cache. Use the CLI and [native build procedure](https://github.com/ls-ads/modelpnt/blob/096215424b83dfb779ef86e767f94e2a85c96e94/recipes/trellis2-512/README.md) at the exact source commit in `modelpnt.json`. The default recipe stays unchanged. Keep generated archives private. A matching GPU alone is insufficient for restore. The runtime, ABI and driver must also match. Measure preparation and verify the first output on each host before drawing performance conclusions.

## Updating this package

The files under `recipes/` and the original `LICENSE` are copied byte for byte from the Git commit identified by `modelpnt.json`. A maintainer with the matching local checkout can verify them offline.

~~~sh
python -B refresh.py ../modelpnt COMMIT --check
~~~

Pass the full 40-character commit ID. Omit `--check` only to regenerate the snapshot. Add `--native` for a revision containing the optional native build tools, including when checking such a revision. Never publish generated native packages without a separate redistribution review. Before releasing changes, update the package version in the generator, inspect the diff, check the licenses and rerun tests.

## License and use

The integration source is [GPL-3.0-only](LICENSE). The model and its dependencies carry their own terms. The [TRELLIS.2 upstream license](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/LICENSE) does not cover every component. The pinned [nvdiffrast](https://github.com/NVlabs/nvdiffrast/blob/v0.4.0/LICENSE.txt) and [nvdiffrec](https://github.com/NVlabs/nvdiffrec/blob/b296927cc7fd01c2ac1087c8065c4d7248f72da4/LICENSE.txt) terms restrict use to research or evaluation. The default alpha-only setting avoids loading the separately restricted background model. Do not offer paid inference with this configuration. The source recipe's output acknowledgment grants no additional rights.
