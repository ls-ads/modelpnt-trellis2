# modelpnt-trellis2 compiler pilot

This is a component benchmark for the pinned
[Microsoft weights](https://huggingface.co/microsoft/TRELLIS.2-4B).
The packaged 512 recipe stays unchanged. Nothing in this directory is
automatically deployed.

The default profile targets block zero of the 30-block structure flow.
Use --checkpoint with a key from adapter.FILES, --first and --count (1 to 8)
to select adjacent transformer blocks. Supply the number of active sites
with --tokens. Dense structure needs 4096. For sparse flows, bucket by exact
length, retain one row per site and provide per-example cosine and sine
phases in the same coordinate order. Do not pad active tokens. The benchmark
uses synthetic phase grids and independent random hidden states, conditioning
and time modulation. Reference attention uses the checked Microsoft dense
block with PyTorch SDPA. For sparse flows this only compares the equal-length
tensor math. It does not validate upstream sparse packing or sampling.

Use --checkpoint with a key from sparse.FILES, --stage 0 to 3, --first
and --count 1 for a shape or texture ConvNeXt block. The profile uses an
offset-by-offset PyTorch reference and a single gather plus GEMM candidate.
The reference timing is not native sparse kernel performance. Use --part input, output, subdivision (shape only) or upsample to build
the other decoder stages. The upsampling test uses three chosen children
per site. Assemble child indices from the actual subdivision mask before
real inference. Mesh extraction and texture baking remain outside the graphs.

The compiler contains no weights or generated engines. Review the upstream
terms and adapter before running. Keep inputs and generated artifacts private.

## Rebuild

Use Linux x86-64, Python 3.12.11 and an NVIDIA driver compatible with CUDA
12.4. Install in a fresh virtual environment. Direct dependencies are pinned,
transitive dependencies can vary.

```sh
uv pip install --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu124 --index https://pypi.nvidia.com -r compiler/requirements.txt
cd compiler
python -B -m unittest discover
python -c "from pathlib import Path; import adapter; adapter.fetch(Path('/tmp/checkpoint'))"
python build.py --weights /tmp/checkpoint --out /tmp/private-build --precision bf16 --batch 1 --level 5
```

The default device is A100 SM80. To target another device, rebuild there
with the GPU name token and compute capability (e.g. --gpu L4 --sm 89).
Select --precision fp32, fp16 or bf16 and --batch 1, 2, 4, 8, 16 or 32
subject to available memory. --workspace-mib controls TensorRT workspace.
Unvalidated combinations are experiments. Do not reuse plans on other devices.

Both runtimes must pass two synthetic examples, minimum item cosine 0.999 and
maximum relative L2 0.02. The report contains compiler versions, input profile,
source and artifact hashes, build time, and median CUDA time after three
warmups. These checks do not certify mesh quality or throughput of the pipeline.
A failed report must never be deployed.

The sweep command runs two decoder probes and the first two blocks of each
flow at TensorRT level 3. Use a fresh, trusted, private directory for output.
A timing cache can be reused between blocks of the same profile on the same
device. The cache stores tactic timings. Each block gets its own weights and
engine. Never load caches or engines from untrusted sources.

```sh
python sweep.py /tmp/checkpoint /tmp/private-sweep
```

## What has been checked

- [Connected voxel grids](results/conv.json) cover all 32 blocks per
  decoder at batch two. Each input has 512 sites in shuffled order.
- [Decoder stages](results/decoder-stages.json) cover the projections,
  shape subdivision heads and upsampling with known child indices.
  The initial export inferred incompatible reshape dimensions. The
  current export uses explicit channel widths and flattened row indices.
- [Flow results](results/a100-flows.json) measure independent synthetic
  trajectories through 30 blocks with native input and output projections.
  All five fully compiled flows failed the final numerical criterion.
  No tested route has end-to-end image or mesh qualification.
- [Mixed routes](results/routes-margin.json) reserve a calibration margin
  and test selected substitutions on four new inputs. A selected bit
  identifies a five-block group. These are research measurements.

Run from this directory using the verified local snapshots. Use private,
new output directories. The full flow test deliberately exits nonzero on
excessive drift. Inspect the reports before testing any saved segments.
The routing check only accepts trusted build folders, loads GPU executables
and never promotes a candidate.

```sh
python conv_grid.py /tmp/checkpoint /tmp/conv
python decoder_grid.py /tmp/checkpoint /tmp/stages
python all_flows.py /tmp/checkpoint /tmp/flow-checks
python routing.py /tmp/checkpoint /tmp/flow-checks
```

## Attention and downstream checks

The current [ordered flow results](results/ordered-flows.json) and
[decoder checks](results/ordered-decoder.json) supersede earlier runs using
the default stream. Always use a non-null ordered CUDA stream.

Use --ort-attention fp16 or fp32 on a flow build to emit a separate graph
with ONNX Runtime's com.microsoft MultiHeadAttention. The standard model.onnx
remains the TensorRT input. Both use identical weights and input shapes.
The [single-block search](results/attention.json) and [full FP16 attention
test](results/fused.json) measure different scopes. Full chains still fail
the projected-output criterion. Use the native model as the reference.

```sh
python attention_grid.py /tmp/checkpoint /tmp/attention-test
python all_flows.py /tmp/checkpoint /tmp/fused-checks fp16
python latents.py /tmp/checkpoint /tmp/latents.safetensors
```

Run grid_inputs.py in the [structure decoder repository](https://github.com/ls-ads/modelpnt-trellis-image-large)
with a trusted FP16 decoder build, decoder snapshot, latent file and a new
pooled mask file. Then run the following here.

```sh
python geometry.py /tmp/checkpoint /tmp/pooled.safetensors /tmp/diagnostic
python compare_geometry.py /tmp/diagnostic
```

The [three stress cases](results/geometry.json) deliberately emphasize
pooled-mask disagreement. Small changes upstream can cause large differences
in final geometry. Even the reference has open and non-manifold edges. These
tests use only zero image context. They exercise tensorized sparse convolutions
and flexible dual-grid splitting with explicit neighbors. They do not use the
native FlexGEMM or o-voxel CUDA kernels or produce a production UV atlas.
Keep the native structure decoder for geometry-sensitive work.

## Precision and trajectory experiments

The [pre-export comparison](results/precision.json) found drift in the
real-valued rotary rewrite. [Matching complex multiplication](results/rotation.json)
recovered zero relative L2 on the two PyTorch fixtures for every tower.
The exported ORT graphs still exceeded 2% across the five flows. No full
compiled tower is selected. The process exiting normally for these
diagnostic scripts indicates that the measurements completed.

```sh
python rotation_rounding.py
python precision.py /tmp/checkpoint
python rotation_grid.py /tmp/checkpoint
python trajectory.py /tmp/checkpoint /tmp/pooled.safetensors /tmp/path20 20
```

The [12-step run](results/trajectories.json) keeps the native mask and
compiles shape blocks 20 through 24 and texture blocks 15 through 24 at
the actual site count. Repeat with indices 1 and 8 and new output paths.
For each index, both backends use the same seeds and data. CUDA timings
sum the blocks in steps 2 through 12. They exclude denoising projections,
compilation, geometry extraction, and all other pipeline operations.

| Sites | TensorRT time change | ORT time change | TensorRT final cell IoU | ORT final cell IoU |
| ---: | ---: | ---: | ---: | ---: |
| 930 | -21.2% | -1.0% | 0.9864 | 0.9877 |
| 1008 | -20.1% | +0.8% | 0.9779 | 0.9849 |
| 3744 | -3.4% | +15.7% | 0.9899 | 0.9918 |

These are three selected unconditional examples. Preserve the native path
for exact occupancy and topology. No image-conditioned comparison, UV
baking, or deployment is implied. Use the modelpnt Colab launcher at
[tools/colab_compile](https://github.com/ls-ads/modelpnt/tree/codex/trellis-worker/tools/colab_compile)
to reproduce the component experiments with a local ledger.

## Photo-conditioned propagation on A100

Follow the [modelpnt Colab procedure](https://github.com/ls-ads/modelpnt/tree/f4c60cb/tools/colab_compile#paired-photo-experiment)
with modelpnt-rmbg2 2259e25, modelpnt-dinov3 4be2300 and
modelpnt-trellis-image-large 06ffb13. The paired runs change the mask
and image encoder together. The PyTorch structure decoder remains fixed.
Use the 512 diagnostic flows and the pinned pipeline's interval guidance
and rescaling. The [measurements](results/photographs.json) use two
photographs with matched seeds and per-coordinate noise.

| Photo | Mask and encoder | Changed structure cells | Final cell IoU | IoU with native grid |
| --- | --- | --- | --- | --- |
| Dog | ONNX | 0 | 99.999% | 99.999% |
| Dog | TensorRT | 0 | 100% | 100% |
| Pottery | ONNX | 43 | 67.761% | 97.377% |
| Pottery | TensorRT | 40 | 71.714% | 96.999% |

Cell IoU compares the sets of active 512-grid cells to the diagnostic
native reference. The control substitutes native occupancy while keeping
the candidate features for shape and texture. On pottery, the 95th
percentile displacement among matching cells fell from 0.632 to 0.146
voxels for ONNX and from 0.580 to 0.169 for TensorRT. Even the native
reference has boundary and non-manifold edges. A high overlap here
cannot establish visual quality or production equivalence.

For standalone reproduction, use one private scratch directory with
features.safetensors from the conditioning step. Run these phases from
their respective compiler directories on the same host.

```sh
python photographs.py guided /tmp/trellis2 /tmp/scratch /tmp/unused
# From modelpnt-trellis-image-large/compiler
python photo_masks.py /tmp/decoder /tmp/scratch
# Back in modelpnt-trellis2/compiler
python photographs.py meshes /tmp/trellis2 /tmp/scratch /tmp/meshes
python photographs.py fixedmeshes /tmp/trellis2 /tmp/scratch /tmp/fixed
```

## Denoising with native image features

The [Colab workflow](https://github.com/ls-ads/modelpnt/tree/7646abf/tools/colab_compile#isolate-compiled-shape-and-texture-denoising)
uses modelpnt-trellis-image-large 9b2ab29. Keep the mask, image encoder,
guided structure flow and occupancy decoder native. Compare two schedules
at the same site counts. The [selective run](results/photo-selective.json)
replaces shape blocks 20–24 and texture blocks 15–24. The
[full run](results/photo-full.json) replaces all 30 blocks of each
transformer in six groups of five. No group fell back to native in either
experiment. Each group passed its own validation on two intermediate inputs.

| Photo | Schedule | PyTorch ms | TensorRT ms | ONNX ms | TensorRT cell IoU | ONNX cell IoU |
| --- | --- | --- | --- | --- | --- | --- |
| Dog | Selective | 1738.74 | 1435.79 | 1759.93 | 99.9993% | 99.9996% |
| Dog | Full | 1752.50 | 681.28 | 1728.12 | 99.9974% | 99.9993% |
| Pottery | Selective | 2555.46 | 2434.03 | 2957.86 | 97.1316% | 97.2462% |
| Pottery | Full | 2553.32 | 1956.01 | 4338.97 | 94.4759% | 97.2259% |

Times sum the separate shape and texture medians over three trials with
rotated execution order. CUDA events include contiguous input copies and
exclude the first evaluation per segment. After warmup there are 20
shape and 11 texture evaluations, including guidance. These numbers
exclude builds, loading, projections outside the transformer groups,
sampling arithmetic and mesh extraction. Each backend had to reproduce
its own latent tensors exactly in all trials.

On pottery the full TensorRT route had 3.99% shape and 4.63% texture
relative L2 error. ONNX had 2.02% and 2.86%. The individual 2% checks
cannot guarantee the same tolerance over a trajectory. The results are
experimental. In particular, the full schedule does not establish a
production speedup for the entire pipeline.

After the four nativephoto phases, run the following for each photo
index (0 and 1). Give each invocation a fresh output folder.

```sh
cd compiler
work=/content/modelpnt-compile/reference
for i in 0 1; do
  python trajectory.py /tmp/trellis2 "$work/photo-masks.safetensors" "/tmp/select-$i" "$i" "$work/features.safetensors"
  python trajectory.py /tmp/trellis2 "$work/photo-masks.safetensors" "/tmp/all-$i" "$i" "$work/features.safetensors" full
done
```

## Structure schedules at 512

Use the four nativephoto stages from modelpnt in a single trusted Colab
session. Run structureflow here, structuregrids from the
[decoder compiler](https://github.com/ls-ads/modelpnt-trellis-image-large/tree/738a80a),
then structuremeshes here. The equivalent commands from this directory
use the pinned TRELLIS.2 and decoder snapshots in separate directories.

```sh
work=/content/modelpnt-compile/reference
scratch=$(mktemp -d)
python structure_routes.py /tmp/trellis2 "$work" "$scratch"
python ../../modelpnt-trellis-image-large/compiler/structure_compare.py /tmp/decoder-weights "$work"
python structure_meshes.py /tmp/trellis2 "$work" "$scratch/meshes"
```

[Measurements](results/structure-schedules.json) use the same native
features and seeds for two photos. Six five-block groups per batch size
passed on both runtimes. Three rotated repetitions per route produced
identical tensors within that route. Warm CUDA timings cover the two-image
structure sampler including projections and Euler updates. They exclude
engine builds, conditioning, decoding, shape, texture and export.

| Runtime | Schedule | Images/min | Pottery grid IoU | Pottery mesh cell IoU |
| --- | --- | ---: | ---: | ---: |
| PyTorch | serial | 24.455 | 1.0000 | 1.0000 |
| PyTorch | guidance | 24.715 | 0.9888 | 0.6621 |
| PyTorch | photos | 24.751 | 0.9891 | 0.6643 |
| ONNX Runtime | serial | 15.156 | 0.9841 | 0.6591 |
| ONNX Runtime | guidance | 15.440 | 0.9596 | 0.5903 |
| ONNX Runtime | photos | 15.484 | 0.9602 | 0.5955 |
| TensorRT | serial | 32.784 | 0.9067 | 0.4796 |
| TensorRT | guidance | 29.963 | 0.9000 | 0.4334 |
| TensorRT | photos | 29.676 | 0.8995 | 0.4583 |

Serial evaluates both photos separately. Guidance pairs the positive and
negative predictions where required. Photos pairs the two images. The
dog retained identical occupancy and mesh cells throughout. With pottery,
even batching PyTorch changed the grid enough to alter downstream geometry.
Keep serial PyTorch as the reference. No alternative preserved mesh cells
across both examples. These cell comparisons measure agreement with a
diagnostic decoder. They cannot establish perceptual quality or fidelity
to ground truth. Displacement and material errors cover shared cells only.

## Compile only the last Euler steps

Start from the same two native photo references as the structure schedule
test. Use modelpnt actions tailflow, tailgrids in the decoder compiler,
tailmeshes and surfaces. The underlying commands from this directory are

```sh
work=/content/modelpnt-compile/reference
scratch=$(mktemp -d)
python structure_tail.py /tmp/trellis2 "$work" "$scratch"
python ../../modelpnt-trellis-image-large/compiler/structure_compare.py /tmp/decoder-weights "$work" tail
python structure_meshes.py /tmp/trellis2 "$work" "$scratch/meshes" tail
```

Compare eager serial PyTorch to the same transformer captured in a CUDA
graph. Both must reproduce the original native latent tensors exactly.
The hybrid schedules replay that graph before switching all six groups
to ONNX Runtime or TensorRT for the last 1, 2, 4, 8 or 12 Euler steps.
Each step includes every guidance prediction required at that timestep.
These runs use static batch one and fail on any skipped group. Graph
capture, build and warmup are outside the timed region. The benchmark
counts calls by backend and reports per-photo relative L2 error.

The comparison uses tail-routes.safetensors and tail-grids.safetensors
to avoid mixing results with the separate batching experiment. Collect
all stages in order from one session and discard stale data on failure.

### A100 final-step comparison

[Full measurements](results/structure-tail.json) cover 12 schedules
and 24 diagnostic surfaces. All six five-block groups passed for both
compiled runtimes. The throughput below is the warm structure sampler
alone. The last three columns compare pottery to serial PyTorch.

| Schedule | Images/min | Changed grid cells | Mesh cell IoU | Mean silhouette IoU |
| --- | ---: | ---: | ---: | ---: |
| native_serial | 24.445 | 0 | 1.0000 | 1.0000 |
| native_graph | 25.182 | 0 | 1.0000 | 1.0000 |
| onnx_last1 | 24.450 | 2 | 0.9146 | 0.9993 |
| onnx_last2 | 23.763 | 3 | 0.8087 | 0.9986 |
| onnx_last4 | 21.348 | 15 | 0.7239 | 0.9979 |
| onnx_last8 | 17.757 | 107 | 0.6196 | 0.9961 |
| onnx_last12 | 15.207 | 51 | 0.6591 | 0.9966 |
| trt_last1 | 25.425 | 1 | 0.8456 | 0.9988 |
| trt_last2 | 25.689 | 6 | 0.8181 | 0.9987 |
| trt_last4 | 26.800 | 47 | 0.6468 | 0.9958 |
| trt_last8 | 29.329 | 186 | 0.4950 | 0.9870 |
| trt_last12 | 32.382 | 309 | 0.4560 | 0.9891 |

Native CUDA graph replay increased throughput by 3.0% in this run.
It matched both serial latents exactly and both diagnostic PLY hashes.
Every schedule matched the reference dog PLY. Pottery changed under all
compiled schedules. Using TensorRT throughout increased throughput by
32.5%, with 98.91% mean silhouette IoU and 45.60% mesh cell IoU.
The surface evaluator uses three fixed axes after centering and scaling
each mesh independently. This explains why a close silhouette can
coexist with substantial local changes.

The reference pottery mesh itself has 19,888 boundary edges and 18,139
nonmanifold edges. Its F-score against itself is one, which measures
agreement only. No variant has production geometry qualification.
Repeat these checks before selecting a precision or schedule on another
device. The two photos are insufficient to estimate a general error rate.

### Encoder features and the occupancy decision

[Feature replay](results/encoder-replay.json) uses the 512-pixel
[FP16 attention encoder](https://github.com/ls-ads/modelpnt-dinov3/tree/bc20122).
Run guided, photomasks, meshes and fixedmeshes in order with the same
encoder build directory and batch number in the modelpnt packer. Repeat
for batches one and two. Each candidate uses the same input photographs
and the native mask crop. The reference always uses serial native encoder
features. All downstream denoising and decoding use PyTorch.

| Pottery encoder | Batch | Changed occupancy sites | Final cell IoU | IoU with reference occupancy |
| --- | ---: | ---: | ---: | ---: |
| ONNX Runtime | 1 | 6 | 0.7600 | 0.9720 |
| TensorRT | 1 | 57 | 0.6133 | 0.9695 |
| ONNX Runtime | 2 | 33 | 0.6985 | 0.9750 |
| TensorRT | 2 | 50 | 0.6455 | 0.9733 |

The paired TensorRT pottery grid had the same number of sites as the
reference, but 50 positions changed. With the reference grid fixed, the
shape and texture samplers still receive the candidate features. This
control requires the native occupancy path and has no measured production
speedup. Dog final cell IoU was at least 0.999989 across these cases.

### Replay of the widest 512 encoder batch

[Results and PLY hashes](results/encoder-width32.json) follow the pair
retained after a batch of 32 alternating crops. Use width512 from
modelpnt, repeat the four replay actions above with batch 32, and
run surfaces on both mesh directories. The retained embeddings come
from a batch, but geometry is decoded separately per object. The
reference uses the single-image native encoder in both comparisons.

| Pottery encoder | Occupancy | Mesh cell IoU | Mean silhouette IoU | F at 2% | Nonmanifold edges |
| --- | --- | ---: | ---: | ---: | ---: |
| Serial PyTorch | Native | 1.0000 | 1.0000 | 1.0000 | 18139 |
| ONNX Runtime | Predicted | 0.7038 | 0.9892 | 0.9998 | 24265 |
| TensorRT | Predicted | 0.5434 | 0.9871 | 0.9893 | 23597 |
| ONNX Runtime | Fixed native | 0.9719 | 0.9998 | 1.0000 | 18168 |
| TensorRT | Fixed native | 0.9702 | 0.9996 | 0.9999 | 18226 |

The fixed TensorRT control produced two connected components instead
of the reference's one. A nearly identical silhouette can hide topology
changes. F scores are rounded, use the JSON for comparisons. Only the
encoder used the wide batch. Neither the timings nor this small sample
establish production throughput or unchanged output quality.
