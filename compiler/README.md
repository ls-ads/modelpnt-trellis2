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

For structure block zero on A100-SXM4-40GB, the median of 15 CUDA
measurements was 4.68 ms with native SDPA, 9.77 ms with ONNX Runtime and
3.72 ms with TensorRT. See [the BF16 measurements](results/structure-block0.json).
These comparisons use synthetic tensors. No full model is activated.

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
