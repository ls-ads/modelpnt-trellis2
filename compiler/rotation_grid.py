"""Locate drift before and after ONNX export across 30 transformer blocks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from dataclasses import replace
import onnx

import adapter
from chain import boundaries
from engines import compare, explicit_stream, measure, onnx_runner
from profiles import Profile


@torch.no_grad()
def evaluate(weights, checkpoint, mode):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(7331)
    profile = Profile(count=5, checkpoint=checkpoint, precision="bf16", level=3)
    prepare, finish, channels = boundaries(weights, profile)
    shape = (8, 16, 16, 16) if "ss_flow" in checkpoint else (4096, channels)
    length = 4101 if "1024" in checkpoint else 1029
    probes = [prepare(torch.randn(1, *shape, device="cuda"),
                      torch.full((1,), t, device="cuda"),
                      torch.randn(1, length, 1024, device="cuda"))
              for t in (900., 250.)]
    states = {k:[sample[0] for sample in probes] for k in ("native", "converted", "ort")}
    ms = {k:0. for k in states}
    for first in range(0, 30, 5):
        p = replace(profile, first=first)
        native, samples = adapter.load(weights, p)
        native.eval().cuda()
        model = adapter.convert(native, p)
        phase = samples[0][-2:]

        def args(key):
            return [(x, mod, context, *phase)
                    for x, (_, mod, context) in zip(states[key], probes, strict=True)]

        def apply(key, fn):
            inputs = args(key)
            ms[key] += measure(torch, fn, inputs[0], 9)["cuda_median_ms"]
            states[key] = [fn(*x).float().clone() for x in inputs]

        for block in model.layers:
            block.native_rotary = True
        apply("native", native)
        apply("converted", model)
        for block in model.layers:
            block.fused_ort = mode
        with TemporaryDirectory() as tmp:
            graph = Path(tmp)/"fp32.onnx"
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                torch.onnx.export(model, args("ort")[0], str(graph), opset_version=18,
                                  input_names=[f"x{i}" for i in range(5)], output_names=["result"],
                                  dynamo=False, custom_opsets={"com.microsoft":1})
            onnx.checker.check_model(str(graph))
            candidate = onnx_runner(torch, graph, states["native"][0], {})
            apply("ort", candidate)
            del candidate
        del native, model, samples
        torch.cuda.empty_cache()
    expected = [finish(x) for x in states["native"]]
    summary = dict(model=checkpoint, mode=mode, ms={k:round(v, 3) for k,v in ms.items()})
    for k in ("converted", "ort"):
        scores = [compare(torch, finish(x), y) for x,y in zip(states[k], expected, strict=True)]
        summary[k] = dict(worst_l2=max(r["relative_l2_max"] for r in scores),
                          cosine=min(r["cosine_min"] for r in scores))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    with explicit_stream(torch):
        for name in sorted(adapter.FILES, reverse=True):
            for mode in ("fp16", "fp32"):
                evaluate(Path(sys.argv[1]), name, mode)
