"""Probe CUDA attention fusion without rebuilding independent TensorRT graphs."""
import json
import sys
from pathlib import Path

import torch
import onnx

import adapter
from profiles import Profile, digest
from engines import compare, measure, explicit_stream, onnx_runner


@torch.no_grad()
def run(root, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoints = sorted(adapter.FILES, reverse=True)
    failed = 0
    for index, batch in ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1), (4, 1)):
        profile = Profile(checkpoint=checkpoints[index], batch=batch, precision="bf16", level=3)
        torch.manual_seed(42)
        native, samples = adapter.load(root, profile)
        native.eval().cuda()
        refs = [native(*args).float() for args in samples]
        reference_ms = measure(torch, native, samples[0], 15)["cuda_median_ms"]
        model = adapter.convert(native, profile)
        for mode in ("standard", "fp16", "fp32"):
            folder = out/f"{index}-{batch}-{mode}"
            folder.mkdir(parents=True, exist_ok=False)
            graph = folder/"model.onnx"
            facts = dict(index=index, checkpoint=profile.checkpoint, batch=batch,
                         reference_ms=reference_ms, mode=mode, state="export")
            runner = None
            try:
                for block in model.layers:
                    block.fused_ort = None if mode == "standard" else mode
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    torch.onnx.export(model, samples[0], str(graph), opset_version=18, dynamo=False,
                                      input_names=[f"x{i}" for i in range(5)], output_names=["result"],
                                      custom_opsets={} if mode=="standard" else {"com.microsoft":1})
                onnx.checker.check_model(str(graph))
                facts.update(digest=digest(graph), state="load")
                runner = onnx_runner(torch, graph, refs[0], facts)
                facts["state"] = "check"
                scores = [compare(torch, runner(*samples[i]), refs[i]) for i in (0, 1, 0)]
                facts["l2"] = max(s["relative_l2_max"] for s in scores)
                facts["cosine"] = min(s["cosine_min"] for s in scores)
                facts.update(measure(torch, runner, samples[0], 15))
                facts["state"] = "pass" if facts["l2"]<=.02 and facts["cosine"]>=.999 else "drift"
            except Exception as exc:
                facts["error"] = type(exc).__name__
                import traceback
                traceback.print_exc()
            finally:
                del runner
                torch.cuda.empty_cache()
            (folder/"metrics.json").write_text(json.dumps(facts))
            print(json.dumps([index, batch, mode, facts["state"], round(reference_ms, 3),
                              round(facts.get("cuda_median_ms", 0), 3), round(facts.get("l2",-1), 6)]),
                  flush=True)
            if facts["state"] != "pass":
                failed += 1
    if failed:
        raise RuntimeError("one or more unqualified attention profiles")


if __name__ == "__main__":
    with explicit_stream(torch):
        run(Path(sys.argv[1]), Path(sys.argv[2]))
