"""Compile one audited component with exact input shapes. Outputs are private."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from engines import explicit_stream, benchmark, compare, measure
from profiles import Profile, digest


def build(adapter, root, out, profile, *, prepared=None, advance=None):
    import torch
    import onnx

    gpu = torch.cuda.get_device_properties(0)
    profile.verify(gpu.name, gpu.major, gpu.minor)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    driver = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    facts = dict(fixtures="propagated" if prepared is not None else "isolated", model=adapter.MODEL, revision=adapter.REVISION,
                 gpu=gpu.name, driver=driver, cuda=torch.version.cuda, torch=torch.__version__,
                 python=platform.python_version(), onnx=onnx.__version__,
                 ort=version("onnxruntime-gpu"), trt=version("tensorrt-cu12-bindings"),
                 sources={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    folder = out/profile.identity(facts)
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(profile=asdict(profile), provenance=facts, state="load")
    graph = folder/"model.onnx"
    try:
        with explicit_stream(torch), torch.no_grad():
            torch.manual_seed(42)
            model, samples = prepared if prepared is not None else adapter.load(root, profile)
            model.eval().cuda()
            if len(samples) < 2 or any(args[0].shape[0] != profile.batch for args in samples):
                raise ValueError("need multiple representative batches")
            references = [model(*args).float().clone() for args in samples]
            if torch.equal(references[0], references[1]):
                raise ValueError("unchanging reference")
            record["native"] = measure(torch, model, samples[0], profile.repeats)
            record["state"] = "precision"
            candidate = adapter.convert(model, profile)
            record["conversion"] = [compare(torch, candidate(*args), ref)
                                    for args, ref in zip(samples, references, strict=True)]
            record["state"] = "export"
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                torch.onnx.export(candidate, samples[0], str(graph), opset_version=18,
                                  input_names=[f"x{i}" for i in range(len(samples[0]))],
                                  output_names=["result"], dynamo=False, external_data=True)
            onnx.checker.check_model(str(graph))
            if profile.ort_attention != "standard":
                if profile.checkpoint not in adapter.FILES:
                    raise ValueError("fused attention requires a transformer")
                for block in candidate.layers:
                    block.fused_ort = profile.ort_attention
                ort_graph = graph.with_name("attention.onnx")
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    torch.onnx.export(candidate, samples[0], str(ort_graph), opset_version=18,
                                      input_names=[f"x{i}" for i in range(len(samples[0]))],
                                      output_names=["result"], dynamo=False, external_data=True,
                                      custom_opsets={"com.microsoft": 1})
                onnx.checker.check_model(str(ort_graph))
                record["ort_graph"] = ort_graph.name
            record["state"] = "benchmark"
            benchmark(torch, references[0], graph, samples, references, profile, record, advance)
            record["state"] = ("pass" if all(record[k]["state"] == "pass" for k in ("onnx","trt"))
                               else "rejected")
    except Exception as exc:
        record.update(error=type(exc).__name__, failed_at=record["state"], state="error")
        raise
    finally:
        record["files"] = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
        (folder/"report.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
        print(json.dumps(record, allow_nan=False), flush=True)
    if record["state"] != "pass" and (
            advance is None or any(record[k]["state"] == "error" for k in ("onnx", "trt"))):
        raise RuntimeError("candidate rejected")
    return record


if __name__ == "__main__":
    import adapter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    for name, default in asdict(Profile()).items():
        parser.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    opts = vars(parser.parse_args())
    build(adapter, opts.pop("weights"), opts.pop("out"), Profile(**opts))
