"""Search six independent five-block choices and test one route on fresh inputs."""
import gc
import json
from pathlib import Path
import sys

import torch

import adapter
from chain import boundaries
from engines import compare, measure
from profiles import Profile, verify_file


def open_trt(path, report):
    import tensorrt as trt
    facts = report["provenance"]
    if trt.__version__ != facts["trt"] or torch.cuda.get_device_name() != facts["gpu"]:
        raise ValueError("TensorRT or hardware mismatch")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    ctx = engine.create_execution_context()
    if ctx is None or engine.num_io_tensors != 6:
        raise ValueError("unexpected engine interface")

    def invoke(*inputs):
        if logger is None or runtime is None or len(inputs) != 5:
            raise ValueError("unexpected input count")
        out = torch.empty_like(inputs[0])
        for i, data in enumerate((*inputs, out)):
            name = "result" if i == 5 else f"x{i}"
            if (engine.get_tensor_dtype(name) != trt.float32 or data.dtype != torch.float32
                    or tuple(engine.get_tensor_shape(name)) != tuple(data.shape)
                    or not data.is_contiguous() or data.device.index != 0
                    or not ctx.set_tensor_address(name, data.data_ptr())):
                raise ValueError("engine binding mismatch")
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("execution failed")
        return out
    return invoke


def open_ort(path, report):
    import onnxruntime as ort
    import numpy as np
    if report["provenance"]["ort"] != ort.__version__:
        raise ValueError("ORT mismatch")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options = dict(arena_extend_strategy="kSameAsRequested", user_compute_stream=str(torch.cuda.current_stream().cuda_stream), use_tf32="0")
    session = ort.InferenceSession(str(path), sess_options=opts, providers=[("CUDAExecutionProvider", options)])
    session.disable_fallback()
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise ValueError("CUDA unavailable")
    ports = session.get_inputs()

    def invoke(*inputs):
        binding = session.io_binding()
        out = torch.empty_like(inputs[0])
        if session.get_outputs()[0].shape != list(out.shape):
            raise ValueError("output shape")
        for port, data in zip(ports, inputs, strict=True):
            if not data.is_contiguous() or data.dtype != torch.float32 or list(data.shape) != port.shape:
                raise ValueError("invalid layout")
            binding.bind_input(port.name, "cuda", 0, np.float32, tuple(data.shape), data.data_ptr())
        binding.bind_output("result", "cuda", 0, np.float32, tuple(out.shape), out.data_ptr())
        session.run_with_iobinding(binding)
        return out
    return invoke


@torch.no_grad()
def search(weights, folder, backend, margin=.012):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reports = []
    for file in folder.glob("*/report.json"):
        r = json.loads(file.read_bytes())
        p = Profile(**r["profile"])
        facts = r["provenance"]
        if (p.identity(facts) != file.parent.name or facts["revision"] != adapter.REVISION
                or facts["model"] != adapter.MODEL or p.batch != 1 or p.count != 5):
            raise ValueError("incompatible segment")
        reports.append((p.first, file.parent, r))
    reports.sort()
    if [entry[0] for entry in reports] != list(range(0, 30, 5)):
        raise ValueError("incomplete chain")
    stages = []
    phases = None
    if backend not in ("trt", "onnx") or not 0 < margin <= .02:
        raise ValueError("invalid search settings")
    for first, base, r in reports:
        profile = Profile(**r["profile"])
        if first == 0:
            prepare, finish, features = boundaries(weights, profile)
            checkpoint = profile.checkpoint
        if profile.checkpoint != checkpoint:
            raise ValueError("mixed checkpoints")
        native, inputs = adapter.load(weights, profile)
        if phases is None:
            phases = inputs[0][-2:]
        native.eval().cuda()
        optimized = None
        if r[backend]["state"] == "pass":
            for name, digest in r["files"].items():
                if Path(name).name != name:
                    raise ValueError("unsafe filename")
                verify_file(base/name, digest)
            optimized = (open_trt(base/"model.engine", r) if backend == "trt"
                         else open_ort(base/"optimized.onnx", r))
        stages.append((native, optimized))

    def fixture(seed, t):
        torch.manual_seed(seed)
        shape = (8,16,16,16) if "ss_flow" in checkpoint else (profile.tokens, features)
        context = 4101 if "1024" in checkpoint else 1029
        return (*prepare(torch.randn(1, *shape, device="cuda"), torch.tensor([t], device="cuda"),
                         torch.randn(1, context, 1024, device="cuda")), *phases)

    def apply(mask, x, *args):
        for i, pair in enumerate(stages):
            x = pair[(mask >> i) & 1](x, *args)
        return finish(x)

    trials = [fixture(7331, 900.), fixture(181, 250.)]
    refs = [apply(0, *args) for args in trials]
    timings = []
    args = trials[0]
    for native, optimized in stages:
        row = [measure(torch, native, args, 9)["cuda_median_ms"]]
        if optimized is not None:
            row.append(measure(torch, optimized, args, 9)["cuda_median_ms"])
        timings.append(row)
        args = (native(*args), *args[1:])

    def valid(mask, probes, expected):
        scores = [compare(torch, apply(mask, *x), ref) for x, ref in zip(probes, expected, strict=True)]
        return (all(s["cosine_min"] >= .999 and s["relative_l2_max"] <= .02 for s in scores),
                max(s["relative_l2_max"] for s in scores))

    options = []
    for mask in range(64):
        choices = [(mask >> i) & 1 for i in range(6)]
        if any(bit >= len(row) for bit, row in zip(choices, timings)):
            continue
        cost = sum(row[bit] for bit, row in zip(choices, timings))
        if mask and cost >= sum(row[0] for row in timings):
            continue
        ok, error = valid(mask, trials, refs)
        if ok and error <= margin:
            options.append((cost, mask, error))
    _, mask, fit = min(options)
    hold = [fixture(3820, 990.), fixture(858, 700.), fixture(724, 305.), fixture(919, 100.)]
    ok, error = valid(mask, hold, [apply(0, *x) for x in hold])
    ms = [measure(torch, lambda *args: apply(choice, *args), hold[0], 9)["cuda_median_ms"]
          for choice in (0, mask)]
    return dict(runtime=backend, mask=mask, passed=len(options), fit=round(fit, 6),
                holdout=round(error, 6), native=round(ms[0], 3), candidate=round(ms[1], 3),
                qualified=bool(mask and ok and ms[1] < ms[0]))


if __name__ == "__main__":
    weights, root = map(Path, sys.argv[1:3])
    errors = 0
    for i in range(5):
        for backend in ("trt", "onnx"):
            if backend == "onnx" and i != 2:
                continue
            try:
                result = search(weights, root/str(i), backend)
                print(json.dumps(dict(index=i, **result)), flush=True)
            except Exception as exc:
                errors += 1
                import traceback
                traceback.print_exc()
                print(json.dumps(dict(index=i, runtime=backend, error=type(exc).__name__)), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if errors:
        raise RuntimeError("route checks incomplete")
