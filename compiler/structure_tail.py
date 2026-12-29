"""Measure serial denoising with an exact native prefix and compiled final steps."""
import json
from pathlib import Path
import statistics
import sys

import torch
from safetensors.torch import save_file

from engines import compare, explicit_stream
from profiles import Profile
from structure_routes import evolve, reference
from trajectory import Substitution


LENGTHS = (1, 2, 4, 8, 12)
SCHEDULES = {"native_serial": ("native", 0), "native_graph": ("native", 0),
             **{f"{backend}_last{n}": (backend, n)
                for backend in ("onnx", "trt") for n in LENGTHS}}


def switch_at(times, n):
    if n not in (0, *LENGTHS) or len(times) != 13 or times[0] != 1 or times[-1] != 0:
        raise ValueError("unexpected schedule")
    if not all(t > prev for t, prev in zip(times, times[1:])):
        raise ValueError("nondecreasing times")
    return frozenset(times[12-n:12])


def replay(fn, args):
    """Capture only the transformer. Keep both guidance predictions alive."""
    stream = torch.cuda.current_stream()
    if not stream.cuda_stream:
        raise ValueError("capture requires a side stream")
    buffers = tuple(x.clone() for x in args)
    for _ in range(3):
        fn(*buffers)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        result = fn(*buffers)

    def invoke(*inputs):
        if torch.cuda.current_stream() != stream:
            raise ValueError("capture stream changed")
        for src, dst in zip(inputs, buffers, strict=True):
            if src.device != dst.device or src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError("capture signature changed")
            dst.copy_(src)
        capture.replay()
        return result.clone()
    return invoke


@torch.no_grad()
def run(weights, root, scratch):
    features, baseline, config, times, noise, prepare, finish, stages, phases = reference(weights, root)
    profile = Profile(count=5, precision="bf16")
    hook = Substitution(weights, scratch/"single", list(range(6)), record_events=False)
    steps = {t: torch.full((1,), 1000*t, device="cuda") for t in times[:-1]}

    def blocks(case, h, mod, context):
        for i, stage in enumerate(stages):
            h = hook(case, profile, i, stage, (h, mod, context, *phases))
        return h

    def native(h, mod, context):
        for stage in stages:
            h = stage(h, mod, context, *phases)
        return h

    def trial(name, collect=False):
        backend, n = SCHEDULES[name]
        tail = switch_at(times, n)
        case = dict(backend=backend, skipped=set())
        counts = [0, 0]

        def predict(x, t, context):
            args = prepare(x, steps[t], context)
            counts[int(t in tail)] += 1
            if t in tail or collect:
                h = blocks(case, *args)
            elif name == "native_serial":
                h = native(*args)
            else:
                h = graph(*args)
            return finish(h)

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = evolve(predict, noise, features, times, config, "serial")
        end.record()
        end.synchronize()
        if case["skipped"] or not torch.isfinite(output).all():
            raise ValueError(f"invalid route {name} {case['skipped']}")
        return output, round(start.elapsed_time(end), 4), counts

    initial, _, _ = trial("native_serial", collect=True)
    if not torch.equal(initial, baseline):
        raise RuntimeError("serial baseline changed")
    graph = replay(native, prepare(noise[:1], steps[times[0]], features[:1]))
    warm = {}
    for name in SCHEDULES:
        warm[name] = trial(name)
        if name.startswith("native_") and not torch.equal(warm[name][0], baseline):
            raise RuntimeError("native trajectory changed")
    timings = {name: [] for name in warm}
    names = list(warm)
    for i in range(3):
        offset = i*len(names)//3
        for name in names[offset:]+names[:offset]:
            output, ms, counts = trial(name)
            if counts != warm[name][2] or not torch.equal(output, warm[name][0]):
                raise RuntimeError(f"unstable {name}")
            timings[name].append(ms)
        print("repeat", i+1, flush=True)
    latents = {}
    for name, runs in timings.items():
        output, _, counts = warm[name]
        ms = statistics.median(runs)
        errors = [compare(torch, x, y)["relative_l2_max"]
                  for x, y in zip(output.split(1), baseline.split(1), strict=True)]
        print(json.dumps(dict(route=name, runs_ms=runs, median_ms=ms, images_min=round(120000/ms,3),
                              native_calls=counts[0], compiled_calls=counts[1], l2=errors),
                         allow_nan=False), flush=True)
        latents[name] = output.cpu().contiguous()
    save_file(latents, str(root/"tail-routes.safetensors"))


if __name__ == "__main__":
    with explicit_stream(torch):
        run(*map(Path, sys.argv[1:]))
