"""Measure structure denoising on matched noise and native photo features."""
from pathlib import Path
import json
import statistics
import sys

import torch
from safetensors.torch import load_file, save_file

import adapter
from chain import boundaries
from engines import compare, explicit_stream
from geometry import guided, pipeline
from profiles import Profile
from trajectory import Substitution


MODES = ("serial", "guidance", "photos")
ENGINES = ("native", "onnx", "trt")


def evolve(predict, noise, features, times, config, mode):
    """Use the same ordered images in all schedules. Pack only one axis."""
    if mode not in MODES or noise.shape[0] != 2 or features.shape[0] != 2:
        raise ValueError("expected a schedule and two matched images")
    width = 2 if mode == "photos" else 1
    outputs = []
    for x, cond in zip(noise.split(width), features.split(width), strict=True):
        for t, prev in zip(times, times[1:]):
            def forward(context):
                latent = torch.cat((x, x)) if context.shape[0] == 2*width else x
                return predict(latent, t, context)

            velocity = guided(forward, cond, x, t, config, paired=mode == "guidance")
            x = x - (t-prev)*velocity
        outputs.append(x)
    return torch.cat(outputs)


@torch.no_grad()
def reference(weights, root):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    features = load_file(str(root/"features.safetensors"))["native"].cuda()
    baseline = load_file(str(root/"photo-latents.safetensors"))["native"].cuda()
    if features.shape != (2,1029,1024) or baseline.shape != (2,8,16,16,16):
        raise ValueError("unexpected reference shapes")
    config = pipeline(weights)["sparse_structure_sampler"]
    params = config["params"]
    grid = torch.linspace(1., 0., params["steps"]+1, dtype=torch.float64)
    r = params["rescale_t"]
    times = (r*grid/(1+(r-1)*grid)).tolist()
    noise = []
    for i in range(2):
        torch.manual_seed(41200+i)
        noise.append(torch.randn(1,8,16,16,16, device="cuda"))
    noise = torch.cat(noise)
    prepare, finish, _ = boundaries(weights, Profile())
    stages = []
    for first in range(0,30,5):
        block, examples = adapter.load(weights, Profile(first=first, count=5, precision="bf16"))
        stages.append(block.eval().cuda())
    phases = examples[0][-2:]
    return features, baseline, config, times, noise, prepare, finish, stages, phases


@torch.no_grad()
def run(weights, root, scratch):
    features, baseline, config, times, noise, prepare, finish, stages, phases = reference(weights, root)
    hooks = {b:Substitution(weights, scratch/f"batch{b}", list(range(6)), record_events=False)
             for b in (1,2)}
    profiles = {b:Profile(batch=b, count=5, precision="bf16") for b in hooks}
    steps = {(b,t):torch.full((b,),1000*t,device="cuda") for b in hooks for t in times[:-1]}

    def trial(engine, mode):
        case = dict(backend=engine, skipped=set())
        counts = {1:0,2:0}

        def predict(x, t, context):
            b = x.shape[0]
            counts[b] += 1
            h, mod, ctx = prepare(x, steps[b,t], context)
            for i, stage in enumerate(stages):
                h = hooks[b](case, profiles[b], i, stage, (h, mod, ctx, *phases))
            return finish(h)

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = evolve(predict, noise, features, times, config, mode)
        end.record()
        end.synchronize()
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite structure")
        return output, start.elapsed_time(end), sorted(case["skipped"]), counts

    # Collect actual intermediate inputs for both static batch shapes
    # before compiling. Retain warm results for the repeatability check.
    warm = {}
    for engine in ENGINES:
        for mode in MODES:
            warm[engine,mode] = trial(engine, mode)
    if not torch.equal(warm["native","serial"][0], baseline):
        raise RuntimeError("serial reference changed")

    timings = {key:[] for key in warm}
    for i in range(3):
        for engine in ENGINES[i:]+ENGINES[:i]:
            for mode in MODES[i:]+MODES[:i]:
                output, elapsed, skipped, counts = trial(engine, mode)
                expected, _, initial_skips, initial_counts = warm[engine,mode]
                if skipped != initial_skips or counts != initial_counts or not torch.equal(output, expected):
                    raise RuntimeError(f"unstable execution {engine} {mode}")
                timings[engine,mode].append(round(elapsed,4))

    latents = {}
    for (engine,mode), runs in timings.items():
        output, _, skipped, counts = warm[engine,mode]
        name = engine+"_"+mode
        latents[name] = output.cpu().contiguous()
        ms = statistics.median(runs)
        scores = compare(torch, output, baseline)
        print(json.dumps(dict(route=name, runs_ms=runs, median_ms=ms, images_min=round(120000/ms,3),
                              skipped=skipped, calls=counts, l2=scores["relative_l2_max"])), flush=True)
    save_file(latents, str(root/"structure-routes.safetensors"))


if __name__ == "__main__":
    with explicit_stream(torch):
        run(*map(Path, sys.argv[1:]))
