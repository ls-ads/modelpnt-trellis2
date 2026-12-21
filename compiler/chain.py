"""Pass real intermediate states through all 30 flow transformer blocks.

The latent and conditioning fixtures are synthetic. This checks accumulated
error in one denoising evaluation, before sampler and geometry conversion.
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from torch.nn import functional as F

import adapter
from build import build
from engines import compare
from profiles import Profile, verify_file


def boundaries(weights, profile):
    file = verify_file(weights/profile.checkpoint, adapter.FILES[profile.checkpoint])
    with safe_open(str(file), framework="pt") as f:
        params = {k: f.get_tensor(k).float().cuda() for k in f.keys()
                  if k.startswith(("t_embedder.", "adaLN_modulation.", "input_layer.", "out_layer."))}

    def linear(key, x):
        return F.linear(x, params[key+".weight"], params[key+".bias"])

    dense = "ss_flow" in profile.checkpoint

    def prepare(latent, timestep, context):
        x = latent.flatten(2).transpose(1, 2).contiguous() if dense else latent
        h = linear("input_layer", x)
        freq = torch.exp(-math.log(10000)*torch.arange(128, dtype=torch.float32)/128).cuda()
        a = timestep[:, None]*freq[None]
        emb = linear("t_embedder.mlp.0", torch.cat((a.cos(), a.sin()), -1))
        emb = linear("t_embedder.mlp.2", F.silu(emb))
        mod = linear("adaLN_modulation.1", F.silu(emb))
        return h, mod, context

    def finish(h):
        h = linear("out_layer", F.layer_norm(h.float(), (1536,)))
        return h.transpose(1, 2).reshape(h.shape[0], 8, 16, 16, 16).contiguous() if dense else h

    return prepare, finish, params["input_layer.weight"].shape[1]


@torch.no_grad()
def chain(weights, out, batch=1, count=5, level=3, checkpoint=Profile.checkpoint, attention="standard"):
    profile = Profile(checkpoint=checkpoint, ort_attention=attention, batch=batch, count=count, precision="bf16", level=level)
    if 30 % count:
        raise ValueError("segment length must divide 30")
    if out.exists():
        raise ValueError("use an empty destination")
    torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepare, finish, features = boundaries(weights, profile)
    latent_shape = (8, 16, 16, 16) if "ss_flow" in checkpoint else (profile.tokens, features)
    context_length = 4101 if "1024" in checkpoint else 1029
    probes = [prepare(torch.randn(batch, *latent_shape, device="cuda"),
                      torch.full((batch,), t, device="cuda"),
                      torch.randn(batch, context_length, 1024, device="cuda")) for t in (900., 250.)]
    states = {k: [p[0] for p in probes] for k in ("native", "onnx", "trt")}
    records = []
    clean = True
    out.mkdir(parents=True)
    for first in range(0, 30, count):
        segment = replace(profile, first=first)
        module, samples = adapter.load(weights, segment)
        phase = samples[0][-2:]

        def inputs(key):
            return [(x, mod, context, *phase)
                    for x, (_, mod, context) in zip(states[key], probes, strict=True)]

        def advance(key, runner):
            states[key] = [runner(*args).float().clone() for args in inputs(key)]

        native_inputs = inputs("native")
        module.eval().cuda()
        advance("native", module)
        report = build(adapter, weights, out, segment, prepared=(module, native_inputs), advance=advance)
        clean = clean and report["state"] == "pass"
        record = {"state": report["state"], "first": first, "count": count, "cache": report["trt"]["cache_hit"],
                  "seconds": round(report["trt"]["build_s"], 2)}
        for key in ("native", "onnx", "trt"):
            record[key] = round(report[key]["cuda_median_ms"], 4)
            if key != "native":
                scores = [compare(torch, x, y) for x, y in zip(states[key], states["native"], strict=True)]
                record[key+"_l2"] = max(s["relative_l2_max"] for s in scores)
        records.append(record)
        print(json.dumps(record), flush=True)
        (out/"segments.json").write_text(json.dumps(records, indent=2))
        del module, samples, native_inputs
        torch.cuda.empty_cache()
    refs = [finish(x) for x in states["native"]]
    results = {k: [compare(torch, finish(x), y) for x, y in zip(states[k], refs, strict=True)]
               for k in ("onnx", "trt")}
    ok = clean and all(s["cosine_min"] >= .999 and s["relative_l2_max"] <= .02
             for scores in results.values() for s in scores)
    print(json.dumps({"outputs": results, "pass": ok}), flush=True)
    (out/"outputs.json").write_text(json.dumps(results, indent=2))
    if not ok:
        raise RuntimeError("segment or accumulated drift")


if __name__ == "__main__":
    chain(Path(sys.argv[1]), Path(sys.argv[2]),
          checkpoint=sys.argv[3] if len(sys.argv)>3 else Profile.checkpoint,
          attention=sys.argv[4] if len(sys.argv)>4 else "standard")
