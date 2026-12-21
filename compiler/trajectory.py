"""Test mixed schedules at the actual site count of one denoised example."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

import adapter
from build import build
from compare_geometry import compare as geometry_error
from engines import explicit_stream, compare
from geometry import denoise, pipeline, decode, mesh, sparse, verify_file
from routing import open_trt, open_ort


class Substitution:
    def __init__(self, weights, path, active):
        self.weights = weights
        self.path = path
        self.active = active
        self.probes = {i: [] for i in active}
        self.runners = {}
        self.events = {tag: [] for tag in ("native","trt","onnx")}

    def timed(self, tag, runner, inputs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        y = runner(*inputs)
        end.record()
        self.events[tag].append((start, end))
        return y

    def totals(self):
        torch.cuda.synchronize()
        # Exclude the first call per segment for every backend.
        return {k:round(sum(a.elapsed_time(b) for a,b in v[6:]), 4) for k,v in self.events.items()}

    def __call__(self, case, template, stage, native, inputs):
        if stage not in self.active:
            return self.timed(case["backend"], native, inputs)
        key = case["backend"]
        if key == "native":
            if len(self.probes[stage]) < 2:
                self.probes[stage].append(tuple(x.contiguous().clone() for x in inputs))
            return self.timed(case["backend"], native, inputs)
        if stage not in self.runners:
            root = self.path/str(stage)
            profile = replace(template, first=stage*5, tokens=inputs[0].shape[1],
                              level=3, ort_attention="fp16")
            try:
                build(adapter, self.weights, root, profile, prepared=(native, self.probes[stage]))
            except RuntimeError as exc:
                if str(exc) != "candidate rejected":
                    raise
            path, = root.glob("*/report.json")
            report = json.loads(path.read_bytes())
            self.runners[stage] = {}
            for tag, factory, name in (("trt", open_trt, "model.engine"),
                                       ("onnx", open_ort, "optimized.onnx")):
                if report[tag]["state"] != "pass":
                    continue
                file = verify_file(path.parent/name, report["files"][name])
                self.runners[stage][tag] = factory(file, report)
        runner = self.runners[stage].get(key)
        if runner is None:
            case["skipped"].add((self.path.name, stage))
            return self.timed(case["backend"], native, inputs)
        return self.timed(key, runner, tuple(x.contiguous() for x in inputs))


@torch.no_grad()
def run(weights, masks, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = pipeline(weights)
    grids = load_file(str(masks))["native"]
    idx = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    coords = grids[idx].nonzero()[None].cuda()
    cases = [dict(index=idx, backend=tag, coords=coords, skipped=set()) for tag in ("native", "trt", "onnx")]
    timings = {}
    for texture in (False, True):
        name = "tex" if texture else "shape"
        hook = Substitution(weights, out/name, [3, 4] if texture else [4])
        denoise(weights, cases, texture, hook)
        timings[name] = hook.totals()
        del hook
        torch.cuda.empty_cache()
    def decoder(prefix):
        k, = [k for k in sparse.FILES if prefix in k]
        return load_file(str(verify_file(weights/k, sparse.FILES[k])), device="cuda:0")
    shape, texture = decoder("shape_dec"), decoder("tex_dec")
    reference = None
    for case in cases:
        def scaled(name):
            stats = config[name+"_slat_normalization"]
            return (case[name][0]*torch.tensor(stats["std"], device="cuda")
                    + torch.tensor(stats["mean"], device="cuda"))
        xyz, fields, guides = decode(shape, coords[0], scaled("shape"))
        vertices, triangles = mesh(xyz, fields)
        other, tex, _ = decode(texture, coords[0], scaled("tex"), guides)
        if not torch.equal(xyz, other):
            raise ValueError("texture coordinates changed")
        data = dict(xyz=xyz.cpu(), vertices=vertices.cpu(), faces=triangles.cpu(), material=(.5*tex+.5).cpu())
        if reference is None:
            reference = data
        else:
            row = dict(backend=case["backend"], timings=timings, skipped=sorted(case["skipped"]), index=idx,
                       count=coords.shape[1], **geometry_error(reference, data))
            for key in ("shape", "tex"):
                row[key+"_l2"] = compare(torch, case[key], cases[0][key])["relative_l2_max"]
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    with explicit_stream(torch):
        run(*map(Path, sys.argv[1:4]))
