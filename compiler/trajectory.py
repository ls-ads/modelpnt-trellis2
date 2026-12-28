"""Test mixed schedules at the actual site count of one denoised example."""
from dataclasses import replace
import json
import statistics
from contextlib import redirect_stdout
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
    def __init__(self, weights, path, active, *, record_events=True):
        self.weights = weights
        self.path = path
        self.active = active
        self.record_events = record_events
        self.probes = {i: [] for i in active}
        self.runners = {}
        self.events = {tag: [] for tag in ("native","trt","onnx")}

    def timed(self, tag, runner, inputs, packed=False):
        if not self.record_events:
            args = tuple(x.contiguous() for x in inputs) if packed else inputs
            return runner(*args)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        args = tuple(x.contiguous() for x in inputs) if packed else inputs
        y = runner(*args)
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
            root = self.path if len(self.active) == 6 else self.path/str(stage)
            profile = replace(template, first=stage*5, tokens=inputs[0].shape[1],
                              level=3, ort_attention="fp16")
            try:
                with redirect_stdout(sys.stderr):
                    build(adapter, self.weights, root, profile, prepared=(native, self.probes[stage]))
            except RuntimeError as exc:
                if str(exc) != "candidate rejected":
                    raise
            path, = (p for p in root.glob("*/report.json")
                     if json.loads(p.read_bytes())["profile"]["first"] == stage*5)
            report = json.loads(path.read_bytes())
            print("built", self.path.name, stage, report["trt"]["state"], report["onnx"]["state"],
                  "cache", report["trt"].get("cache_hit"), flush=True)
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
        return self.timed(key, runner, inputs, packed=True)


@torch.no_grad()
def run(weights, masks, out, features=None, idx=20, full=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = pipeline(weights)
    grids = load_file(str(masks))["native"]
    coords = grids[idx].nonzero()[None].cuda()
    cases = [dict(index=idx, backend=tag, coords=coords, skipped=set()) for tag in ("native", "trt", "onnx")]
    if features is not None:
        vectors = load_file(str(features))["native"]
        if (vectors.shape != (2, 1029, 1024) or grids.shape != (2, 32, 32, 32)
                or grids.dtype != torch.bool or not torch.isfinite(vectors).all()
                or not 128 <= coords.shape[1] <= 4096):
            raise ValueError("invalid photo reference")
        cond = vectors[idx:idx+1].cuda()
        for case in cases:
            case["features"] = cond
    timings = {}
    runs = {}
    calls = {}
    for texture in (False, True):
        name = "tex" if texture else "shape"
        active = list(range(6)) if full else ([3, 4] if texture else [4])
        hook = Substitution(weights, out/name, active)
        denoise(weights, cases, texture, hook)
        timings[name] = hook.totals()
        if features is not None:
            # First pass builds every plan. Measure three fresh trajectories
            # with identical input noise and rotate order across trials.
            expected = [c["tex" if texture else "shape"].clone() for c in cases]
            runs[name] = []
            for offset in range(3):
                hook.events = {k:[] for k in hook.events}
                denoise(weights, cases[offset:]+cases[:offset], texture, hook)
                counts = {len(v) for v in hook.events.values()}
                if len(counts) != 1 or min(counts) <= 6 or min(counts)%6:
                    raise RuntimeError("unmatched transformer timings")
                calls[name] = min(counts)//6 - 1
                runs[name].append(hook.totals())
                for case, target in zip(cases, expected, strict=True):
                    if not torch.equal(case[name], target):
                        raise RuntimeError("nonrepeatable denoising output")
            timings[name] = {k:statistics.median(row[k] for row in runs[name]) for k in hook.events}
            print("repeated", name, calls[name], flush=True)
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
            if features is not None:
                row.update(runs=runs, calls=calls, route="full" if full else "selective")
            for key in ("shape", "tex"):
                row[key+"_l2"] = compare(torch, case[key], cases[0][key])["relative_l2_max"]
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    with explicit_stream(torch):
        index = int(sys.argv[4]) if len(sys.argv) > 4 else 20
        features = Path(sys.argv[5]) if len(sys.argv) > 5 else None
        run(*map(Path, sys.argv[1:4]), features=features, idx=index, full=sys.argv[6:] == ["full"])
