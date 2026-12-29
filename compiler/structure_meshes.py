"""Isolate downstream effects of the structure scheduler on two photographs."""
from pathlib import Path
import json
import sys

import torch
from safetensors.torch import load_file

from compare_geometry import compare
from geometry import decode_cases, pipeline
from structure_routes import ENGINES, MODES


ROUTES = tuple(engine+"_"+mode for engine in ENGINES for mode in MODES)


def cases_for(grids, features, reference, device, routes=ROUTES):
    if set(grids) != set(routes):
        raise ValueError("incomplete structure grid comparison")
    if features.shape != (2,1029,1024) or not torch.isfinite(features).all():
        raise ValueError("invalid native image features")
    if reference.dtype != torch.bool or not torch.equal(grids["native_serial"], reference):
        raise ValueError("reference occupancy changed")
    cases = []
    for index in range(2):
        cond = features[index:index+1].to(device)
        for tag in routes:
            grid = grids[tag]
            if grid.dtype != torch.bool or grid.shape != (2,32,32,32):
                raise ValueError("invalid occupancy grid")
            xyz = grid[index].nonzero()
            if not 128 <= len(xyz) <= 4096:
                raise ValueError(f"outside decoder envelope {index} {tag}")
            cases.append(dict(index=index, backend=tag, coords=xyz[None].to(device), features=cond))
    return cases


@torch.no_grad()
def main(weights, work, scratch, suite="structure"):
    if suite == "tail":
        from structure_tail import SCHEDULES
        routes = tuple(SCHEDULES)
    elif suite == "structure":
        routes = ROUTES
    else:
        raise ValueError("unknown structure experiment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    features = load_file(str(work/"features.safetensors"))["native"]
    reference = load_file(str(work/"photo-masks.safetensors"))["native"]
    grids = load_file(str(work/f"{suite}-grids.safetensors"))
    cases = cases_for(grids, features, reference, "cuda", routes)
    scratch.mkdir(exist_ok=False)
    decode_cases(weights, pipeline(weights), cases, scratch, verbose=False)
    for i in range(2):
        ref = load_file(str(scratch/f"{i}-native_serial.safetensors"))
        for tag in routes:
            if tag == "native_serial":
                continue
            candidate = load_file(str(scratch/f"{i}-{tag}.safetensors"))
            row = compare(ref, candidate)
            print(json.dumps(dict(index=i, route=tag, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
