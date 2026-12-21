"""Report paired surface changes without moving generated assets off Colab."""
from pathlib import Path
import json
import sys

import torch
from safetensors.torch import load_file


def key(data):
    xyz = data["xyz"]
    return xyz.long() @ torch.tensor([512**2, 512, 1], device=xyz.device)


def compare(reference, candidate):
    # Coordinates are unique and use the same grid. Compare matched cells
    # directly, with a separate overlap statistic for cells without a match.
    ref, order = key(reference).sort()
    target = key(candidate)
    index = torch.searchsorted(ref, target).clamp_max(len(ref)-1)
    common = ref[index] == target
    match = order[index[common]]
    if not len(match):
        raise ValueError("no common active cells")
    displacement = (reference["vertices"][match]-candidate["vertices"][common]).norm(dim=1)*512
    diff = (reference["material"][match]-candidate["material"][common]).abs()
    return dict(cell_iou=round(len(match)/(len(ref)+len(target)-len(match)), 6),
                face_change=len(candidate["faces"])-len(reference["faces"]),
                displacement_voxels_p95=round(float(torch.quantile(displacement,.95)), 5),
                rgb_mae=round(float(diff[:, :3].mean()), 6),
                material_mae=round(float(diff.mean()), 6))


def report(folder):
    files = sorted(folder.glob("*-native.safetensors"))
    if len(files) != 3:
        raise ValueError("expected three matched reference scenes")
    for path in files:
        ref = load_file(str(path))
        for backend in ("onnx", "trt"):
            test = load_file(str(folder/path.name.replace("native", backend)))
            print(json.dumps(dict(index=int(path.name.split("-")[0]), backend=backend, **compare(ref, test))),
                  flush=True)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
