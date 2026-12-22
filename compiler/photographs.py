"""Two photo-conditioned structure trajectories and matched downstream mesh checks."""
from pathlib import Path
import json
import sys

import torch
from safetensors.torch import load_file, save_file

import adapter
import geometry
from chain import boundaries
from compare_geometry import compare
from profiles import Profile


@torch.no_grad()
def structure(weights, features, out):
    config = geometry.pipeline(weights)["sparse_structure_sampler"]
    prepare, finish, _ = boundaries(weights, Profile())
    stages = []
    for first in range(0, 30, 5):
        model, samples = adapter.load(weights, Profile(first=first, count=5, precision="bf16"))
        stages.append(model.eval().cuda())
    phases = samples[0][-2:]
    times = torch.linspace(1., 0., config["params"]["steps"]+1, dtype=torch.float64)
    r = config["params"]["rescale_t"]
    times = (r*times/(1+(r-1)*times)).tolist()
    outputs = {}
    for tag, pairs in features.items():
        results = []
        for index, cond in enumerate(pairs):
            torch.manual_seed(41200+index)
            x = torch.randn(1, 8, 16, 16, 16, device="cuda")
            cond = cond[None].cuda()
            for t, prev in zip(times, times[1:]):
                def predict(context):
                    h, mod, ctx = prepare(x, torch.tensor([1000*t], device="cuda"), context)
                    for stage in stages:
                        h = stage(h, mod, ctx, *phases)
                    return finish(h)
                x = x - (t-prev)*geometry.guided(predict, cond, x, t, config)
            if not torch.isfinite(x).all():
                raise ValueError("nonfinite latent")
            results.append(x.cpu())
        outputs[tag] = torch.cat(results)
        print("denoised", tag, flush=True)
    save_file(outputs, str(out))


def main(action, weights, root, scratch):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    features = load_file(str(root/"features.safetensors"))
    expected = {"native"} if action == "nativephoto" else {"native", "onnx", "trt"}
    if set(features) != expected or any(
            x.shape != (2,1029,1024) or not torch.isfinite(x).all() for x in features.values()):
        raise ValueError("incomplete matched features")
    if action in ("guided", "nativephoto"):
        structure(weights, features, root/"photo-latents.safetensors")
    elif action in ("meshes", "fixedmeshes"):
        geometry.run(weights, root/"photo-masks.safetensors", scratch, features, fixed=action == "fixedmeshes")
        for i in range(2):
            ref = load_file(str(scratch/f"{i}-native.safetensors"))
            for tag in ("onnx", "trt"):
                test = load_file(str(scratch/f"{i}-{tag}.safetensors"))
                print(json.dumps(dict(index=i, backend=tag, **compare(ref,test))), flush=True)
    else:
        raise ValueError("unknown phase")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
