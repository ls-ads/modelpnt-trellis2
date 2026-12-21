"""Native 12-step unconditional diagnostic latents for occupancy validation.

Uses the standard negative (all-zero) conditioning branch only. This
isolates decoder behaviour without requiring an image encoder download.
"""
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

import adapter
from chain import boundaries
from profiles import Profile


@torch.no_grad()
def sample(weights, target, count=32):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(32001)
    prepare, finish, _ = boundaries(weights, Profile())
    stages = []
    for first in range(0, 30, 5):
        model, samples = adapter.load(weights, Profile(first=first, count=5, precision="bf16"))
        stages.append(model.eval().cuda())
    phases = samples[0][-2:]
    context = torch.zeros(1, 1029, 1024, device="cuda")
    times = torch.linspace(1., 0., 13, dtype=torch.float64)
    times = (5*times/(1+4*times)).tolist()
    probes = []
    torch.manual_seed(85701)
    for _ in range(count):
        latent = torch.randn(1, 8, 16, 16, 16, device="cuda")
        for t, prev in zip(times, times[1:]):
            timestep = torch.tensor([1000*t], device="cuda")
            x, mod, cond = prepare(latent, timestep, context)
            for stage in stages:
                x = stage(x, mod, cond, *phases)
            latent = latent-(t-prev)*finish(x)
        if not torch.isfinite(latent).all():
            raise ValueError("nonfinite latent")
        probes.append(latent.cpu())
    save_file({"latents": torch.cat(probes)}, str(target))
    print("unconditional", count, flush=True)


if __name__ == "__main__":
    sample(Path(sys.argv[1]), Path(sys.argv[2]))
