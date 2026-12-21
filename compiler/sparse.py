"""Fixed active-voxel buckets for TRELLIS.2 sparse ConvNeXt blocks."""
from itertools import product

FILES = {
    "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors": "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors": "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
}


def neighborhood(coords):
    """Local indices in kernel D,H,W order. N is an extra all-zero row."""
    import torch
    if coords.ndim != 3 or coords.shape[-1] != 3 or coords.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer voxel coordinates [batch, tokens, 3]")
    b, n, _ = coords.shape
    if n == 0 or coords.min() < 0 or coords.max() >= 65536:
        raise ValueError("invalid grid coordinates")
    offsets = torch.tensor(list(product((-1, 0, 1), repeat=3)), device=coords.device)
    stride = torch.tensor([65538**2, 65538, 1], device=coords.device)
    keys = ((coords.long()+1)*stride).sum(-1)
    sorted_keys, order = keys.sort(1)
    if torch.any(sorted_keys[:, 1:] == sorted_keys[:, :-1]):
        raise ValueError("duplicate coordinates")
    query = (keys.unsqueeze(-1)+(offsets*stride).sum(-1)).reshape(b, -1)
    index = torch.searchsorted(sorted_keys, query).clamp_max(n-1)
    hit = torch.gather(sorted_keys, 1, index) == query
    sites = torch.where(hit, torch.gather(order, 1, index), n)
    return sites.reshape(b, n, 27).int().contiguous()


def load(path, profile):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from safetensors import safe_open

    stage, offset = profile.stage, profile.first
    if profile.count != 1 or offset >= (4, 16, 8, 4)[stage]:
        raise ValueError("select one ConvNeXt block")
    prefix = f"blocks.{stage}.{offset}."
    with safe_open(str(path), framework="pt") as f:
        weights = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    channels = 1024 >> stage
    if weights["conv.weight"].shape != (channels, 3, 3, 3, channels):
        raise ValueError("unexpected sparse convolution layout")

    class SparseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(channels, eps=1e-6)
            self.mlp = nn.Sequential(nn.Linear(channels, channels*4), nn.SiLU(), nn.Linear(channels*4, channels))
            self.conv = nn.Linear(channels*27, channels)
            weights["conv.weight"] = weights["conv.weight"].flatten(1)
            self.load_state_dict(weights, strict=True)
            self.mlp.half()
            self.conv.half()
            self.fused = False

        def forward(self, x, sites):
            x = x.to(self.conv.weight.dtype)
            b, n, c = x.shape
            padded = torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)
            if self.fused:
                base = torch.arange(b, device=x.device, dtype=torch.int32)[:, None, None]*(n+1)
                rows = (sites+base).reshape(-1)
                values = padded.flatten(0, 1).index_select(0, rows).reshape(b, n, 27*c)
                y = self.conv(values)
            else:
                # Offset-by-offset FP32 accumulation, independent of the flattened GEMM.
                y = self.conv.bias.float()
                for k, w in enumerate(self.conv.weight.split(c, 1)):
                    idx = sites[:, :, k:k+1].long().expand(-1, -1, c)
                    y = y + F.linear(torch.gather(padded, 1, idx).float(), w.float())
                y = y.to(x.dtype)
            return (x+self.mlp(self.norm(y.float()).to(x.dtype))).float()

    def sample():
        coords = torch.arange(profile.tokens, device="cuda")
        # A shuffled connected slab exercises off-center kernel coefficients.
        coords = coords[torch.randperm(profile.tokens, device="cuda")]
        coords = torch.stack((coords//256, coords//16%16, coords%16), -1)
        grid = coords.unsqueeze(0).expand(profile.batch, -1, -1)
        return torch.randn(profile.batch, profile.tokens, channels, device="cuda"), neighborhood(grid)
    return SparseBlock(), [sample(), sample()]


def convert(model, dtype):
    model.conv.to(dtype=dtype)
    model.mlp.to(dtype=dtype)
    model.fused = True
    return model
