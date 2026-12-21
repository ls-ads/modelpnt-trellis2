"""Fixed site-count probes for decoder projections and channel-to-space upsampling."""
from sparse import neighborhood

BLOCKS = (4, 16, 8, 4)


def child_table(coords, choices):
    """Map equal-length active children to flattened parent-channel rows."""
    import torch
    if choices.dtype != torch.bool or choices.shape != (*coords.shape[:2], 8):
        raise ValueError("expected eight child flags per site")
    sizes = choices.sum((1, 2))
    if sizes.min() < 1 or sizes.min() != sizes.max():
        raise ValueError("bucket by positive active child count")
    b = coords.shape[0]
    batch, parent, child = choices.nonzero(as_tuple=True)
    bits = (child[:, None] >> torch.arange(3, device=coords.device)) & 1
    voxels = coords[batch, parent]*2+bits
    return (parent*8+child).int().reshape(b, -1), voxels.reshape(b, -1, 3)


def load(path, profile):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from safetensors import safe_open

    stage, op = profile.stage, profile.part
    channels = 1024 >> stage
    shape = "shape_dec" in profile.checkpoint
    prefix = f"blocks.{stage}.{BLOCKS[stage]}."
    if op == "input":
        prefix = "from_latent."
    if op == "output":
        prefix = "output_layer."
    if op == "subdivision" and not shape:
        raise ValueError("texture uses the shape subdivision guide")
    with safe_open(str(path), framework="pt") as f:
        tensors = {k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}

    class Part(nn.Module):
        def __init__(self):
            super().__init__()
            self.fused = False
            self.dtype = torch.float16
            for key, tensor in tensors.items():
                self.register_buffer(key.replace(".", "_"), tensor)

        def conv(self, x, indices, key):
            b, n, c = x.shape
            weight = getattr(self, key+"_weight").to(self.dtype)
            bias = getattr(self, key+"_bias").to(self.dtype)
            padded = torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)
            if self.fused:
                offset = torch.arange(b, dtype=torch.int32, device=x.device)[:, None, None]*(n+1)
                h = padded.flatten(0, 1).index_select(0, (indices+offset).reshape(-1))
                return F.linear(h.reshape(b, n, 27*c), weight.flatten(1), bias)
            h = bias.float()
            for i, w in enumerate(weight.flatten(1, 3).unbind(1)):
                selector = indices[:, :, i:i+1].long().expand(-1, -1, c)
                h = h+F.linear(padded.gather(1, selector).float(), w.float())
            return h.to(x.dtype)

        def forward(self, x, sites=None, rows=None, next_sites=None):
            if op == "input":
                return F.linear(x, self.weight, self.bias)
            if op == "output":
                return F.linear(F.layer_norm(x, (64,)), self.weight, self.bias)
            x = x.to(self.dtype)
            if op == "subdivision":
                return F.linear(x, self.to_subdiv_weight.to(x.dtype), self.to_subdiv_bias.to(x.dtype)).float()
            b, n, c = x.shape
            h = F.layer_norm(x.float(), (channels,), self.norm1_weight, self.norm1_bias, 1e-6)
            h = self.conv(F.silu(h.to(x.dtype)), sites, "conv1")

            def select(features, width):
                if not self.fused:
                    t = features.reshape(b, n*8, width)
                    return t.gather(1, rows.long().unsqueeze(-1).expand(-1, -1, width))
                offset = torch.arange(profile.batch, device=x.device, dtype=torch.int32)[:, None]
                indices = rows+offset*(8*profile.tokens)
                flat = features.reshape(profile.batch*profile.tokens*8, width)
                return flat.index_select(0, indices.flatten()).reshape(profile.batch, -1, width)

            h = select(h, channels//2)
            h = F.silu(F.layer_norm(h.float(), (channels//2,), eps=1e-6).to(x.dtype))
            h = self.conv(h, next_sites, "conv2")
            return (h+select(x, channels//8).repeat_interleave(4, dim=-1)).float()

    def sample():
        b, n = profile.batch, profile.tokens
        width = {"input": 32, "output": 64}.get(op, channels)
        x = torch.randn(b, n, width, device="cuda")
        if op != "upsample":
            return (x,)
        dimension = 32 << stage
        flat = torch.arange(n, device="cuda")
        xyz = torch.stack((flat//dimension**2, flat//dimension%dimension, flat%dimension), -1)
        xyz = xyz[None].expand(b, -1, -1)
        choices = torch.zeros(b, n, 8, device="cuda", dtype=torch.bool)
        choices.scatter_(2, torch.rand(b, n, 8, device="cuda").topk(3, -1).indices, True)
        rows, voxels = child_table(xyz, choices)
        return x, neighborhood(xyz), rows, neighborhood(voxels)

    return Part(), [sample(), sample()]


def convert(model, dtype):
    model.fused = True
    model.dtype = dtype
    return model
