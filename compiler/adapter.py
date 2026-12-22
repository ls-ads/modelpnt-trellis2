"""Fixed-length block groups for structure, shape and texture flows."""
from profiles import verify_file
import sparse
import expand

MODEL = "microsoft/TRELLIS.2-4B"
REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
FILES = {
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors": "07cd0596f634c5adc1890023d16023afc5eed02fb84b22bb23aff5bf0030fbbd",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors": "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors": "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors": "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors": "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6"
}


def fetch(root):
    from urllib.request import urlopen
    import shutil
    for name, expected in (FILES | sparse.FILES).items():
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            partial = path.with_suffix(".partial")
            with urlopen(url, timeout=180) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify_file(partial, expected).replace(path)
        verify_file(path, expected)
        print("verified", name, flush=True)


SOURCE = "https://raw.githubusercontent.com/microsoft/TRELLIS.2/75fbf0183001ed9876c8dbb35de6b68552ee08bd/trellis2/modules/"
PINS = {
    "attention/modules.py": "c055ef95e997233dbec331a3d505a066c52817998726ed2a766d2936790eb65a",
    "attention/full_attn.py": "64c43354780dcbc3dcf7612ac5e53d6e21c2081234ea63cd329a77f4185dadfc",
    "attention/rope.py": "e3e2a18ea810d090d2766512576398ae21e4e8948bb1097674bd4bafe08197bb",
    "transformer/modulated.py": "11fc0179bb68eac6898b0d5c1e73fbdf9012e160c99e77d8ac6a9df6c2e25f83",
    "transformer/blocks.py": "2b313c1c5d523231f5dcdc00f86d530033087bb6539de378e75261b3ccb2dfbf",
    "norm.py": "f89c40abf3356f7b06fc85f0498cd77eefb677a0e0d370a43d14a735f4c40172",
    "utils.py": "09fb39eb94844417e186acf6e073fa376e49117078c3c69c887dfa85468e8418",
}


def upstream(root):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    import sys
    with TemporaryDirectory() as tmp:
        base = Path(tmp)/"flow_source"
        for name, sha in PINS.items():
            cached = root/"source"/name
            if not cached.exists():
                cached.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(SOURCE+name, timeout=60) as f:
                    cached.write_bytes(f.read())
            body = verify_file(cached, sha).read_text()
            if name == "utils.py":
                body = "\n".join(line for line in body.splitlines()
                                 if not line.startswith(("from ..modules import sparse", "    sp.Sparse")))
            dest = base/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body)
            (dest.parent/"__init__.py").touch()
        (base/"attention/config.py").write_text("BACKEND = 'sdpa'\n")
        (base/"attention/__init__.py").write_text("from .modules import MultiHeadAttention\n")
        sys.path.insert(0, tmp)
        try:
            from flow_source.transformer.modulated import ModulatedTransformerCrossBlock
            return ModulatedTransformerCrossBlock
        finally:
            sys.path.pop(0)


def load(root, profile):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from safetensors import safe_open

    pins = FILES | sparse.FILES
    expected = pins[profile.checkpoint]
    path = verify_file(root/profile.checkpoint, expected)
    if profile.checkpoint in sparse.FILES:
        if profile.part != "block":
            return expand.load(path, profile)
        return sparse.load(path, profile)
    if profile.part != "block":
        raise ValueError("decoder component needs a decoder checkpoint")
    n = profile.tokens
    if profile.checkpoint.startswith("ckpts/ss_") and n != 4096:
        raise ValueError("dense structure needs the full grid")

    class InterleavedRotary(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, position, cos, sin):
            flat = x.reshape(x.shape[0], x.shape[1], 12, 64, 2)
            rotated = torch.view_as_complex(flat)*torch.complex(cos, sin)[None, :, None, :]
            return torch.view_as_real(rotated).flatten(2)

        @staticmethod
        def symbolic(g, x, position, cos, sin):
            y = g.op("com.microsoft::RotaryEmbedding", x, position, cos, sin,
                     num_heads_i=12, rotary_embedding_dim_i=128, interleaved_i=1)
            return y.setType(x.type())

    class FusedAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            def heads(x):
                return x.reshape(x.shape[0], x.shape[1], 12, 128).transpose(1, 2)
            h = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
            return h.transpose(1, 2).flatten(2)

        @staticmethod
        def symbolic(g, q, k, v):
            y = g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=12)
            return y.setType(q.type())

    class Block(nn.Module):
        fused_ort = None
        native_rotary = False
        def __init__(self, tensors):
            super().__init__()
            self.linears = nn.ModuleDict()
            for key in ("self_attn.to_qkv", "self_attn.to_out", "cross_attn.to_q",
                        "cross_attn.to_kv", "cross_attn.to_out", "mlp.mlp.0", "mlp.mlp.2"):
                w = tensors.pop(key+".weight")
                layer = nn.Linear(w.shape[1], w.shape[0], device="meta")
                layer.weight = nn.Parameter(w.bfloat16())
                layer.bias = nn.Parameter(tensors.pop(key+".bias").bfloat16())
                self.linears[key.replace(".", "_")] = layer
            for key, value in tensors.items():
                self.register_buffer(key.replace(".", "_"), value.float())

        def attention(self, x, context=None, phase=None):
            b, length, _ = x.shape
            if context is None:
                prefix = "self_attn_"
                q, k, v = self.linears.self_attn_to_qkv(x).reshape(b, length, 3, 12, 128).unbind(2)
            else:
                prefix = "cross_attn_"
                q = self.linears.cross_attn_to_q(x).reshape(b, length, 12, 128)
                k, v = self.linears.cross_attn_to_kv(context).reshape(b, -1, 2, 12, 128).unbind(2)

            def norm(t, name):
                gamma = getattr(self, prefix+name+"_rms_norm_gamma")
                return (F.normalize(t.float(), dim=-1)*gamma*(128**.5)).to(x.dtype)

            def rotate(t):
                cos, sin = phase
                if self.native_rotary:
                    position = torch.zeros(1, device=t.device, dtype=torch.int64)
                    rotated = InterleavedRotary.apply(t.float().flatten(2), position,
                                                cos.reshape(length, 64), sin.reshape(length, 64))
                    return rotated.reshape(b, length, 12, 128).to(t.dtype)
                real, imag = t.float().reshape(b, length, 12, 64, 2).unbind(-1)
                return torch.stack((real*cos-imag*sin, real*sin+imag*cos), -1).flatten(-2).to(t.dtype)

            q, k = norm(q, "q"), norm(k, "k")
            if phase is not None:
                q, k = rotate(q), rotate(k)
            if self.fused_ort:
                # MHA in ORT 1.21 CUDA supports FP16 and FP32, not BF16.
                # Retain BF16 projections and evaluate the conversion explicitly.
                dtype = torch.float16 if self.fused_ort == "fp16" else torch.float32
                h = FusedAttention.apply(*(arg.flatten(2).to(dtype) for arg in (q, k, v)))
                return self.linears[prefix+"to_out"](h.to(x.dtype))
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.linears[prefix+"to_out"](y.transpose(1, 2).reshape(b, length, 1536))

        def forward(self, x, mod, context, phase):
            a, b, c, d, e, f = (self.modulation+mod).to(x.dtype).unsqueeze(1).chunk(6, dim=-1)
            h = F.layer_norm(x.float(), (1536,), eps=1e-6).to(x.dtype)
            x = x + self.attention(h*(1+b)+a, phase=phase)*c
            h = F.layer_norm(x.float(), (1536,), self.norm2_weight, self.norm2_bias, 1e-6)
            x = x + self.attention(h.to(x.dtype), context)
            h = F.layer_norm(x.float(), (1536,), eps=1e-6).to(x.dtype)
            h = self.linears.mlp_mlp_0(h*(1+e)+d)
            return x + self.linears.mlp_mlp_2(F.gelu(h, approximate="tanh"))*f

    class Segment(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            with safe_open(str(path), framework="pt") as weights:
                for i in range(profile.first, profile.first+profile.count):
                    prefix = f"blocks.{i}."
                    self.layers.append(Block({k[len(prefix):]: weights.get_tensor(k)
                                              for k in weights.keys() if k.startswith(prefix)}))

        def forward(self, x, mod, context, cos, sin):
            dtype = self.layers[0].linears.self_attn_to_qkv.weight.dtype
            x, mod, context = x.to(dtype), mod.to(dtype), context.to(dtype)
            for layer in self.layers:
                x = layer(x, mod, context, (cos, sin))
            return x.float()

    b = profile.batch
    grid = 16 if "ss_flow" in profile.checkpoint else 64
    coords = torch.arange(n, device="cuda")
    xyz = torch.stack((coords//(grid*grid), coords//grid%grid, coords%grid), -1).float()
    freqs = 1/(10000**(torch.arange(21, device="cuda")/21))
    angles = F.pad((xyz[..., None]*freqs).reshape(1, n, 1, 63), (0, 1))
    cond = 4101 if "1024" in profile.checkpoint else 1029

    def sample():
        return (torch.randn(b, n, 1536, device="cuda"), torch.randn(b, 9216, device="cuda"),
                torch.randn(b, cond, 1024, device="cuda"), angles.cos(), angles.sin())

    class Native(nn.Module):
        candidate = Segment
        def __init__(self):
            super().__init__()
            block = upstream(root)
            self.layers = nn.ModuleList()
            with safe_open(str(path), framework="pt") as weights:
                for i in range(profile.first, profile.first+profile.count):
                    prefix = f"blocks.{i}."
                    layer = block(1536, 1024, 12, mlp_ratio=5.3334, use_rope=True, share_mod=True,
                                  qk_rms_norm=True, qk_rms_norm_cross=True)
                    layer.load_state_dict({k[len(prefix):]: weights.get_tensor(k)
                                           for k in weights.keys() if k.startswith(prefix)}, strict=True)
                    for m in layer.modules():
                        if isinstance(m, nn.Linear):
                            m.bfloat16()
                    self.layers.append(layer)

        def forward(self, x, mod, context, cos, sin):
            phase = torch.complex(cos.squeeze(-2), sin.squeeze(-2))
            x, mod, context = x.bfloat16(), mod.bfloat16(), context.bfloat16()
            for layer in self.layers:
                x = layer(x, mod, context, phase)
            return x.float()

    return Native(), [sample(), sample()]


def convert(model, profile):
    import torch
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[profile.precision]
    if profile.checkpoint in sparse.FILES:
        if profile.part != "block":
            return expand.convert(model, dtype)
        return sparse.convert(model, dtype)
    model = model.candidate().eval().cuda()
    for layer in model.layers:
        layer.linears.to(dtype=dtype)
    return model
