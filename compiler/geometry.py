"""512 diagnostic, sharing all noise by coordinate.

By default only the structure decoder changes. Equal-length flow attention and a
gather implementation of submanifold convolution avoid native extensions.
Output is a diagnostic triangle mesh with per-voxel material data. This is
not a textured production asset or the native FlexGEMM reference.
"""
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

import adapter
from chain import boundaries
from expand import BLOCKS, child_table
from profiles import Profile, verify_file
import sparse


def pipeline(weights):
    path = weights/"pipeline.json"
    if not path.exists():
        url = f"https://huggingface.co/{adapter.MODEL}/resolve/{adapter.REVISION}/pipeline.json"
        with urlopen(url, timeout=90) as response:
            path.write_bytes(response.read())
    verify_file(path, "222c359ab1ed9bc6735a640a34f95d47f8681b9bc4aaa101bfb80274676253c6")
    return json.loads(path.read_bytes())["args"]


def phase(xyz):
    freq = 1/(10000**(torch.arange(21, device="cuda")/21))
    theta = F.pad((xyz.float()[..., None]*freq).reshape(1, -1, 1, 63), (0, 1))
    return theta.cos(), theta.sin()


def guided(predict, features, x, t, config, *, paired=False):
    """Euler velocity with the pinned guidance interval and x0 rescaling."""
    params = config["params"]
    low, high = params["guidance_interval"]
    strength = params["guidance_strength"] if low <= t <= high else 1.
    if strength == 0:
        return predict(torch.zeros_like(features))
    if strength == 1:
        return predict(features)
    if paired:
        joint = predict(torch.cat((features, torch.zeros_like(features)), dim=0))
        if joint.shape != (2*x.shape[0], *x.shape[1:]):
            raise ValueError("invalid paired prediction")
        positive, negative = joint.chunk(2, dim=0)
    else:
        positive = predict(features)
        negative = predict(torch.zeros_like(features))
    velocity = strength*positive + (1-strength)*negative
    scale = params["guidance_rescale"]
    if scale == 0:
        return velocity
    minimum = config["args"]["sigma_min"]
    base = (1-minimum)*x
    sigma = minimum + (1-minimum)*t
    pos, cfg = base-sigma*positive, base-sigma*velocity
    dims = tuple(range(1, x.ndim))
    adjusted = cfg*(pos.std(dim=dims, keepdim=True)/cfg.std(dim=dims, keepdim=True))
    return (base-(scale*adjusted + (1-scale)*cfg))/sigma


def denoise(weights, cases, texture, hook=None):
    if any("features" in c for c in cases):
        config = pipeline(weights)
    key = "imgshape2tex" if texture else "img2shape"
    ckpt, = [name for name in adapter.FILES if key in name and "512" in name]
    profile = Profile(count=5, precision="bf16", checkpoint=ckpt)
    prepare, finish, width = boundaries(weights, profile)
    if width != (64 if texture else 32):
        raise ValueError("unexpected latent width")
    blocks = []
    for i in range(0, 30, 5):
        net, _ = adapter.load(weights, replace(profile, first=i))
        blocks.append(net.eval().cuda())
    cond = torch.zeros(1, 1029, 1024, device="cuda")
    times = torch.linspace(1., 0., 13, dtype=torch.float64)
    times = (3*times/(1+2*times)).tolist()
    for case in cases:
        torch.manual_seed(10000+case["index"]+100*int(texture))
        xyz = case["coords"]
        x = torch.randn(32, 32, 32, 32, device="cuda")[tuple(xyz.unbind(-1))]
        phases = phase(xyz)
        for t, prev in zip(times, times[1:]):
            latent = torch.cat([x, case["shape"]], -1) if texture else x
            def predict(condition):
                h, mod, context = prepare(latent, torch.tensor([1000*t], device="cuda"), condition)
                for i, net in enumerate(blocks):
                    args = (h, mod, context, *phases)
                    h = net(*args) if hook is None else hook(case, profile, i, net, args)
                return finish(h)

            if "features" in case:
                params = config["tex_slat_sampler" if texture else "shape_slat_sampler"]
                velocity = guided(predict, case["features"], x, t, params)
            else:
                velocity = predict(cond)
            x = x - (t-prev)*velocity
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite sparse features")
        case["tex" if texture else "shape"] = x


def decode(s, xyz, z, guides=None):
    def linear(k, x):
        return F.linear(x, s[k+".weight"].to(x.dtype), s[k+".bias"].to(x.dtype))

    def conv(k, x, indices):
        w = s[k+".weight"].half().flatten(1)
        b = s[k+".bias"].half()
        padded = torch.cat([x, torch.zeros_like(x[:1])])
        parts = []
        for ids in indices.split(4096):
            gathered = padded.index_select(0, ids.reshape(-1)).reshape(ids.shape[0], -1)
            parts.append(F.linear(gathered, w, b))
        return torch.cat(parts)

    def norm(k, x):
        return F.layer_norm(x.float(), x.shape[-1:], s[k+".weight"].float(),
                            s[k+".bias"].float(), 1e-6).half()

    x = linear("from_latent", z.float()).half()
    indices = sparse.neighborhood(xyz[None])[0]
    subs = []
    for stage, count in enumerate(BLOCKS):
        for block in range(count):
            k = f"blocks.{stage}.{block}."
            h = norm(k+"norm", conv(k+"conv", x, indices))
            x = x + linear(k+"mlp.2", F.silu(linear(k+"mlp.0", h)))
        k = f"blocks.{stage}.{count}."
        mask = linear(k+"to_subdiv", x)>0 if guides is None else guides[stage]
        if not 0 < mask.sum() <= 1500000:
            raise ValueError("unexpected active voxel count")
        subs.append(mask)
        rows, coords = child_table(xyz[None], mask[None])
        xyz = coords[0]
        h = conv(k+"conv1", F.silu(norm(k+"norm1", x)), indices)
        h = h.reshape(x.shape[0]*8, -1).index_select(0, rows[0])
        skip = x.reshape(x.shape[0]*8, -1).index_select(0, rows[0]).repeat_interleave(4, dim=-1)
        h = F.silu(F.layer_norm(h.float(), h.shape[-1:], eps=1e-6).half())
        indices = sparse.neighborhood(xyz[None])[0]
        x = conv(k+"conv2", h, indices) + skip
    y = linear("output_layer", F.layer_norm(x.float(), x.shape[-1:]))
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite decoder")
    return xyz, y, subs


def mesh(coords, fields):
    # Follow the pinned flexible dual grid edge and diagonal conventions.
    ids = sparse.neighborhood(coords[None])[0]
    vertices = (coords.float()+2*fields[:, :3].sigmoid()-.5)/512-.5
    weights = F.softplus(fields[:, 6])
    rings = torch.tensor([[13,14,17,16], [13,22,23,14], [13,16,25,22]], device="cuda")
    active, axis = (fields[:, 3:6]>0).nonzero(as_tuple=True)
    quads = ids[active[:, None], rings[axis]].long()
    quads = quads[(quads < len(coords)).all(-1)]
    w = weights[quads]
    first = w[:, 0]*w[:, 2] > w[:, 1]*w[:, 3]
    triangles = torch.where(first[:, None], quads[:, [0,1,2,0,2,3]],
                            quads[:, [0,1,3,3,1,2]]).reshape(-1, 3)
    if not triangles.numel():
        raise ValueError("empty triangle set")
    return vertices, triangles


def metrics(xyz, vertices, faces, material):
    edges = torch.cat([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    edge_ids = edges.amin(1)*len(vertices)+edges.amax(1)
    _, freq = torch.unique(edge_ids, return_counts=True)
    verts = vertices[faces]
    area = torch.linalg.cross(verts[:, 1]-verts[:, 0], verts[:, 2]-verts[:, 0]).norm(dim=1)*.5
    return dict(sites=len(xyz), faces=len(faces), boundary=int((freq==1).sum()),
                nonmanifold=int((freq>2).sum()), degenerate=int((area<1e-12).sum()),
                area=round(float(area.sum()), 6),
                rgb=[round(v, 4) for v in material[:, :3].mean(0).tolist()])


@torch.no_grad()
def run(weights, masks, destination, features=None, fixed=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = pipeline(weights)
    grids = load_file(str(masks))
    if fixed:
        if features is None:
            raise ValueError("fixing occupancy requires photo features")
        grids = {key:grids["native"] for key in grids}
    destination.mkdir(exist_ok=False)
    count = grids["native"].flatten(1).sum(1)
    changes = sum((grid!=grids["native"]).flatten(1).sum(1) for grid in grids.values())
    eligible = [i for i in range(len(count)) if 128<=int(count[i])<=4096]
    if not eligible:
        raise ValueError("no samples in memory envelope")
    chosen = sorted(eligible, key=lambda i: int(changes[i]), reverse=True)[:3]
    cases = [dict(index=i, backend=k, coords=grids[k][i].nonzero()[None].cuda())
             for i in chosen for k in ("native", "onnx", "trt")]
    if features is not None:
        if len(chosen) != len(count) or len(count) != 2:
            raise ValueError("expected two in-range photo cases")
        for case in cases:
            case["features"] = features[case["backend"]][case["index"]].unsqueeze(0).cuda()
    print("selected", chosen, flush=True)
    decode_cases(weights, config, cases, destination)


@torch.no_grad()
def decode_cases(weights, config, cases, destination, *, verbose=True):
    """Denoise each matched case, then decode on the same sparse implementation."""
    for texture in (False, True):
        denoise(weights, cases, texture)
        gc.collect()
        torch.cuda.empty_cache()
        print("denoised", "tex" if texture else "shape", flush=True)

    def decoder(prefix):
        k, = [k for k in sparse.FILES if prefix in k]
        return load_file(str(verify_file(weights/k, sparse.FILES[k])), device="cuda:0")

    shape, texture = decoder("shape_dec"), decoder("tex_dec")
    for case in cases:
        def scaled(name):
            stats = config[name+"_slat_normalization"]
            return (case[name][0]*torch.tensor(stats["std"], device="cuda")
                    + torch.tensor(stats["mean"], device="cuda"))
        initial = case["coords"][0]
        xyz, fields, guides = decode(shape, initial, scaled("shape"))
        positions, faces = mesh(xyz, fields)
        coords, values, _ = decode(texture, initial, scaled("tex"), guides)
        if not torch.equal(xyz, coords):
            raise ValueError("texture guide mismatch")
        material = values*.5+.5
        if verbose:
            data = dict(index=case["index"], backend=case["backend"], inputs=len(initial),
                        **metrics(xyz, positions, faces, material))
            print(json.dumps(data), flush=True)
        save_file({k:v.contiguous().cpu() for k,v in dict(
            xyz=xyz, vertices=positions, faces=faces, material=material).items()},
            str(destination/f"{case['index']}-{case['backend']}.safetensors"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
