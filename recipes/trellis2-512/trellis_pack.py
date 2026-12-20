"""TRELLIS-only private wheel bundle. Trust starts at a local SHA-256 pin."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import zipfile

import stages
import trellis_env as env

NAME = "native-pack.zip"
ROLES = ("utils3d", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm", "o_voxel")
MAX_PACK = 2 * 1024**3
WHEEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{1,190}\.whl")
TARGET = "NVIDIA GeForce RTX 4090"

# Probe with the actual managed interpreter and torch installation.
PROBE = """
import json, platform, subprocess, sysconfig, torch
print(json.dumps(dict(
    gpu=torch.cuda.get_device_name(0),
    cc=list(torch.cuda.get_device_capability(0)),
    driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                    "--format=csv,noheader", "-i", "0"]).decode().strip(),
    platform=sysconfig.get_platform(), python=platform.python_version(),
    abi=sysconfig.get_config_var("SOABI"), libc=platform.libc_ver(),
    torch=torch.__version__, cuda=torch.version.cuda,
    cxx11=bool(torch._C._GLIBCXX_USE_CXX11_ABI))))
"""

# Exercise the same sparse sampler and mesh entry points used by to_glb.
SMOKE = """
import torch, cumesh, utils3d, nvdiffrast.torch, nvdiffrec_render, o_voxel._C
from flex_gemm.ops.grid_sample import grid_sample_3d
mesh = cumesh.CuMesh()
mesh.init(torch.eye(3, device="cuda"), torch.tensor([[0,1,2]], dtype=torch.int32, device="cuda"))
v, f = mesh.read()
if v.shape != (3,3) or f.shape != (1,3):
    raise RuntimeError("CuMesh smoke failed")
coords = torch.cartesian_prod(*[torch.arange(2, device="cuda", dtype=torch.int32)] * 3)
values = torch.ones((8, 4), device="cuda")
sample = grid_sample_3d(values, torch.cat([torch.zeros_like(coords[:, :1]), coords], -1),
                        shape=torch.Size([1, 4, 2, 2, 2]),
                        grid=torch.full((1, 1, 3), 0.5, device="cuda"), mode="trilinear")
torch.cuda.synchronize()
if sample.numel() != 4 or not torch.allclose(sample, torch.ones_like(sample)):
    raise RuntimeError("FlexGEMM smoke failed")
"""


def fingerprint(recipe, output):
    target = json.loads(output([str(env.interpreter()), "-c", PROBE]).decode().splitlines()[-1])
    gpu = recipe.get("params", {}).get("native_gpu", TARGET)
    if gpu != TARGET and (gpu not in ("NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation")
                          or recipe["params"].get("native_driver_policy") != "cuda124"):
        raise ValueError("unsupported native GPU")
    if (target["platform"] != "linux-x86_64" or target["gpu"] != gpu or target["cc"] != [8, 9]
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", target["driver"])
            or not target["abi"] or target["libc"][0] != "glibc"):
        raise ValueError("native pack needs Linux x86_64 glibc and the selected Ada GPU with a known driver")
    pins = {k: v for k, v in recipe["pins"].items() if k != "native_pack"}
    return {"version": 1, "target": target,
            "pins_sha256": hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()}


def regular(item):
    mode = stat.S_IFMT(item.external_attr >> 16)
    return not item.is_dir() and mode in (0, stat.S_IFREG) and item.orig_filename == item.filename


def check_wheel(path):
    # Pip owns wheel installation. Reject links, ambiguous names, traversal
    # and excessive decompressed size before allowing it to open a wheel.
    with zipfile.ZipFile(path) as wheel:
        items = wheel.infolist()
        if (not items or len(items) > 50000 or sum(i.file_size for i in items) > MAX_PACK
                or len(set(wheel.namelist())) != len(items)):
            raise ValueError("invalid wheel inventory")
        for item in items:
            name = item.filename
            if (not regular(item) or ":" in name or "\\" in name
                    or any(part in ("", ".", "..") for part in name.split("/"))):
                raise ValueError("unsafe wheel path")


def verified_copy(source, wanted, destination):
    if not re.fullmatch(r"[a-f0-9]{64}", wanted):
        raise ValueError("native_pack requires build or a SHA-256 pin")
    if source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= MAX_PACK:
        raise ValueError("missing or oversized native pack")
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("xb") as dst:
        while chunk := src.read(1024 * 1024):
            if dst.tell() + len(chunk) > MAX_PACK:
                raise ValueError("oversized native pack")
            digest.update(chunk)
            dst.write(chunk)
    if digest.hexdigest() != wanted:
        raise ValueError("native pack SHA-256 mismatch")


def restore(source, wanted, directory, expected):
    # Inspect only a verified, private copy. Nothing from a member path is
    # used until all names pass the strict flat-file allowlist.
    archive = directory / NAME
    verified_copy(source, wanted, archive)
    with zipfile.ZipFile(archive) as bundle:
        items = bundle.infolist()
        if (len(items) != len(ROLES) + 1 or len(set(bundle.namelist())) != len(items)
                or any(not regular(i) or i.compress_type != zipfile.ZIP_STORED for i in items)
                or sum(i.file_size for i in items) > MAX_PACK
                or "manifest.json" not in bundle.namelist()
                or bundle.getinfo("manifest.json").file_size > 16384):
            raise ValueError("invalid native pack inventory")
        manifest = json.loads(bundle.read("manifest.json"))
        if manifest["fingerprint"] != expected:
            raise ValueError("native pack runtime or pins differ")
        wheels = manifest["wheels"]
        if (set(wheels) != set(ROLES) or
                {w["name"] for w in wheels.values()} != set(bundle.namelist()) - {"manifest.json"}):
            raise ValueError("incorrect wheel inventory")
        paths = []
        for role in ROLES:
            info = wheels[role]
            if not WHEEL.fullmatch(info["name"]):
                raise ValueError("unsafe wheel name")
            path = directory / info["name"]
            with bundle.open(path.name) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if path.stat().st_size != info["bytes"] or stages.sha256(path) != info["sha256"]:
                raise ValueError("native wheel checksum mismatch")
            check_wheel(path)
            paths.append(str(path))
        return paths


def build(sources, directory, target, call):
    wheels = {}
    env.activate()
    for role, package in zip(ROLES, sources, strict=True):
        folder = directory / role
        folder.mkdir()
        call([str(env.interpreter()), "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
              "--no-build-isolation", "--wheel-dir", str(folder), package])
        path, = folder.glob("*.whl")
        if not WHEEL.fullmatch(path.name):
            raise ValueError("unsupported wheel name")
        check_wheel(path)
        env.pip(str(path), options=("--no-deps", "--no-index", "--only-binary=:all:"), call=call)
        wheels[role] = {"name": path.name, "sha256": stages.sha256(path), "bytes": path.stat().st_size}
    return {"fingerprint": target, "wheels": wheels}


def binary_install(uv, python, constraints, packages, call, index=None):
    """One writer per environment. No source distributions or project config."""
    cmd = [uv, "--no-config", "--no-python-downloads", "pip", "install", "--python", str(python),
           "--only-binary=:all:", "--constraints", str(constraints)]
    if index:
        cmd.extend(["--index-url", index])
    call([*cmd, *packages])


def parallel_dependencies(recipe, uv, code, packages, call, fetch, phase):
    """BATCH-046. Overlap independent transfers, never two package installers."""
    from concurrent.futures import ThreadPoolExecutor
    import pinned_env as base

    start = time.monotonic()

    def timed(fn, *args, **options):
        before = time.monotonic()
        result = fn(*args, **options)
        return result, round(time.monotonic() - before, 3)

    if not base.digest_pin(recipe, base.WHEEL_DIGEST):
        raise ValueError("parallel restore requires pinned FlashAttention")
    index = base.pin(recipe, "torch_index", base.URL)
    cuda = "cu" + base.pin(recipe, "cuda", base.VERSION).replace(".", "")
    torch = [f"{name}=={base.pin(recipe, name, base.VERSION)}+{cuda}" for name in ("torch", "torchvision")]
    install = (uv, env.interpreter(), Path.cwd() / base.CONSTRAINTS)
    with ThreadPoolExecutor(max_workers=2) as pool:
        source = pool.submit(timed, env.checkout, "trellis", "https://github.com/microsoft/TRELLIS.2.git",
                             base.pin(recipe, code), call)
        flash = pool.submit(timed, base.fetch_pinned, recipe, base.WHEEL_PIN, Path.cwd() / "wheels", fetch)
        phase("torch")
        _, torch_s = timed(binary_install, *install, torch, call, index)
        phase("packages")
        _, packages_s = timed(binary_install, *install, packages, call)
        _, checkout_s = source.result()
        (wheel, digest, pinned), download_s = flash.result()
    if not pinned:
        raise ValueError("unverified FlashAttention wheel")
    phase("flash")
    _, flash_s = timed(env.pip, str(wheel), options=("--no-deps", "--no-index"), call=call)
    return {base.WHEEL_DIGEST: digest, base.WHEEL_DIGEST + "_pinned": True,
            "parallel_restore": {"torch_s": torch_s, "packages_s": packages_s, "checkout_s": checkout_s,
                                 "flash_download_s": download_s, "flash_install_s": flash_s,
                                 "wall_s": round(time.monotonic() - start, 3)}}


class Pack:
    def __init__(self, run, inputs):
        self.recipe = run.recipe
        self.pin = self.recipe["pins"]["native_pack"]
        self.restoring = self.pin != "build"
        mode = self.recipe.get("params", {}).get("native_install", "serial")
        if mode not in ("serial", "parallel") or (mode == "parallel" and not self.restoring):
            raise ValueError("parallel installation requires a native restore")
        self.parallel = mode == "parallel"
        policy = self.recipe.get("params", {}).get("native_driver_policy", "exact")
        if policy not in ("exact", "cuda124") or (policy != "exact" and not self.restoring):
            raise ValueError("unsupported native driver policy")
        self.qualify_driver = policy == "cuda124"
        self.out = run.out
        self.path = inputs / NAME if self.restoring else run.out / NAME
        if self.restoring and not re.fullmatch(r"[a-f0-9]{64}", self.pin):
            raise ValueError("native_pack requires build or a SHA-256 pin")

    def phase(self, name):
        if self.parallel:
            stages.write_json(self.out / "native-phase.json", {"phase": name})

    def install(self, sources, call, output):
        self.phase("native")
        start = time.monotonic()
        target = fingerprint(self.recipe, output)
        expected = target
        qualification = {}
        if self.qualify_driver:
            from native_driver import qualify
            driver = self.recipe["params"]["native_driver"]
            qualification["driver_qualification"] = qualify(target["target"], driver)
            # Compare the source driver's version against the trusted manifest.
            # Keep the actual observed fingerprint intact for the receipt.
            expected = dict(target, target=dict(target["target"], driver=driver, gpu=TARGET))
            if target["target"]["gpu"] != TARGET:
                qualification["archive_gpu"] = TARGET
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            directory = Path(tmp)
            if self.restoring:
                paths = restore(self.path, self.pin, directory, expected)
                verified = time.monotonic()
                env.pip(*paths, options=("--no-deps", "--no-index", "--only-binary=:all:"), call=call)
            else:
                manifest = build(sources, directory, target, call)
            self.phase("verify")
            call([str(env.interpreter()), "-c", SMOKE])
            if not self.restoring:
                with zipfile.ZipFile(self.path, "w") as bundle:
                    bundle.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
                    for role, item in manifest["wheels"].items():
                        bundle.write(directory / role / item["name"], item["name"])
                if self.path.stat().st_size > MAX_PACK:
                    raise ValueError("native pack exceeds limit")
        return {**qualification, "mode": "restore" if self.restoring else "build", "bytes": self.path.stat().st_size,
                "sha256": self.pin if self.restoring else stages.sha256(self.path), "fingerprint": target,
                "verify_unpack_s": round(verified - start, 3) if self.restoring else None,
                "native_s": round(time.monotonic() - start, 3), "smoke": "passed"}
