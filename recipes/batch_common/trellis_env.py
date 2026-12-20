"""The TRELLIS.2 environment, built the way upstream's setup.sh builds it
and kept apart from the runtime's own Python.

Upstream documents Python 3.10, torch 2.6.0 from the cu124 index and CUDA
12.4, so the install stage makes exactly that, in the run's own folder on
the local disk. pinned_env.py makes the part any recipe could want (the
standalone CPython, the activated virtual environment with its pinned
build tools, torch held at its pin, the prebuilt flash-attn wheel, a
native build whose compiler output reaches the log); this file adds what
is TRELLIS.2's own:

    cuda/      nvcc, the CUDA runtime headers and CCCL, from NVIDIA's own
               redistributable archives: what the native extensions are
               compiled with, since the image's toolkit is another major

Every version is a pin in recipe.ini. The stages after install run with
env/bin/python, not with the interpreter that started the run.

Standard library only, like stages.py. modelpnt copies this file and
pinned_env.py next to the entry script of a recipe that names them under
`support`.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

from pinned_env import (  # noqa: F401  (the names recipes and tests reach through this module)
    BUILD_PINS, BUILD_PROBE, DIGEST, ENV, LAUNCHER_STAGES, PLAIN, READING_STAGES, URL, VERSION, WHEEL_DIGEST,
    build_tools, checkout, digest_pin, download, fetch_pinned, find_uv, interpreter, pin, pip, python_for, said, short,
    wheel_name,
)
import pinned_env
import stages

VERSION_PINS = pinned_env.BASE_PINS + (pinned_env.FLASH_PIN,)
PLAIN_PINS = VERSION_PINS + BUILD_PINS + ("transformers", "utils3d", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm")
TOOLKIT_PINS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl")
URL_PINS = ("torch_index", "flash_attn_wheel") + TOOLKIT_PINS
# CUDA 12.4's own host_config.h refuses a newer gcc. Change with `cuda`.
GCC_NEWEST = 13

PROBE = pinned_env.probe(("torchvision", "flash_attn", "transformers"))


def check_pins(recipe):
    """Every pin the environment needs is there, and they agree with each
    other: the wheel is the one built for this Python, torch and CUDA."""
    for name in PLAIN_PINS:
        pin(recipe, name, VERSION if name in VERSION_PINS + BUILD_PINS else PLAIN)
    for name in URL_PINS:
        pin(recipe, name, URL)
    for name in TOOLKIT_PINS:
        if digest_pin(recipe, name + "_sha256") is None:
            raise ValueError(f"recipe pin `{name}_sha256` is NVIDIA's published SHA-256, not {stages.UNVERIFIED}")
        if f"-{pin(recipe, 'cuda')}." not in wheel_name(recipe, name):
            raise ValueError(f"recipe pin `{name}` is not a CUDA {pin(recipe, 'cuda')} archive")
    pinned_env.check_base(recipe)


def make_venv(recipe, call=subprocess.check_call, which=shutil.which):
    return pinned_env.make_venv(recipe, call, which, activate)


def unpack(archive, folder):
    """An NVIDIA redistributable archive, without its one top folder."""
    with tarfile.open(archive) as tar:
        for member in tar:
            rest = member.name.partition("/")[2]
            if not rest:
                continue
            member.name = rest
            if member.islnk():
                member.linkname = member.linkname.partition("/")[2]
            tar.extract(member, folder, filter="data")


def make_toolkit(recipe, output=subprocess.check_output, fetch=download):
    """A CUDA toolkit of the pinned release for the native extensions to
    compile with, or one line saying why there is none. The image's own
    toolkit is reported and not used: it follows the image, not torch."""
    cuda = Path.cwd() / "cuda"
    found = {
        "image_nvcc": said(output, ["/usr/local/cuda/bin/nvcc", "--version"]),
        "gcc": said(output, ["gcc", "-dumpfullversion", "-dumpversion"]),
    }
    print("toolkit found on the image:", json.dumps(found, sort_keys=True), flush=True)
    major = re.match(r"\d+", found["gcc"])
    if not major:
        raise RuntimeError(f"no gcc to compile the native extensions with: {found['gcc']}")
    if int(major.group()) > GCC_NEWEST:
        raise RuntimeError(
            f"gcc {found['gcc']} is newer than CUDA {pin(recipe, 'cuda')}'s nvcc accepts ({GCC_NEWEST}): "
            "the native extensions cannot be compiled on this image"
        )
    shutil.rmtree(cuda, ignore_errors=True)
    cuda.mkdir()
    for name in TOOLKIT_PINS:
        archive, _digest, _pinned = fetch_pinned(recipe, name, Path.cwd() / "archives", fetch)
        unpack(archive, cuda)
        archive.unlink()
    if not (cuda / "lib64").exists():
        (cuda / "lib64").symlink_to("lib")
    found["nvcc"] = said(output, [str(cuda / "bin" / "nvcc"), "--version"])
    release = re.search(r"release (\d+\.\d+)", found["nvcc"])
    missing = [part for part in ("bin/nvcc", "include/cuda_runtime.h", "lib/libcudart.so") if not (cuda / part).exists()]
    if missing or not release or release.group(1) != pin(recipe, "cuda"):
        raise RuntimeError(
            f"the CUDA {pin(recipe, 'cuda')} toolkit in {cuda} is not usable: "
            f"nvcc says `{found['nvcc']}`, missing {', '.join(missing) or 'nothing'}"
        )
    activate()
    return found


def activate():
    """What every stage's process needs: the attention backend both
    TRELLIS.2 paths accept, the environment as an activated one, and the
    toolkit the extensions were built with, in case one compiles
    something more when it is first used."""
    # Sparse attention has no sdpa or naive path, so there is no choice.
    os.environ.update(ATTN_BACKEND="flash_attn", SPARSE_ATTN_BACKEND="flash_attn")
    # VIRTUAL_ENV, env/bin on PATH, CC and CXX, and the headers and
    # libraries of the CUDA wheels torch depends on: the unpacked toolkit
    # below has only the compiler and runtime.
    pinned_env.activate()
    cuda = Path.cwd() / "cuda"
    if (cuda / "bin").is_dir():
        os.environ["CUDA_HOME"] = str(cuda)
        paths = os.environ.get("PATH", "").split(os.pathsep)
        os.environ["PATH"] = os.pathsep.join([str(cuda / "bin")] + [p for p in paths if p != str(cuda / "bin")])


def build_native(package, call=subprocess.check_call):
    """Compile one native extension as upstream does, without build
    isolation, in this module's activated environment."""
    pinned_env.build_native(package, call, activate)


def measure(recipe, output=subprocess.check_output):
    """Versions read from the environment itself, and refused if they are
    not the pinned ones: result.json states what ran, not what was asked."""
    return pinned_env.measure(recipe, VERSION_PINS, PROBE, output)


def native_sources(recipe):
    return (
        f"git+https://github.com/NVlabs/nvdiffrast.git@{pin(recipe, 'nvdiffrast')}",
        f"git+https://github.com/JeffreyXiang/nvdiffrec.git@{pin(recipe, 'nvdiffrec')}",
        f"git+https://github.com/JeffreyXiang/CuMesh.git@{pin(recipe, 'cumesh')}",
        f"git+https://github.com/JeffreyXiang/FlexGEMM.git@{pin(recipe, 'flexgemm')}",
        "./trellis/o-voxel",
    )


def install(recipe, code="code", call=subprocess.check_call, output=subprocess.check_output,
            which=shutil.which, fetch=download, pack=None):
    """Build the whole environment and return what it turned out to be.
    The cheap refusals come first: pins, compiler, toolkit."""
    check_pins(recipe)
    os.environ.update(MAX_JOBS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    # Only interpreter provisioning needs the exact patch. Preserve the
    # recipe's major/minor wheel tags and the archive's original fingerprint.
    provision = recipe
    if pack and pack.restoring and "native_python" in recipe["params"]:
        patch = recipe["params"]["native_python"]
        if not re.fullmatch(r"3\.10\.[0-9]{1,3}", patch) or pinned_env.short(patch) != recipe["pins"]["python"]:
            raise ValueError("incompatible native Python patch")
        provision = dict(recipe, pins=dict(recipe["pins"], python=patch))
    uv = make_venv(provision, call, which)
    facts = {} if pack and pack.restoring else make_toolkit(recipe, output, fetch)
    facts["uv"] = said(output, [uv, "--version"])
    utils = f"git+https://github.com/EasternJournalist/utils3d.git@{pin(recipe, 'utils3d')}"
    packages = (
        "pillow", "imageio", "imageio-ffmpeg", "tqdm", "easydict", "opencv-python-headless",
        "trimesh", "matplotlib", "einops", f"transformers=={pin(recipe, 'transformers')}", "tensorboard",
        "pandas", "lpips", "zstandard", "kornia", "timm",
        # o-voxel declares unpinned Git sources for CuMesh and FlexGEMM.
        # The bundle supplies both. Resolve only its non-native dependencies here.
        *(["moderngl", "plyfile", "scipy"] if pack else [utils]),
    )
    if pack and pack.parallel:
        from trellis_pack import parallel_dependencies
        wheel = parallel_dependencies(recipe, uv, code, packages, call, fetch, pack.phase)
    else:
        pinned_env.install_torch(recipe, call)
        checkout("trellis", "https://github.com/microsoft/TRELLIS.2.git", pin(recipe, code), call)
        pip(*packages, options=("--only-binary=:all:",) if pack else (), call=call)
        wheel = pinned_env.install_flash_attn(recipe, call, fetch)
    facts["build"] = build_tools(output)
    if pack:
        facts["native_pack"] = pack.install((utils, *native_sources(recipe)), call, output)
    else:
        for package in native_sources(recipe):
            build_native(package, call)
    facts.update(measure(recipe, output))
    facts.update({"interpreter": str(interpreter()), **wheel})
    return {"environment": facts}
