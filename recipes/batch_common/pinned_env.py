"""A recipe's own Python environment, kept apart from the runtime's.

A Colab image moves on: the first real run found Python 3.13, torch 2.14
and CUDA toolkit 13, for which flash-attn has no wheel and does not
build. A recipe whose upstream documents an older Python and torch makes
exactly that instead, in the run's own folder on the local disk:

    env/       a virtual environment on a standalone CPython, made by uv
    python/    that CPython, downloaded by uv
    wheels/    the prebuilt flash-attn wheel, for a recipe that pins one;
               flash-attn is never compiled

Which Python, torch, torchvision, CUDA and wheel is the recipe's to say,
as pins in recipe.ini. This file holds what does not depend on the model;
trellis_env.py adds the CUDA toolkit and native extensions TRELLIS.2
needs, and retopo.py the mesh-retopology models' requirements.

Standard library only, like stages.py. modelpnt copies this file next to
the entry script of a recipe that names it under `support`.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

import stages

ENV = "env"
# These run before the environment exists, on the runtime's own Python.
LAUNCHER_STAGES = ("gpu", "install")
# These read a finished GLB. A runtime that restored one has no
# environment, and they then say what they could not import.
READING_STAGES = ("validate", "preview")

PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
VERSION = re.compile(r"[0-9]+(\.[0-9]+){1,2}")
URL = re.compile(r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/+-]{1,300}")
DIGEST = re.compile(r"[0-9a-f]{64}")

# What every such environment pins, and what one with flash-attn adds.
BASE_PINS = ("python", "torch", "torchvision", "cuda")
FLASH_PIN = "flash_attn"
WHEEL_PIN = "flash_attn_wheel"
WHEEL_DIGEST = "flash_attn_wheel_sha256"
# What native code is built with: without build isolation pip brings no
# build requirement of its own, so these are the environment's.
BUILD_PINS = ("setuptools", "wheel")
CONSTRAINTS = "env-constraints.txt"

BUILD_PROBE = (
    "import json, setuptools, sysconfig, wheel; "
    "print(json.dumps({'setuptools': setuptools.__version__, 'wheel': wheel.__version__, "
    "'CC': sysconfig.get_config_var('CC'), 'CXX': sysconfig.get_config_var('CXX'), "
    "'include': sysconfig.get_paths()['include']}))"
)


def interpreter(work=None):
    return Path(work or Path.cwd()) / ENV / "bin" / "python"


def python_for(stage):
    """The interpreter a stage's child process runs on."""
    if stage in LAUNCHER_STAGES:
        return sys.executable
    if stage in READING_STAGES and not interpreter().exists():
        return sys.executable
    return str(interpreter())


def pin(recipe, name, pattern=PLAIN):
    """A pin from the recipe, refused unless it is the plain value it
    should be: it goes into a command line."""
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not pattern.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def digest_pin(recipe, name):
    """A SHA-256 pin, or None while the recipe still says nobody has
    observed it. Anything else is a mistake, not a pin."""
    value = recipe["pins"].get(name, "")
    if value.startswith(stages.UNVERIFIED):
        return None
    if not DIGEST.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is a SHA-256 or begins with {stages.UNVERIFIED}")
    return value


def short(version):
    return ".".join(version.split(".")[:2])


def wheel_name(recipe, name):
    """The file a URL pin names."""
    return urllib.parse.unquote(pin(recipe, name, URL).rsplit("/", 1)[1])


def flash_wheels(recipe):
    """The names the official flash-attn wheel for the pinned Python,
    torch and CUDA can have. Releases from 2.7 name the CUDA major alone
    (cu12); earlier ones name the minor too (cu118)."""
    cuda = pin(recipe, "cuda", VERSION)
    tag = "cp" + pin(recipe, "python", VERSION).replace(".", "")
    return tuple(
        f"flash_attn-{pin(recipe, FLASH_PIN, VERSION)}+cu{build}torch{short(pin(recipe, 'torch', VERSION))}"
        f"cxx11abiFALSE-{tag}-{tag}-linux_x86_64.whl"
        for build in (cuda.split(".")[0], cuda.replace(".", ""))
    )


def check_base(recipe, flash_attn=True):
    """The pins the environment is built from are there and agree with
    each other: the index is the pinned CUDA's, and the wheel is the one
    built for this Python, torch and CUDA."""
    for name in BASE_PINS + BUILD_PINS:
        pin(recipe, name, VERSION)
    cuda = pin(recipe, "cuda", VERSION)
    if not pin(recipe, "torch_index", URL).endswith("/cu" + cuda.replace(".", "")):
        raise ValueError(f"recipe pin `torch_index` is not the CUDA {cuda} index")
    if not flash_attn:
        return
    digest_pin(recipe, WHEEL_DIGEST)
    wanted = flash_wheels(recipe)
    if wheel_name(recipe, WHEEL_PIN) not in wanted:
        raise ValueError(
            f"recipe pin `{WHEEL_PIN}` is not {wanted[0]}, the wheel for the pinned Python, torch and CUDA")


def download(url, target):
    partial = Path(str(target) + ".part")
    with urllib.request.urlopen(url) as source, partial.open("wb") as sink:
        shutil.copyfileobj(source, sink)
    os.replace(partial, target)


def fetch_pinned(recipe, name, folder, fetch=download):
    """Download the file a URL pin names and check it against its SHA-256
    pin. Returns (path, observed SHA-256, whether the recipe pinned it)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / wheel_name(recipe, name)
    wanted = digest_pin(recipe, name + "_sha256")
    fetch(pin(recipe, name, URL), target)
    found = stages.sha256(target)
    if wanted and found != wanted:
        target.unlink()
        raise ValueError(f"wrong SHA-256 for {target.name}: the recipe pins {wanted}, the download is {found}")
    return target, found, bool(wanted)


def find_uv(call=subprocess.check_call, which=shutil.which):
    """uv, which downloads a standalone CPython. The runtime's own if it
    has one; otherwise installed into this run's folder, not the image."""
    found = which("uv")
    if found:
        return found
    target = Path.cwd() / "uv-tool"
    call([sys.executable, "-m", "pip", "install", "--no-input", "--target", str(target), "uv"])
    return str(target / "bin" / "uv")


def activate():
    """The environment as an activated one, for every stage's process and
    for every build: upstreams build and run inside an activated
    environment."""
    env = Path.cwd() / ENV
    if not (env / "bin").is_dir():
        return
    # A build looks for `ninja` and `python` on PATH, not beside the
    # interpreter.
    os.environ["VIRTUAL_ENV"] = str(env)
    paths = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([str(env / "bin")] + [p for p in paths if p != str(env / "bin")])
    # A standalone CPython may name a compiler the image does not have.
    os.environ.setdefault("CC", "gcc")
    os.environ.setdefault("CXX", "g++")
    # torch's own headers include cusparse.h, cublas and the rest. The CUDA
    # wheels torch depends on ship those headers and libraries (measured:
    # a live build stopped at `cusparse.h: No such file`).
    wheels = sorted(env.glob("lib/python*/site-packages/nvidia/*"))
    _prepend("CPATH", [w / "include" for w in wheels])
    _prepend("LIBRARY_PATH", [w / "lib" for w in wheels])
    _prepend("LIBRARY_PATH", [_link_names(env, wheels)])


def _link_names(env, wheels):
    """A folder of unversioned names for the CUDA wheels' libraries.

    The wheels ship `libnvrtc.so.12` and no `libnvrtc.so`, so a build that
    links with `-lnvrtc` finds nothing unless the image has its own CUDA
    toolkit (measured: `ld: cannot find -lnvrtc` on a RunPod image)."""
    folder = env / "cuda-link-names"
    folder.mkdir(exist_ok=True)
    for wheel in wheels:
        for lib in sorted((wheel / "lib").glob("lib*.so.*")):
            name = folder / (lib.name.split(".so.")[0] + ".so")
            if not name.exists() and not name.is_symlink():
                try:
                    name.symlink_to(lib)
                except OSError:
                    pass
    return folder


def _prepend(name, folders):
    """Put the folders that exist at the front of a search-path variable."""
    have = [p for p in os.environ.get(name, "").split(os.pathsep) if p]
    new = [str(f) for f in folders if f.is_dir() and str(f) not in have]
    if new or have:
        os.environ[name] = os.pathsep.join(new + have)


def make_venv(recipe, call=subprocess.check_call, which=shutil.which, activate=activate, held=()):
    """The environment, empty but for its pinned build tools, and the
    constraints file that holds torch, torchvision, the build tools and
    whatever else `held` names for every install that follows."""
    work = Path.cwd()
    uv = find_uv(call, which)
    # The CPython is uv's own download, in this run's folder: a system
    # Python of the same version may have no headers to build against.
    os.environ.update(UV_PYTHON_INSTALL_DIR=str(work / "python"), UV_PYTHON_PREFERENCE="only-managed")
    shutil.rmtree(work / ENV, ignore_errors=True)
    call([uv, "venv", "--seed", "--python", pin(recipe, "python", VERSION), str(work / ENV)])
    pinned = [f"{name}=={pin(recipe, name, VERSION)}" for name in ("torch", "torchvision") + BUILD_PINS]
    (work / CONSTRAINTS).write_text("\n".join([*pinned, *held]) + "\n")
    activate()
    # uv seeds whatever setuptools is newest that day. The build tools are
    # pinned instead, with ninja, which torch's extension builder runs.
    pip(*pinned[2:], "ninja", call=call)
    return uv


def pip(*packages, options=(), call=subprocess.check_call):
    """Install into the environment. torch, torchvision and the build
    tools are held at their pins, so a dependency cannot quietly replace
    them."""
    words = [str(interpreter()), "-m", "pip", "install", "--no-input"]
    constraints = Path.cwd() / CONSTRAINTS
    if constraints.is_file():
        words += ["-c", str(constraints)]
    call([*words, *options, *packages])


def install_torch(recipe, call=subprocess.check_call):
    """torch and torchvision from the pinned index."""
    torch = [f"torch=={pin(recipe, 'torch', VERSION)}", f"torchvision=={pin(recipe, 'torchvision', VERSION)}"]
    pip(*torch, options=["--index-url", pin(recipe, "torch_index", URL)], call=call)


def install_flash_attn(recipe, call=subprocess.check_call, fetch=download):
    """The prebuilt wheel, by file: its dependencies are already there, and
    --no-deps leaves pip nothing to resolve, build or replace. Returns the
    facts about the file that was installed."""
    wheel, digest, pinned = fetch_pinned(recipe, WHEEL_PIN, Path.cwd() / "wheels", fetch)
    if not pinned:
        print(f"{WHEEL_DIGEST} observed: {digest} (pin it in recipe.ini after this run succeeds)", flush=True)
    pip(str(wheel), options=["--no-deps"], call=call)
    return {WHEEL_DIGEST: digest, WHEEL_DIGEST + "_pinned": pinned}


def build_tools(output=subprocess.check_output):
    """What native code is about to be built with, in the log before the
    first build starts and in result.json afterwards."""
    found = {"ninja": said(output, ["ninja", "--version"])}
    probe = said(output, [str(interpreter()), "-c", BUILD_PROBE])
    try:
        found.update(json.loads(probe.rsplit("; ", 1)[-1]))
    except ValueError:
        found["python"] = probe
    print("native extensions build with:", json.dumps(found, sort_keys=True), flush=True)
    return found


def build_native(package, call=subprocess.check_call, activate=activate, options=("--no-build-isolation",)):
    """Compile native code as upstream does. -v makes pip pass the
    compiler's own output through as it happens: without it a failed build
    can say nothing at all. `package` is one requirement, or the words
    that name several (`-r`, a file)."""
    # Again, now that torch's CUDA wheels are installed: their header and
    # library folders did not exist when the environment was first made.
    activate()
    words = [package] if isinstance(package, str) else list(package)
    try:
        pip(*words, options=["-v", *options], call=call)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"the native extension {' '.join(words)} did not build (pip exit {error.returncode}): "
            "the compiler's output is above this line in run.log"
        ) from None


def said(output, command):
    """A tool's own words for its version on one line, or why there are none."""
    try:
        text = output(command, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as error:
        return f"not available ({type(error).__name__})"
    return "; ".join(line.strip() for line in text.decode(errors="replace").splitlines() if line.strip()) or "no output"


def checkout(folder, url, revision, call=subprocess.check_call):
    """Upstream's code at one commit, with its submodules."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("code is checked out at one full commit")
    if not Path(folder, ".git").is_dir():
        call(["git", "init", str(folder)])
    git = ["git", "-C", str(folder)]
    call(git + ["fetch", "--depth=1", url, revision])
    call(git + ["checkout", "--detach", revision])
    call(git + ["submodule", "update", "--init", "--recursive"])


def probe(modules):
    """A one-line program that prints the versions of what is installed:
    Python, torch, the CUDA torch was built for, and each of `modules`."""
    names = ", ".join(("platform", "torch", *modules))
    fields = "".join(f", '{name}': {name}.__version__" for name in modules)
    return (
        f"import json, {names}; "
        "print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, "
        f"'cuda': torch.version.cuda{fields}}}))"
    )


def measure(recipe, pinned, program, output=subprocess.check_output):
    """Versions read from the environment itself, and refused if those in
    `pinned` are not the recipe's: result.json states what ran, not what
    was asked."""
    lines = output([str(interpreter()), "-c", program]).decode().strip().splitlines()
    found = json.loads(lines[-1])
    wanted = {name: pin(recipe, name, VERSION) for name in pinned}
    wrong = [
        f"{name} {found[name]} (pinned {wanted[name]})" for name in pinned
        if not (found[name].split("+")[0] + ".").startswith(wanted[name] + ".")
    ]
    if wrong:
        raise RuntimeError(f"the environment is not the pinned one: {', '.join(wrong)}")
    return found
