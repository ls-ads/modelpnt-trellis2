"""Materialize only approved source files from a local modelpnt Git commit."""

import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
RECIPE = "recipes/trellis2-512/"
ENTRY = RECIPE + "recipe.ini"
BASE = ("LICENSE", ENTRY, RECIPE + "run.py",
        *("recipes/batch_common/" + name + ".py" for name in
          ("stages", "pinned_env", "trellis_env", "many", "prebuilt", "mesh_pieces")))
OPTIONAL = (RECIPE + "native_recipe.py", RECIPE + "trellis_pack.py", RECIPE + "native_driver.py")
VERSION = "1.2.0"


def emit(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def checksums(files):
    return "".join(f"{hashlib.sha256(files[path]).hexdigest()}  {path}\n"
                   for path in sorted(files)).encode()


def assemble(source, commit, native):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a full commit ID")
    names = BASE + (OPTIONAL if native else ())
    files = {}
    for path in names:
        files[path] = subprocess.run(
            ["git", "-C", str(source), "show", f"{commit}:{path}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    recipe = configparser.ConfigParser(interpolation=None)
    recipe.read_string(files[ENTRY].decode())
    package = {
        "schema": 1, "name": "trellis2", "version": VERSION if native else "1.0.0",
        "source": {"repository": "https://github.com/ls-ads/modelpnt", "commit": commit},
        "variants": {"512": ENTRY},
        "native_build_tools": native,
        "policy": {"hosted_execution": False, "commercial": False,
                   "usage": "research-or-evaluation", "source_license": "GPL-3.0-only"},
        "checkpoint": dict(recipe["recipe"]),
        "runtime": {k: recipe["pins"][k] for k in ["python", "torch", "cuda"]},
        "hardware": {"min_vram_gb": recipe.getint("batch", "min_vram_gb"),
                     "max_cuda_capability": recipe["batch"]["max_cuda_capability"]},
    }
    if native:
        package["native_restore"] = {
            "status": "experimental", "default_driver_policy": "exact",
            "optional_driver_policy": "cuda124", "optional_installer": "parallel",
            "cross_driver_inference_verified": False,
        }
    files["modelpnt.json"] = emit(package)
    files["registry.json"] = emit({
        "name": recipe["recipe"]["name"], "title": "TRELLIS.2 512",
        "version": package["version"], "inputs": ["source.png"], "outputs": ["candidate.glb"],
        "description": "Image to textured mesh. Evaluation only. Execution disabled.",
        "license": "MIT + restricted dependencies", "restricted": True,
    })
    files["SHA256SUMS"] = checksums(files)
    return files


def save(files):
    for path in OPTIONAL:
        if path not in files and (ROOT / path).exists():
            raise ValueError("Review optional native tools before reverting the source snapshot")
    for name, data in files.items():
        path = ROOT / name
        if any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(ROOT)):
            raise ValueError("Unexpected symbolic link")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def bundle(source, commit, destination):
    """Build from an exact public source allowlist with fixed ZIP metadata."""
    files = assemble(source, commit, native=True)
    for name, data in files.items():
        path = ROOT / name
        if path.resolve() != path or path.read_bytes() != data:
            raise ValueError(f"Source mismatch in {name}")
    for name in ("README.md", "refresh.py", "test_package.py"):
        path = ROOT / name
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link")
        files[name] = path.read_bytes()
    destination = Path(destination)
    with destination.open("xb") as stream, zipfile.ZipFile(stream, "w") as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local modelpnt checkout")
    parser.add_argument("commit", help="Full reviewed Git commit")
    parser.add_argument("--native", action="store_true", help="Include private wheel build scripts only")
    parser.add_argument("--check", action="store_true", help="Compare without modifying any files")
    parser.add_argument("--bundle", type=Path, help="Verify and build a new source-only zip, requires --native")
    args = parser.parse_args()
    if args.bundle:
        if not args.native or args.check:
            parser.error("use --native --bundle FILE separately from --check")
        print(bundle(args.source, args.commit, args.bundle), args.bundle.name)
        raise SystemExit(0)
    snapshot = assemble(args.source, args.commit, args.native)
    if args.check:
        for name, content in snapshot.items():
            if (ROOT / name).read_bytes() != content:
                raise SystemExit(f"Source mismatch in {name}")
    else:
        save(snapshot)
