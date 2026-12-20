"""Create a separate, disposable stock-image TRELLIS recipe under target/."""

import argparse
import configparser
import hashlib
import json
import zipfile
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "target" / "trellis-native"


def host_pins(pack, wanted, pins):
    """BATCH-048. Only parse a trusted digest. No member is extracted."""
    if (not re.fullmatch("[a-f0-9]{64}", wanted) or not pack or pack.name != "native-pack.zip"
            or pack.is_symlink() or not pack.is_file() or not 0 < pack.stat().st_size <= 2 * 1024**3):
        raise ValueError("expected native-pack.zip and digest")
    digest = hashlib.sha256()
    with pack.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
        if digest.hexdigest() != wanted:
            raise ValueError("native pack digest mismatch")
        try:
            with zipfile.ZipFile(stream) as archive:
                manifest = archive.getinfo("manifest.json")
                if (archive.namelist().count("manifest.json") != 1 or manifest.file_size > 16384
                        or manifest.compress_type != zipfile.ZIP_STORED):
                    raise ValueError("invalid native manifest")
                fp = json.loads(archive.read(manifest))["fingerprint"]
                t = fp["target"]
                if (fp["version"] != 1 or fp["pins_sha256"] != hashlib.sha256(
                        json.dumps(dict(pins), sort_keys=True).encode()).hexdigest()
                        or t["gpu"] != "NVIDIA GeForce RTX 4090" or t["cc"] != [8, 9]
                        or t["abi"] != "cpython-310-x86_64-linux-gnu" or t["platform"] != "linux-x86_64"
                        or t["libc"][0] != "glibc" or not re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}", t["libc"][1])
                        or not re.fullmatch(r"[0-9]{3}\.[0-9]{1,4}(?:\.[0-9]{1,4})?", t["driver"])
                        or not re.fullmatch(r"3\.10\.[0-9]{1,3}", t["python"])
                        or t["cuda"] != pins["cuda"] or t["cxx11"] is not False
                        or t["torch"] != pins["torch"] + "+cu" + pins["cuda"].replace(".", "")):
                    raise ValueError("native target or recipe pins differ")
                return dict(native_python=t["python"], native_driver=t["driver"], native_glibc=t["libc"][1])
        except (zipfile.BadZipFile, KeyError, TypeError, IndexError) as error:
            raise ValueError("invalid native manifest") from error


ADA = ("NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation")


def generate(pin, root=ROOT, parallel=False, pack=None, qualify_cuda124=False, ada=None):
    if ada is not None:
        if not qualify_cuda124 or ada not in ADA:
            raise ValueError("Ada restore needs a supported card and CUDA qualification")
        root = root / ada.replace(" ", "-")
    build = pin == "build"
    if not build and not re.fullmatch(r"[a-f0-9]{64}", pin):
        raise ValueError("expected build or a trusted SHA-256 digest")
    if parallel and build:
        raise ValueError("parallel is only for restore")
    if qualify_cuda124:
        if build:
            raise ValueError("driver qualification requires a restore")
        root = root / "cuda124"
    folder = root / "parallel" / pin if parallel else root / pin
    recipe = configparser.ConfigParser(interpolation=None)
    recipe.read(HERE / "recipe.ini", encoding="utf-8")
    if not build:
        recipe["params"].update(host_pins(pack, pin, recipe["pins"]))
    elif pack:
        raise ValueError("build takes no archive")
    folder.mkdir(parents=True, exist_ok=False)
    settings = recipe["batch"]
    del settings["runpod_image"]
    settings["runpod_gpus"] = ada or "NVIDIA GeForce RTX 4090"
    if ada:
        recipe["params"]["native_gpu"] = ada
    support = [s.strip() for s in settings["support"].split(",")] + ["trellis_pack.py"]
    if qualify_cuda124:
        support.append("native_driver.py")
        recipe["params"]["native_driver_policy"] = "cuda124"
    for script in [settings["entry"], *support]:
        shutil.copyfile(HERE / script, folder / Path(script).name)
    settings["support"] = ", ".join(Path(script).name for script in support)
    recipe["pins"]["native_pack"] = pin
    if parallel:
        recipe["params"]["native_install"] = "parallel"
    if build:
        recipe["recipe"]["title"] = "TRELLIS.2 private native wheel build"
        del recipe["fetch"]
        settings.update(inputs="source.png", outputs="install-check.json, native-pack.zip", gated="")
        for key in ("many_takes", "many_product", "product"):
            del settings[key]
        recipe["params"].update(stop_after="install", session_pipeline="process")
        # Required by the batch input schema. This build never decodes it.
        (folder / "source.png").touch()
    if pack:
        shutil.copyfile(pack, folder / "native-pack.zip")
    with (folder / "recipe.ini").open("x", encoding="utf-8") as handle:
        recipe.write(handle)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin", help="build or the trusted SHA-256 of a private bundle")
    parser.add_argument("--pack", type=Path, help="native-pack.zip collected from a trusted build")
    parser.add_argument("--parallel", action="store_true", help="overlap checkout and binary downloads on restore")
    parser.add_argument("--qualify-cuda124", action="store_true", help="evaluate another CUDA 12.4-capable driver")
    parser.add_argument("--ada", choices=ADA, help="evaluate the trusted 4090 archive on this exact Ada GPU")
    args = parser.parse_args()
    try:
        folder = generate(args.pin, parallel=args.parallel, pack=args.pack, qualify_cuda124=args.qualify_cuda124, ada=args.ada)
    except ValueError as error:
        parser.error(str(error))
    print(folder / "recipe.ini")


if __name__ == "__main__":
    main()
