"""Create a separate, disposable stock-image TRELLIS recipe under target/."""

import argparse
import configparser
import hashlib
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "target" / "trellis-native"


def generate(pin, root=ROOT):
    build = pin == "build"
    if not build and not re.fullmatch(r"[a-f0-9]{64}", pin):
        raise ValueError("expected build or a trusted SHA-256 digest")
    folder = root / pin
    folder.mkdir(parents=True, exist_ok=False)
    recipe = configparser.ConfigParser(interpolation=None)
    recipe.read(HERE / "recipe.ini", encoding="utf-8")
    settings = recipe["batch"]
    del settings["runpod_image"]
    settings["runpod_gpus"] = "NVIDIA GeForce RTX 4090"
    support = [s.strip() for s in settings["support"].split(",")] + ["trellis_pack.py"]
    for script in [settings["entry"], *support]:
        shutil.copyfile(HERE / script, folder / Path(script).name)
    settings["support"] = ", ".join(Path(script).name for script in support)
    recipe["pins"]["native_pack"] = pin
    if build:
        recipe["recipe"]["title"] = "TRELLIS.2 private native wheel build"
        del recipe["fetch"]
        settings.update(inputs="source.png", outputs="install-check.json, native-pack.zip", gated="")
        for key in ("many_takes", "many_product", "product"):
            del settings[key]
        recipe["params"].update(stop_after="install", session_pipeline="process")
        # Required by the batch input schema. This build never decodes it.
        (folder / "source.png").touch()
    with (folder / "recipe.ini").open("x", encoding="utf-8") as handle:
        recipe.write(handle)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin", help="build or the trusted SHA-256 of a private bundle")
    parser.add_argument("--pack", type=Path, help="native-pack.zip collected from a trusted build")
    args = parser.parse_args()
    if args.pin == "build":
        if args.pack:
            parser.error("build takes no archive")
    elif (not args.pack or args.pack.name != "native-pack.zip" or args.pack.is_symlink()
          or not args.pack.is_file() or not 0 < args.pack.stat().st_size <= 2 * 1024**3):
        parser.error("restore requires a local native-pack.zip up to 2 GiB")
    folder = generate(args.pin)
    if args.pack:
        target = folder / "native-pack.zip"
        digest = hashlib.sha256()
        with args.pack.open("rb") as src, target.open("xb") as dst:
            while chunk := src.read(1024 * 1024):
                digest.update(chunk)
                dst.write(chunk)
        if digest.hexdigest() != args.pin:
            target.unlink()
            parser.error("wrong pack SHA-256")
    print(folder / "recipe.ini")


if __name__ == "__main__":
    main()
