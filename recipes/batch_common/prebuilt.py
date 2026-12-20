"""An environment that came with the machine's image instead of being
built by the run.

A recipe may state a prebuilt image (`[batch] runpod_image`, pinned by
digest). Its image/Dockerfile runs the recipe's own install stage while the
image is built, in the folder a run on that image works in, and leaves a
marker there saying what it was built from:

    .modelpnt-prebuilt.json   the recipe's name, the stage, every pin the
                              stage is finished for (the upstream code commit
                              and the environment's versions among them), the
                              facts the stage reported, this repository's
                              commit it was built from and a digest of each
                              script the build ran

A run on such an image compares that marker with the recipe as it is now.
Only when the name and every pin agree, the stage's products are there and
the environment passes the recipe's own check is the stage recorded as
finished without running. Anything else and the stage builds as it does on
any image, and result.json says why. A run that was not told of a prebuilt
image never looks for a marker.

The scripts are compared too, but only to be reported: a run whose copy of
an install script differs from the one the image was built with still uses
the image, and result.json names the scripts under `scripts_differ`. The
shared scripts change for other recipes' sake far more often than the
environment they build does, and each false refusal would cost a whole
install on every run until the image is rebuilt; the pins are what decide.

No weights are ever in an image: the stages that fetch and check them run
as they always do.

Standard library only, like stages.py. modelpnt copies this file next to
the entry script of a recipe that names it under `support`. It is also the
program an image build runs:

    python3 prebuilt.py build RECIPE.INI    build in the current folder
    python3 prebuilt.py labels RECIPE.INI   print the image's labels, one
                                            `name=value` a line: the recipe,
                                            its code commit and the key of
                                            the pins a marker would hold
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

import stages

MARKER = ".modelpnt-prebuilt.json"
# The job's word for the image its Pod was created from, when the recipe
# stated one. Absent on Colab and on the base image.
JOB_KEY = "prebuilt_image"
# What the build machine was told that a Pod is not, kept in the marker so
# the difference from an install on a Pod is on record.
BUILD_SETTINGS = ("TORCH_CUDA_ARCH_LIST", "FORCE_CUDA", "LIBRARY_PATH", "MAX_JOBS")
# The repository commit an image was built from, as its build was told it.
SOURCE_COMMIT = "MODELPNT_SOURCE_COMMIT"


def pins_key(pins):
    """One word for a set of pins: what labels an image and names a marker."""
    return hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()


def script_digests(folders, names):
    """SHA-256 of each named script, by file name, from the first of
    `folders` that has it: what a build ran, or what a run was given."""
    found = {}
    for name in names:
        for folder in folders:
            path = Path(folder) / name
            if path.is_file():
                found[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                break
    return found


def write_marker(work, recipe, stage, pins, info, scripts=None, clock=time.time):
    marker = {
        "recipe": recipe, "stage": stage, "pins": pins, "pins_key": pins_key(pins), "info": info,
        "built_unix": clock(), "source_commit": os.environ.get(SOURCE_COMMIT, ""), "scripts": scripts or {},
        "build_settings": {name: os.environ[name] for name in BUILD_SETTINGS if name in os.environ},
    }
    stages.write_json(Path(work) / MARKER, marker)
    return marker


def mismatch(marker, recipe, stage, pins, local):
    """Why the image's environment is not this recipe's, in one line, or
    None when it is. Pins are named, never printed: the marker and the
    recipe are both on record for whoever wants the values."""
    if not isinstance(marker, dict):
        return f"the image has no {MARKER} in the work folder"
    if marker.get("recipe") != recipe or marker.get("stage") != stage:
        found = f"{marker.get('recipe')!s:.60} {marker.get('stage')!s:.20}"
        return f"the image's marker is for {found}, not {recipe} {stage}"
    built = marker.get("pins")
    if not isinstance(built, dict) or not isinstance(marker.get("info"), dict):
        return "the image's marker is incomplete"
    differ = sorted(name for name in set(built) | set(pins) if built.get(name) != pins.get(name))
    if differ:
        return f"the image was built from other pins: {', '.join(differ)[:300]}"
    missing = [Path(p).name for p in local if not Path(p).exists()]
    if missing:
        return f"the image's work folder lacks {', '.join(missing)}"
    return None


def adopt(run, stage, key, pins, local, verify):
    """For a run on a prebuilt image: record `stage` as finished when the
    image's environment is shown to be the recipe's, and say what was
    found. Returns None for a run that was told of no such image, which
    then behaves exactly as it always has.

    `verify()` is the recipe's own check of a built environment and raises
    when it is not the pinned one: a marker is a claim, and this is the
    look at what is really installed."""
    reference = run.job.get(JOB_KEY)
    if not reference:
        return None
    report = {"reference": reference, "install_skipped": False}
    started = run.clock()
    marker = stages.read_json(run.work / MARKER)
    why = mismatch(marker, run.recipe["name"], stage, pins, local)
    if not why:
        try:
            verify()
        except Exception as error:  # whatever the check trips on, the answer is to build
            why = f"the image's environment did not pass its check: {type(error).__name__}: {str(error)[:200]}"
    if why:
        report["fallback"] = why
        print(f"prebuilt image not used, {stage} runs as usual: {why}", flush=True)
        return report
    run.adopt(stage, key, local, marker["info"], round(run.clock() - started, 3))
    report.update(install_skipped=True, pins_key=marker.get("pins_key", ""), built_unix=marker.get("built_unix"),
                  source_commit=marker.get("source_commit", ""))
    built = marker.get("scripts") if isinstance(marker.get("scripts"), dict) else {}
    # The run's own copies sit beside this file: modelpnt puts every
    # support file next to the entry script.
    given = script_digests([Path(__file__).resolve().parent], sorted(built))
    differ = sorted(name for name in built if given.get(name) != built[name])
    if differ:
        report["scripts_differ"] = differ
        print(f"prebuilt image used, though built with other copies of: {', '.join(differ)}", flush=True)
    return report


def note(run, stage, report):
    """Put what `adopt` found beside the stage in result.json."""
    if report and stage in run.stages:
        run.stages[stage]["image"] = report


def result_fact(run, stage):
    """`image` for the top of result.json, or nothing for a run that was
    not on a prebuilt image or never reached the stage."""
    report = run.stages.get(stage, {}).get("image")
    return {"image": report} if report else {}


def read_recipe(path):
    """recipe.ini as the image build needs it: name, checkpoint, revision,
    pins and params. Read line by line the way modelpnt reads it (`;` and
    `#` start a comment line, a value runs to the end of its line), so the
    pins a build marks are the pins a run is later given."""
    sections, current = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line[0] in ";#":
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1].strip(), {})
            continue
        name, found, value = line.partition("=")
        if not found:
            raise ValueError(f"{path}: `{line[:40]}` is not `key = value`")
        current[name.strip()] = value.strip()
    head, batch = sections["recipe"], sections["batch"]
    listed = lambda text: [word.strip() for word in text.split(",") if word.strip()]  # noqa: E731
    return {
        "name": head["name"], "checkpoint": head["checkpoint"], "revision": head["revision"],
        "entry": batch["entry"], "support": listed(batch.get("support", "")),
        "pins": sections.get("pins", {}), "params": sections.get("params", {}),
    }


def entry_module(path, recipe):
    """The recipe's entry script, imported from where the recipe file is,
    with its support files' folders on the path as a run has them."""
    folder = Path(path).resolve().parent
    folders = [folder] + [(folder / name).resolve().parent for name in recipe["support"]]
    sys.path[:0] = list(dict.fromkeys(str(f) for f in folders))
    return importlib.import_module(Path(recipe["entry"]).stem)


def build(path, stage="install"):
    """Run the recipe's own stage body in the current folder and mark what
    it built. The entry script states what the stage is finished for
    (`revisions`) and does the work (`BODIES`), so nothing here knows a pin."""
    recipe = read_recipe(path)
    module = entry_module(path, recipe)
    folder = Path(path).resolve().parent
    names = [Path(recipe["entry"]).name] + [Path(name).name for name in recipe["support"]]
    scripts = script_digests([folder] + [(folder / name).resolve().parent for name in recipe["support"]], names)
    info = module.BODIES[stage](types.SimpleNamespace(recipe=recipe), None)
    return write_marker(Path.cwd(), recipe["name"], stage, module.revisions(recipe), info, scripts)


def labels(path, stage="install"):
    """What an image of this recipe is labelled with, so a registry's page
    says what a marker inside the image would."""
    recipe = read_recipe(path)
    pins = entry_module(path, recipe).revisions(recipe)
    return {"modelpnt.recipe": recipe["name"], "modelpnt.prebuilt.stage": stage,
            "modelpnt.code": pins.get("code", ""), "modelpnt.prebuilt.pins_key": pins_key(pins)}


def main(argv):
    if len(argv) != 2 or argv[0] not in ("build", "labels"):
        print(__doc__.split("program an image build runs:")[1].strip(), file=sys.stderr)
        return 2
    if argv[0] == "labels":
        print("\n".join(f"{name}={value}" for name, value in labels(argv[1]).items()))
        return 0
    marker = build(argv[1])
    print(json.dumps({"marker": MARKER, "recipe": marker["recipe"], "pins_key": marker["pins_key"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
