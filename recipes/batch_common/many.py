"""Many items in one run, for a recipe that otherwise takes one.

A run pays for its machine, its install and its weights before the first
result. A recipe with a many-items form takes one archive of named files
in place of its single input, works through them on the same machine and
writes one archive of the products, which the next recipe's many-items
form takes in turn:

    inputs/items.tar          fox.png, owl.png, ...
    out/items/fox/            the files a single run would write for fox,
                              with their own result.json
    out/meshes.tar            fox.glb, owl.glb, ... and items.json
    out/result.json           every item's state, time and peak memory

The recipe names both archives (`many_takes`, `many_product`); which form
a run is follows from which input is staged, and the launcher refuses a
prefix that holds both. An item is its file's name without the suffix:
letters, digits, `.`, `_` and `-`, so it can be a folder of the outputs.

One item failing does not stop the next. An item that could not finish
before the run's hard stop is not started and says so. Each finished item
is a stage of its own, uploaded when it ends and skipped by a later run of
the same prefix.

Standard library only, like stages.py. modelpnt copies this file next to
the entry script of a recipe that names it under `support`.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time
import traceback

import stages

# An item's name is a folder of the outputs and a member of an archive.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MOST_ITEMS = 64
MOST_ITEM_BYTES = 256 * 2**20
ITEMS = "items"
# The archive's own list of what it holds and what is missing from it.
MANIFEST = "items.json"
FINISHED, FAILED, NOT_STARTED, NOT_SUPPLIED = "finished", "failed", "not started", "not supplied"
# Kept back from the hard stop for packing the products and the result.
MARGIN_S = 90
# How much longer than the slowest item so far the next is allowed to be.
HEADROOM = 1.25


def suffix(file):
    return Path(file).suffix


class Form:
    """A recipe's many-items form, as its recipe.ini states it."""

    def __init__(self, described):
        takes, product = described["takes"], described["product"]
        # The archive staged in place of the single input, and that input.
        self.archive, self.single = takes["file"], takes["replaces"]
        # The archive written beside the items, and what it holds of each.
        self.product_archive, self.product = product["file"], product["of"]
        for name in (self.archive, self.single, self.product_archive, self.product):
            if not NAME.fullmatch(name):
                raise ValueError("the recipe's many-items form names plain files")

    def staged(self, inputs):
        return (Path(inputs) / self.archive).is_file()

    def unpack(self, inputs, folder):
        """The archive's items as [(name, path)], in name order, unpacked
        into `folder`, and what the archive says is missing from it."""
        return unpack(Path(inputs) / self.archive, folder, suffix(self.single))

    def pack(self, run, entries):
        """The finished items' products as one archive, each under its
        item's name, with a list of every item and its state. None when
        nothing finished: an empty archive would read as a product."""
        done = sorted(entry["name"] for entry in entries if entry["state"] == FINISHED)
        if not done:
            return None
        target = run.path(self.product_archive)
        listed = [{"name": entry["name"], "state": entry["state"]} for entry in entries]
        manifest = json.dumps({"recipe": run.recipe["name"], "items": listed}, sort_keys=True).encode()
        with tarfile.open(target, "w") as archive:
            archive.addfile(plain(MANIFEST, len(manifest)), io.BytesIO(manifest))
            for name in done:
                source = run.out / ITEMS / name / self.product
                with source.open("rb") as data:
                    archive.addfile(plain(name + suffix(self.product), source.stat().st_size), data)
        return target.name


def form(recipe):
    """The recipe's many-items form, or None for a recipe with one form."""
    described = recipe.get("many")
    return Form(described) if described else None


def plain(name, size):
    """An archive member with nothing of this machine in it."""
    member = tarfile.TarInfo(name)
    member.size, member.mode = size, 0o644
    return member


def read_manifest(data, present):
    """The items an earlier step did not finish, from its archive's own
    list, as entries for this run's result. Anything else is refused."""
    try:
        listed = json.loads(data.decode("utf-8"))["items"]
        missing = [(item["name"], item["state"]) for item in listed if item["name"] not in present]
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"{MANIFEST} in the archive is not a list of items") from None
    if len(missing) > MOST_ITEMS or not all(
            isinstance(name, str) and NAME.fullmatch(name) and isinstance(state, str) for name, state in missing):
        raise ValueError(f"{MANIFEST} in the archive is not a list of items")
    return [{"name": name, "state": NOT_SUPPLIED,
             "reason": f"the step before did not finish it ({state if state in (FAILED, NOT_STARTED) else 'unknown'})"}
            for name, state in sorted(missing)]


def unpack(archive, folder, ending):
    """Unpack an archive of `NAME<ending>` files. Only plain files at the
    top of the archive are accepted, each named as an item may be, so
    nothing is written outside `folder` and nothing is guessed."""
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    found, manifest = {}, None
    try:
        source = tarfile.open(archive)
    except tarfile.TarError:
        raise ValueError(f"{Path(archive).name} is not a tar archive") from None
    with source:
        for member in source:
            # `tar -cf x.tar .` writes every name with a leading "./".
            name = member.name.removeprefix("./")
            if member.isdir() and name in ("", "."):
                continue
            stem = name.removesuffix(ending)
            item = name.endswith(ending) and NAME.fullmatch(stem)
            if not member.isfile() or not (item or name == MANIFEST):
                raise ValueError(
                    f"{Path(archive).name} holds {member.name!r}: it takes plain files named NAME{ending} at its "
                    "top, where NAME is letters, digits, `.`, `_` and `-`")
            if member.size > MOST_ITEM_BYTES:
                raise ValueError(f"{name} in {Path(archive).name} is larger than {MOST_ITEM_BYTES >> 20} MiB")
            if name == MANIFEST:
                manifest = source.extractfile(member).read()
                continue
            if stem in found:
                raise ValueError(f"{Path(archive).name} holds {name} twice")
            if len(found) == MOST_ITEMS:
                raise ValueError(f"{Path(archive).name} holds more than {MOST_ITEMS} items")
            found[stem] = folder / name
            with source.extractfile(member) as data, found[stem].open("wb") as out:
                shutil.copyfileobj(data, out)
    if not found:
        raise ValueError(f"{Path(archive).name} holds no NAME{ending} file")
    missing = read_manifest(manifest, found) if manifest is not None else []
    return sorted(found.items()), missing


def deadline(job, environment=os.environ, read=stages.read_json):
    """When the launcher will stop this run, or None if nothing says. The
    launcher's own figure is the earlier of the job's stop time and the
    allowance counted on this machine's clock; it is in its status file."""
    times = [job.get("stop_at_unix")]
    run_dir = environment.get("MODELPNT_RUN_DIR")
    if run_dir:
        times.append((read(Path(run_dir) / "status.json") or {}).get("deadline_unix"))
    times = [at for at in times if isinstance(at, (int, float)) and not isinstance(at, bool)]
    return min(times) if times else None


class Budget:
    """Whether another item can still finish before the hard stop. The
    first is allowed `first_s`, the recipe's own estimate; after that the
    slowest item so far, and a quarter more, is what the next may take."""

    def __init__(self, deadline, first_s, clock=None, margin_s=MARGIN_S):
        self.deadline, self.first_s, self.margin_s = deadline, first_s, margin_s
        self.clock = clock or time.time
        self.longest = None

    def left(self):
        return None if self.deadline is None else self.deadline - self.clock() - self.margin_s

    def needs(self):
        return self.first_s if self.longest is None else self.longest * HEADROOM

    def allows(self):
        left = self.left()
        return left is None or left >= self.needs()

    def took(self, seconds):
        self.longest = seconds if self.longest is None else max(self.longest, seconds)

    def reason(self):
        return (f"not started: {max(0, int(self.left()))} s were left before the run's hard stop and an item "
                f"may take {int(self.needs())} s")


def settings_key(recipe):
    """What an item's product depends on besides the item: every pin and
    every setting."""
    material = json.dumps([recipe["checkpoint"], recipe["revision"], recipe["pins"], recipe["params"]],
                          sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def key_for(recipe):
    """source path -> what a finished item is finished for."""
    settings = settings_key(recipe)
    return lambda source: hashlib.sha256((stages.sha256(source) + settings).encode()).hexdigest()


def stage_name(name):
    return f"item-{name}"


def pending(run, items, key_of):
    """The items no earlier run of this folder is proven to have finished."""
    return [name for name, source in items if not run.proven(stage_name(name), key_of(source))]


def brief(error):
    """An error as one line of a result: its kind and its first words."""
    words = " ".join(str(error).split())
    return f"{type(error).__name__}: {words}"[:300]


def card(name=""):
    """The GPU as a single run's result.json gives it: an object with the
    card's `name` and whatever else the gpu stage found, never a bare
    name. The gpu stage leaves its report in the working folder, where the
    stage that makes the items runs too. `name` is what the item's own
    work reported, for when that report is not there."""
    report = stages.read_json(Path("gpu.info.json"))
    if not isinstance(report, dict) or not report.get("name"):
        return {"name": name if isinstance(name, str) else ""}
    if "image" not in report and "environment" in report:
        # As the single form says it: that check ran on the image's Python.
        report["image"] = report.pop("environment")
    return report


def item_result(run, name, state, facts, revisions):
    """An item's own result.json: what a single run's would say of it."""
    recipe = run.recipe
    value = {
        "recipe": recipe["name"], "item": name, "state": state, "colab_id": run.job.get("colab_id", ""),
        "output_use": recipe["output_use"], "restriction": recipe.get("restriction", ""),
        "produces": recipe.get("produces", "object-mesh"), "private": run.private,
        "licence": recipe["licence"], "licence_url": recipe["licence_url"], "gated": recipe["gated"],
        "revisions": revisions, "params": recipe.get("params", {}), "unverified": recipe.get("unverified", []),
    }
    value.update(facts)
    value["gpu"] = card(facts.get("gpu", ""))
    return value


def listed(name, state, facts, **more):
    """An item as the run's result lists it: without its validation,
    which is a file of its own beside the product, and without the card,
    which the run's result names once for every item."""
    entry = {"name": name, "state": state}
    entry.update({key: value for key, value in facts.items() if key not in ("validation", "gpu")})
    entry.update(more)
    return entry


def each(run, items, key_of, make, budget, files, revisions, clock=None):
    """Work through the items, returning one entry for each.

    `make(name, source, folder)` writes `files` into `folder`, the item's
    own folder of the outputs, and returns facts worth keeping: timings,
    peak memory, validation. Whatever it raises is that item's failure,
    recorded in the item's result.json, and the next item still runs.
    `make` is None where nothing can be made, and then only what is
    proven finished is reported as such."""
    if run.private:
        # A private-study output carries the mark in its own file name,
        # which the names inside an item's folder do not.
        raise ValueError("a private-study recipe has no many-items form")
    clock = clock or time.time
    entries = []
    for name, source in items:
        stage, key = stage_name(name), key_of(source)
        folder = run.out / ITEMS / name
        marker = run.proven(stage, key)
        if marker:
            facts = marker.get("info", {})
            budget.took(facts.get("seconds", 0))
            entries.append(listed(name, FINISHED, facts, reused=True))
            continue
        if make is None or not budget.allows():
            reason = "nothing was run" if make is None else budget.reason()
            entries.append({"name": name, "state": NOT_STARTED, "reason": reason})
            continue
        started = clock()

        def work():
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            facts = dict(make(name, source, folder) or {})
            facts["seconds"] = round(clock() - started, 3)
            stages.write_json(folder / "result.json", item_result(run, name, FINISHED, facts, revisions))
            return facts

        try:
            facts = run.stage(stage, work, outputs=[f"{ITEMS}/{name}/{file}" for file in files], key=key)
            entries.append(listed(name, FINISHED, facts))
        except Exception as error:  # one item's failure, whatever it is, is that item's
            traceback.print_exc()
            facts = {"seconds": round(clock() - started, 3), "error": brief(error)}
            stages.write_json(folder / "result.json", item_result(run, name, FAILED, facts, revisions))
            entries.append(listed(name, FAILED, facts))
        budget.took(clock() - started)
    return entries


def count(entries, state):
    return sum(entry["state"] == state for entry in entries)


def result(run, made, entries, revisions, extra):
    """The run's result.json: every item, and the run as a whole. It is
    `passed` when every item finished, `partial` when some did and
    `failed` when none did; only the last ends the run as failed, so the
    items that finished can go on to the next step."""
    finished = count(entries, FINISHED)
    facts = {
        "form": "many", "items": entries, "product_archive": made.pack(run, entries),
        "result": "passed" if finished == len(entries) else "partial" if finished else "failed",
        "finished": finished, "failed": count(entries, FAILED), "not_started": count(entries, NOT_STARTED),
        "not_supplied": count(entries, NOT_SUPPLIED),
        "items_s": round(sum(entry.get("seconds", 0) for entry in entries if not entry.get("reused")), 3),
        "peak_vram_bytes": max((entry.get("peak_vram_bytes") or 0 for entry in entries), default=0) or None,
    }
    facts.update(extra)
    return run.result(revisions, facts)


def exit_code(result):
    """A run of many items fails only when no item finished."""
    return 1 if result.get("result") == "failed" else 0


def orchestrate(script, run, inputs, child):
    """A batch.Script's run in its many-items form, or None when the run
    is the single form. The script's generate stage does the items, in
    one child process, and returns their entries."""
    made = form(run.recipe)
    if not made or not made.staged(inputs):
        return None
    recipe = run.recipe
    items, missing = made.unpack(inputs, Path.cwd() / ITEMS)
    key_of, revisions = key_for(recipe), script.revisions(recipe)
    gpu, facts = {}, {}
    # A fresh machine that restored every item's product needs no GPU stack.
    if pending(run, items, key_of):
        gpu = script.prepare(run, child)
        facts = child("generate")
    entries = facts.get("items") or each(run, items, key_of, None, Budget(None, 0), (), revisions)
    extra = {"gpu": gpu or {"name": facts.get("gpu", ""), "note": "every item was restored, not rerun"}}
    environment = run.recorded("install").get("environment")
    if environment:
        extra["environment"] = environment
    return result(run, made, entries + missing, revisions, extra)
