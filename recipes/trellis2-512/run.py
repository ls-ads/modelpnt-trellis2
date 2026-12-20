"""TRELLIS.2 at 512: one image to one textured GLB, with the facts about it.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file; this script holds
none of its own. Stages, in order:

    gpu       the card and its memory, checked against the recipe's minimum
    install   the pinned Python, torch and CUDA toolkit in the run's own
              folder, then TRELLIS.2 at its pinned commit and its native
              extensions: see trellis_env.py. On the recipe's prebuilt
              image the environment is already there and is used when it
              is shown to be this recipe's: see prebuilt.py
    weights   the pinned checkpoints, and the person's DINOv3 copy, checked
    generate  image -> mesh -> textured GLB; with largest_piece_only,
              stray pieces are dropped first: see mesh_pieces.py
    validate  geometry read back from the GLB
    preview   two turntable frames, or the reason there are none
    result    result.json

Each stage's body runs as a child process (`run.py --stage NAME`). gpu
and install run on the runtime's own Python; everything after install
runs on the environment install built, so nothing here depends on which
Python or torch the Colab image ships this month. A stage that is proven
finished is skipped; see stages.py for what counts as proof.

With `items.tar` staged in place of `source.png` the run is the many-items
form (many.py). The generate stage loads the pipeline once and makes every
picture of the archive in turn, each into out/items/NAME/ with its own
validation and result; the run ends with `meshes.tar` and a result that
lists every item.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import many
import prebuilt
import stages
import trellis_env

CHILD_STAGES = ("gpu", "install", "weights", "generate", "validate", "preview")
BACKGROUND_ALPHA = "alpha-only"
# What a many-items run allows for loading the pipeline and its first
# item before any has been timed. A live single run took 34 s to load and
# 58 s to sample and export.
FIRST_ITEM_S = 240
ITEM_FILES = ("candidate.glb", "validation.json", "result.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="keep a prepared session pipeline loaded")
    mode.add_argument("--prepare", action="store_true", help="prepare a Pod session without a source image")
    mode.add_argument("--stage", choices=CHILD_STAGES, help="run one stage's body in this process")
    return parser.parse_args(argv)


def pin(recipe, name):
    """A pin from the recipe, refused unless it is the plain commit, tag,
    version or repository it should be: it goes into a command line."""
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}", value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def number(recipe, name, low, high):
    value = int(recipe["params"][name])
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def background(recipe):
    """`alpha-only`, or the Hugging Face repository of a background model."""
    value = recipe["params"].get("background", BACKGROUND_ALPHA)
    if value != BACKGROUND_ALPHA and not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", value):
        raise ValueError("recipe param `background` is alpha-only or a Hugging Face repository")
    return value


def stop_after(recipe):
    """`none`, or `install`: build the environment and stop, to find out
    whether it builds without paying for weights and a generation."""
    value = recipe["params"].get("stop_after", "none")
    if value not in ("none", "install"):
        raise ValueError("recipe param `stop_after` is none or install")
    return value


def largest_piece_only(recipe):
    """Whether every connected piece of the mesh but its largest is
    dropped before the GLB is written (mesh_pieces.py). Off unless the
    recipe's [params] say true: a recipe that does not name it makes what
    it always made."""
    value = recipe["params"].get("largest_piece_only", "false")
    if value not in ("true", "false"):
        raise ValueError("recipe param `largest_piece_only` is true or false")
    return value == "true"


def revisions(recipe):
    """Every revision the run used, for result.json."""
    found = {recipe["checkpoint"]: recipe["revision"]}
    found.update({k: v for k, v in recipe["pins"].items() if stages.UNVERIFIED not in v})
    return found


def install_key(recipe):
    """What a finished install is finished for: every pin."""
    identity = revisions(recipe)
    if recipe["params"].get("native_install", "serial") != "serial":
        identity["native_install"] = recipe["params"]["native_install"]
    if "native_gpu" in recipe["params"]:
        identity["native_gpu"] = recipe["params"]["native_gpu"]
    if "native_driver_policy" in recipe["params"]:
        identity["native_driver_policy"] = recipe["params"]["native_driver_policy"]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def export_settings(recipe):
    target = number(recipe, "decimation_target", 100, 2_000_000)
    size = number(recipe, "texture_size", 256, 8192)
    if 800 < target < 1000:
        raise ValueError("choose a prop target of 100 to 800 or a standard target of at least 1000")
    if target <= 800 and size != 512:
        raise ValueError("a prop target of 100 to 800 requires texture_size=512")
    return target, size


def weights_key(recipe):
    """Only settings that change the local pipeline or its pinned files."""
    values = [revisions(recipe), recipe.get("fetch", []), background(recipe)]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def check_prop(path):
    """Inspect the exported GLB itself. The requested count is approximate."""
    import io
    import struct
    from PIL import Image

    data = Path(path).read_bytes()
    magic, version, length, size, kind = struct.unpack_from("<4s4I", data)
    if (magic, version, length, kind) != (b"glTF", 2, len(data), 0x4e4f534a):
        raise ValueError("invalid prop GLB header")
    doc = json.loads(data[20:20 + size])
    extent, tag = struct.unpack_from("<II", data, 20 + size)
    start = 28 + size
    if (tag != 0x004e4942 or extent + start != len(data) or len(doc["buffers"]) != 1
            or "uri" in doc["buffers"][0]):
        raise ValueError("expected one embedded GLB buffer")
    faces = 0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if prim.get("mode", 4) != 4 or "indices" not in prim or "NORMAL" not in attrs or "TEXCOORD_0" not in attrs:
                raise ValueError("props require indexed triangles, normals and UVs")
            count = doc["accessors"][prim["indices"]]["count"]
            if count % 3:
                raise ValueError("incomplete triangle")
            faces += count // 3
            material = doc["materials"][prim["material"]]
            if "normalTexture" in material and "TANGENT" not in attrs:
                raise ValueError("props with normal maps need tangents")
            base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
            for ref in [base] + ([material["normalTexture"]] if "normalTexture" in material else []):
                index = ref.get("index", -1)
                if not 0 <= index < len(doc.get("textures", [])):
                    raise ValueError("missing prop texture")
                source = doc["textures"][index].get("source", -1)
                if not 0 <= source < len(doc.get("images", [])):
                    raise ValueError("missing prop image")
    if not 100 <= faces <= 800:
        raise ValueError(f"exported {faces} triangles outside prop budget 100 to 800")
    if not doc.get("images"):
        raise ValueError("missing prop textures")
    for image in doc["images"]:
        if "uri" in image or image.get("mimeType") != "image/png":
            raise ValueError("props require embedded PNG textures")
        view = doc["bufferViews"][image["bufferView"]]
        offset = start + view.get("byteOffset", 0)
        end = offset + view["byteLength"]
        if view["buffer"] != 0 or offset < start or end > len(data):
            raise ValueError("invalid image buffer")
        with Image.open(io.BytesIO(data[offset:end])) as texture:
            if texture.format != "PNG" or texture.size != (512, 512):
                raise ValueError("props require 512x512 PNG textures")
            texture.verify()
    return {"triangles": faces, "embedded_pngs": len(doc["images"]), "texture_size": 512}


def validate_export(recipe, path):
    report = stages.validate_glb(path)
    if export_settings(recipe)[0] <= 800:
        report["prop"] = check_prop(path)
    return report


def settings_key(recipe):
    """Every generation setting contributes to artifact identity."""
    material = json.dumps([revisions(recipe), recipe["params"]], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def generate_key(recipe, source):
    """What a finished generate stage is finished for: this image, these
    pins, these settings. Change any and it runs again."""
    return hashlib.sha256((stages.sha256(source) + settings_key(recipe)).encode()).hexdigest()


DINO_FILES = ("dino/config.json", "dino/preprocessor_config.json", "dino/model.safetensors")


def check_dino(recipe, inputs):
    """The staged DINOv3 files are the pinned snapshot's, byte for byte:
    the pins are the recipe's [fetch] lines, the ones modelpnt staged by."""
    stages.check_fetched(recipe, inputs, needed=DINO_FILES)


def check_source(path, alpha_only):
    from PIL import Image

    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"{Path(path).name} must be a PNG")
        if alpha_only and (image.mode != "RGBA" or image.getchannel("A").getextrema() != (0, 255)):
            raise ValueError("background = alpha-only needs a transparent cutout with an opaque subject")
        return image.copy()


def stage_gpu(run, _inputs):
    import torch

    report = stages.check_gpu(run.recipe["min_vram_gb"], torch)
    report["environment"] = stages.environment_report()
    return report


def stage_install(run, _inputs):
    if "native_pack" in run.recipe["pins"]:
        from trellis_pack import Pack
        return trellis_env.install(run.recipe, pack=Pack(run, _inputs))
    return trellis_env.install(run.recipe)


def stage_weights(run, inputs):
    """Stage a local pipeline config, without touching a cached snapshot."""
    from huggingface_hub import hf_hub_download

    recipe = run.recipe
    dino = (inputs / "dino").resolve()
    check_dino(recipe, inputs)
    repo, revision = recipe["checkpoint"], recipe["revision"]
    config = json.loads(Path(hf_hub_download(repo, "pipeline.json", revision=revision)).read_text())
    args = config["args"]
    choice = background(recipe)
    if choice == BACKGROUND_ALPHA:
        args["rembg_model"] = {"name": "AlphaOnly", "args": {}}
    else:
        args["rembg_model"]["args"]["model_name"] = choice
    args["image_cond_model"]["args"]["model_name"] = str(dino)
    args["low_vram"] = True
    models = args["models"]
    for key in ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024"):
        models.pop(key, None)
    decoder_repo = pin(recipe, "decoder_repo")
    for key, stem in models.items():
        source, commit = repo, revision
        if key == "sparse_structure_decoder":
            source, commit = decoder_repo, pin(recipe, "decoder")
            stem = stem.removeprefix(source + "/")
            models[key] = stem
        if Path(stem).parent != Path("ckpts"):
            raise ValueError("unexpected checkpoint path")
        for suffix in (".json", ".safetensors"):
            hf_hub_download(source, stem + suffix, revision=commit, local_dir="weights")
    Path("weights/pipeline.json").write_text(json.dumps(config))
    return {"background": choice}


def load_pipeline(recipe):
    """The pipeline on the card, with the module that writes a GLB, and
    how long loading took. Done once, however many images follow."""
    import time

    sys.path.insert(0, str(Path("trellis").resolve()))
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    import o_voxel

    if background(recipe) == BACKGROUND_ALPHA:
        # Non-opaque alpha uses TRELLIS's own crop and composite path.
        rembg.AlphaOnly = lambda: None
    started = time.perf_counter()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("weights")
    pipeline.cuda()
    return pipeline, o_voxel, round(time.perf_counter() - started, 3)


def make_glb(recipe, pipeline, o_voxel, image, target):
    """One image to one textured GLB at `target`. Returns the timings, and
    the record of the pieces dropped when the recipe asks for the largest
    only (None when it does not)."""
    import time

    clock = time.perf_counter
    times, mark = {}, clock()
    triangles, texture_size = export_settings(recipe)
    mesh = pipeline.run(image, seed=number(recipe, "seed", 0, 2**31 - 1), pipeline_type="512")[0]
    mesh.simplify(16777216)
    times["sample_s"], mark = round(clock() - mark, 3), clock()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3],
        decimation_target=triangles,
        texture_size=texture_size,
        remesh=True, remesh_band=1, remesh_project=0, verbose=True,
    )
    pieces = None
    if largest_piece_only(recipe):
        import mesh_pieces

        # Before the file is written, on the mesh as it will be written:
        # nothing is read back and re-encoded, so the texture is untouched.
        if not hasattr(glb, "update_faces"):
            raise RuntimeError(f"largest_piece_only needs one mesh to filter, and upstream returned {type(glb).__name__}")
        pieces = mesh_pieces.keep_largest(glb)
    glb.export(str(target), extension_webp=False)
    times["export_s"] = round(clock() - mark, 3)
    return times, pieces


def generate_many(run, inputs, form):
    """Every picture of the archive through one loaded pipeline. Each is
    checked, made and read back in its own folder of the outputs; one that
    fails is recorded and the next still runs."""
    import torch

    recipe = run.recipe
    alpha_only = background(recipe) == BACKGROUND_ALPHA
    items, _missing = form.unpack(inputs, Path.cwd() / many.ITEMS)
    key_of = lambda source: generate_key(recipe, source)  # noqa: E731
    budget = many.Budget(many.deadline(run.job), FIRST_ITEM_S)
    loaded = []
    # Nothing is loaded for a run that has no time left to use it.
    if many.pending(run, items, key_of) and budget.allows():
        loaded = load_pipeline(recipe)

    def make(_name, source, folder):
        image = check_source(source, alpha_only)
        if not loaded:
            raise RuntimeError("the pipeline was not loaded: no time was left for it when the stage began")
        torch.cuda.reset_peak_memory_stats()
        try:
            times, pieces = make_glb(recipe, loaded[0], loaded[1], image, folder / "candidate.glb")
            peak = int(torch.cuda.max_memory_allocated())
        finally:
            # What one item leaves on the card is not the next one's to carry.
            torch.cuda.empty_cache()
        report = validate_export(recipe, folder / "candidate.glb")
        if pieces:
            report["pieces"] = pieces
        stages.write_json(folder / "validation.json", report)
        return {"peak_vram_bytes": peak, "timings": times, "validation": report}

    entries = many.each(run, items, key_of, make, budget, ITEM_FILES, revisions(recipe))
    return {"items": entries, "load_s": loaded[2] if loaded else None, "gpu": torch.cuda.get_device_name(0)}


def stage_generate(run, inputs, loaded=None):
    import torch

    recipe = run.recipe
    form = many.form(recipe)
    if form and form.staged(inputs):
        return generate_many(run, inputs, form)
    image = check_source(inputs / "source.png", background(recipe) == BACKGROUND_ALPHA)
    torch.cuda.reset_peak_memory_stats()
    pipeline, o_voxel, load_s = loaded or load_pipeline(recipe)
    times = {"load_s": 0 if loaded else load_s}
    try:
        made, pieces = make_glb(recipe, pipeline, o_voxel, image, run.path("candidate.glb"))
    finally:
        if loaded:
            torch.cuda.empty_cache()
    times.update(made)
    info = {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": times,
            "gpu": torch.cuda.get_device_name(0)}
    if pieces:
        info["pieces"] = pieces
    return info


def frames(run):
    return [(run.path(f"preview-{angle:03d}.png"), angle) for angle in (30, 210)]


def stage_validate(run, _inputs):
    return validate_export(run.recipe, run.path("candidate.glb"))


def preview_many(run):
    """Two frames of every finished item, beside its GLB, by item name.
    Stops drawing when the run's hard stop is near: a preview is never
    worth a result."""
    budget = many.Budget(many.deadline(run.job), 30)
    drawn = {}
    for folder in sorted((run.out / many.ITEMS).glob("*/")):
        glb = folder / "candidate.glb"
        if not glb.is_file():
            continue
        if not budget.allows():
            drawn[folder.name] = {"skipped": "no time left before the run's hard stop", "frames": []}
            continue
        drawn[folder.name] = stages.render_preview(
            glb, [(folder / f"preview-{angle:03d}.png", angle) for angle in (30, 210)])
    return drawn


def stage_preview(run, inputs):
    form = many.form(run.recipe)
    if form and form.staged(inputs):
        return preview_many(run)
    return stages.render_preview(run.path("candidate.glb"), frames(run))


BODIES = {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate,
          "validate": stage_validate, "preview": stage_preview}


def child(stage):
    """Run a stage's body in a fresh process, on the interpreter that
    stage belongs to, and read back its facts."""
    subprocess.check_call([trellis_env.python_for(stage), str(Path(__file__).resolve()), "--stage", stage])
    return stages.read_json(Path(f"{stage}.info.json")) or {}


def check_gpu(child):
    gpu = child("gpu")
    # That check ran on the image's Python. What generates is the
    # environment install reports, so the two are not confused.
    gpu["image"] = gpu.pop("environment", {})
    return gpu


# Everything install builds, as folders of the work folder: the virtual
# environment, the CPython it stands on, the CUDA toolkit and the checkout.
INSTALLED = ("env", "python", "cuda", "trellis", "env-constraints.txt")


def install(run, child):
    """The install stage. On a prebuilt image (prebuilt.py) the environment
    is already in the work folder: it is used when the image's marker names
    exactly this recipe's pins and the environment's own versions are the
    pinned ones, and built as on any image when not."""
    work, recipe = Path.cwd(), run.recipe
    local, key = [work / "trellis", trellis_env.interpreter(work)], install_key(recipe)
    if "native_pack" in recipe["pins"]:
        if recipe["pins"]["native_pack"] == "build":
            if stop_after(recipe) != "install":
                raise ValueError("a native pack build requires stop_after=install")
            return run.stage("install", lambda: child("install"), outputs=["native-pack.zip"], key=key)
        return run.stage("install", lambda: child("install"), local=local, key=key, shared=True)
    image = prebuilt.adopt(run, "install", key, revisions(recipe), local, lambda: trellis_env.measure(recipe))
    info = run.stage("install", lambda: child("install"), local=local, key=key, cache=INSTALLED)
    prebuilt.note(run, "install", image)
    return info


def install_check(run, child):
    """The run that stops after install. It writes install-check.json and
    never result.json: no model ran, and nothing it leaves says one did."""
    recipe = run.recipe
    report = {
        "recipe": recipe["name"], "colab_id": run.job.get("colab_id", ""), "stopped_after": "install",
        "model_run": False, "gpu": check_gpu(child), "environment": install(run, child).get("environment", {}),
        "revisions": revisions(recipe), "unverified": recipe.get("unverified", []),
        "stages": {name: {"seconds": s["seconds"], "skipped": s["skipped"]} for name, s in run.stages.items()},
        **prebuilt.result_fact(run, "install"),
    }
    stages.write_json(run.path("install-check.json"), report)
    outputs = [run.name("native-pack.zip")] if recipe["pins"].get("native_pack") == "build" else []
    return {"file": run.name("install-check.json"), "outputs": outputs}


def prepare(run, child):
    """Share only the installation and pipeline in this session's work folder."""
    export_settings(run.recipe)
    gpu = check_gpu(child)
    install(run, child)
    run.stage("weights", lambda: child("weights"), local=[Path.cwd() / "weights" / "pipeline.json"],
              key=weights_key(run.recipe), shared=bool(run.job.get("session_id")))
    return gpu


# The SSH supervisor serializes jobs. Only an ID and a content digest cross
# this mailbox. All paths and settings come from the session's own job files.
RESIDENT_EXPORTS = {(700, 512), (1350, 512), (6500, 1024)}


def resident_session(job):
    folder = Path(job["session_dir"])
    info = stages.read_json(folder / "session.json") or {}
    if (not job.get("resident") or not info.get("resident") or not info.get("ssh_files")
            or info.get("bucket") or job.get("bucket") or info.get("slots") != 1
            or info["session_id"] != job["session_id"] or folder.name != job["session_id"]):
        raise ValueError("resident pipeline needs one isolated SSH session")
    return folder


def start_resident(run):
    folder = resident_session(run.job)
    if (folder / "resident.json").exists():
        raise RuntimeError("session already has a pipeline record")
    command = [trellis_env.python_for("generate"), "-u", str(Path(__file__).resolve()), "--serve"]
    with (folder / "pipeline.log").open("ab") as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    while time.time() < run.job["stop_at_unix"]:
        if proc.poll() is not None:
            raise RuntimeError(f"TRELLIS pipeline load exited with code {proc.returncode}")
        state = stages.read_json(folder / "resident.json") or {}
        if state.get("pid") == proc.pid and state.get("state") == "ready":
            return state
        time.sleep(0.25)
    proc.kill()
    proc.wait()
    raise TimeoutError("session ended during model loading")


def arm_deadline(deadline):
    # On Linux the kernel also terminates a blocked native CUDA call.
    import signal
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("resident inference deadline passed")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)


def serve(run, load=load_pipeline, arm=arm_deadline):
    folder = resident_session(run.job)
    stop = run.job["stop_at_unix"]
    state = {"pid": os.getpid(), "session_id": run.job["session_id"],
             "weights_key": weights_key(run.recipe)}
    status = folder / "resident.json"
    request = folder / "request.json"
    arm(stop)
    stages.write_json(status, dict(state, state="loading"))
    try:
        loaded = load(run.recipe)
        state["load_s"] = loaded[2]
        stages.write_json(status, dict(state, state="ready"))
        while time.time() < stop and not (folder / "release").exists():
            if not request.exists():
                time.sleep(0.1)
                continue
            message = stages.read_json(request)
            request.unlink()
            ident = message["job_id"]
            if not re.fullmatch(r"pj-[a-f0-9]{12}", ident):
                raise ValueError("invalid pipeline job ID")
            root = folder / "jobs" / ident
            job = stages.read_json(root / "job.json")
            live = stages.read_json(root / "status.json")
            reply = root / "reply.json"
            if (resident_session(job) != folder or job["run_id"] != ident or job["out_name"] != "out"
                    or not job["local_transfer"] or job["inputs"] != ["source.png"]
                    or live["run_id"] != ident or live["state"] not in ("starting", "running")
                    or reply.exists() or (root / "cancel").exists()):
                raise ValueError("stale or mismatched pipeline job")
            deadline = min(stop, job["stop_at_unix"], live["deadline_unix"])
            arm(deadline)
            inputs = root / "inputs"
            recipe = job["recipe"]
            if (weights_key(recipe) != state["weights_key"] or export_settings(recipe) not in RESIDENT_EXPORTS
                    or generate_key(recipe, inputs / "source.png") != message["key"]):
                raise ValueError("wrong pipeline or source for this job")
            try:
                result = stage_generate(stages.Run(job, root / "out"), inputs, loaded=loaded)
            except Exception as exc:
                stages.write_json(reply, dict(message, failure=type(exc).__name__))
                raise
            stages.write_json(reply, dict(message, result=result))
            arm(stop)
    except Exception as exc:
        stages.write_json(status, dict(state, state="failed", failure=type(exc).__name__))
        raise
    stages.write_json(status, dict(state, state="stopped"))
    return 0


def pipeline_alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def resident_generate(run, key, serving):
    folder = resident_session(run.job)
    ident = run.job["run_id"]
    root = folder / "jobs" / ident
    if not re.fullmatch(r"pj-[a-f0-9]{12}", ident) or root / "out" != run.out:
        raise ValueError("unexpected resident output directory")
    message = {"job_id": ident, "key": key}
    reply = root / "reply.json"
    request = folder / "request.json"
    if reply.exists() or request.exists():
        raise RuntimeError("stale pipeline request or reply")
    deadline = min(run.job["stop_at_unix"], stages.read_json(root / "status.json")["deadline_unix"])
    while time.time() < deadline and not (folder / "release").exists():
        if reply.exists():
            answer = stages.read_json(reply)
            if answer["job_id"] != ident or answer["key"] != key:
                raise ValueError("mismatched pipeline receipt")
            if "failure" in answer:
                raise RuntimeError(f"resident generation failed ({answer['failure']})")
            return answer["result"]
        state = stages.read_json(folder / "resident.json")
        if state != serving or not pipeline_alive(serving["pid"]):
            raise RuntimeError("resident pipeline unavailable")
        if message:
            stages.write_json(request, message)
            message = None
        time.sleep(0.1)
    raise TimeoutError("resident generation stopped at its deadline")


def session_prepare(run, child):
    if run.recipe["pins"].get("native_pack") == "build":
        install_check(run, child)
        report = stages.read_json(run.path("install-check.json"))
        stages.write_json(run.out / "prepared.json", {**report, "serving": None})
        return
    if stop_after(run.recipe) != "none":
        raise ValueError("a session needs stop_after = none")
    if (run.job.get("session_dir") and run.recipe["params"].get("session_pipeline") == "resident"
            and not run.job.get("resident")):
        raise ValueError("use the matching resident SSH session launcher")
    gpu = prepare(run, child)
    serving = start_resident(run) if run.job.get("resident") else None
    stages.write_json(run.out / "prepared.json", {
        "serving": serving, "environment": run.recorded("install").get("environment", {}),
        "gpu": gpu, "stages": {name: stages.stage_summary(stage) for name, stage in run.stages.items()},
        **prebuilt.result_fact(run, "install"),
    })


def orchestrate_many(run, inputs, form, child=child):
    """The many-items form: the same stages, with generate making every
    picture of the archive in one process and the result listing each."""
    recipe = run.recipe
    items, missing = form.unpack(inputs, Path.cwd() / many.ITEMS)
    key_of = lambda source: generate_key(recipe, source)  # noqa: E731
    gpu, made = {}, {}
    # A fresh runtime that restored every item's GLB needs no GPU stack.
    if many.pending(run, items, key_of):
        gpu = prepare(run, child)
        made = child("generate")
    entries = made.get("items") or many.each(run, items, key_of, None, many.Budget(None, 0), (), revisions(recipe))
    drawn = child("preview")
    for entry in entries:
        if entry["name"] in drawn:
            entry["preview"] = drawn[entry["name"]]
    return many.result(run, form, entries + missing, revisions(recipe), {
        "environment": run.recorded("install").get("environment", {}),
        "gpu": gpu or {"name": made.get("gpu", ""), "note": "every item was restored, not rerun, on this runtime"},
        "load_s": made.get("load_s"), "resolution": 512, "textured": True, **prebuilt.result_fact(run, "install"),
    })


def orchestrate(run, inputs, child=child):
    recipe = run.recipe
    if stop_after(recipe) == "install":
        return install_check(run, child)
    export_settings(recipe)
    number(recipe, "seed", 0, 2**31 - 1)
    form = many.form(recipe)
    if form and form.staged(inputs):
        return orchestrate_many(run, inputs, form, child)
    glb = run.name("candidate.glb")
    key = generate_key(recipe, inputs / "source.png")
    gpu = {}
    # A fresh runtime that restored a finished GLB needs no GPU stack to
    # validate and preview it; one that did not starts from the top.
    prepared, serving = {}, None
    if run.job.get("resident"):
        folder = resident_session(run.job)
        prepared = stages.read_json(folder / "prepare/out/prepared.json")
        serving = prepared["serving"]
        if (not serving or serving["session_id"] != run.job["session_id"]
                or serving["weights_key"] != weights_key(recipe) or export_settings(recipe) not in RESIDENT_EXPORTS):
            raise ValueError("job does not match prepared pipeline")
        gpu = prepared["gpu"]
    elif not run.proven("generate", key):
        gpu = prepare(run, child)

    def generate():
        return resident_generate(run, key, serving) if serving else child("generate")

    made = run.stage("generate", generate, outputs=[glb], key=key)
    report_name = run.name("validation.json")

    def validate():
        report = child("validate")
        # What generate dropped, beside the geometry of what is left.
        if made.get("pieces"):
            report["pieces"] = made["pieces"]
        stages.write_json(run.out / report_name, report)
        return report

    validation = run.stage("validate", validate, outputs=[report_name], key=key)
    preview = run.stage("preview", lambda: child("preview"), key=key)
    return run.result(revisions(recipe), {
        # Python, torch, CUDA and flash-attn as the environment reported
        # them when it was built, here or on the runtime that generated.
        "environment": prepared.get("environment") or run.recorded("install").get("environment", {}),
        **({"job_id": run.job["run_id"], "session_id": run.job["session_id"],
            "source_sha256": stages.sha256(inputs / "source.png"), "serving": serving} if serving else {}),
        "gpu": gpu or {"name": made.get("gpu", ""), "note": "generate was restored, not rerun, on this runtime"},
        "peak_vram_bytes": made.get("peak_vram_bytes"), "generate_timings": made.get("timings", {}),
        "resolution": 512, "textured": True, "validation": validation, "preview": preview,
        **prebuilt.result_fact(run, "install"),
    })


def main(argv=None):
    args = parse_args(argv)
    job, out, inputs = stages.load_job()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    trellis_env.activate()
    run = stages.Run(job, out)
    if args.serve:
        return serve(run)
    if args.prepare:
        session_prepare(run, child)
        return 0
    if args.stage:
        if stop_after(job["recipe"]) == "install" and args.stage not in trellis_env.LAUNCHER_STAGES:
            raise PermissionError(f"stop_after = install: the {args.stage} stage does not run")
        stages.write_json(Path(f"{args.stage}.info.json"), BODIES[args.stage](run, inputs))
        return 0
    result = orchestrate(run, inputs)
    print(json.dumps({"result": result.get("file", run.name("result.json")), "outputs": sorted(result["outputs"])}))
    return many.exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
