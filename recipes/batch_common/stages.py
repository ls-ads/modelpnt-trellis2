"""What every image-to-3D batch recipe does the same way: name its outputs,
remember finished stages, check a GLB, render a preview and write
result.json. Standard library only at import; heavier libraries are
imported inside the step that needs them, and a step that cannot run says
why instead of producing something that looks like a result.

modelpnt copies this file next to a recipe's entry script.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import time

PRIVATE_MARK = "PRIVATE-study"
UNVERIFIED = "UNVERIFIED"
# Markers of stages whose products are on this machine's disk, kept in the
# work folder beside those products. The output folder is per run; the work
# folder can outlive a run, and then the next run finds the stage finished.
LOCAL_MARKERS = ".modelpnt-stages"
# How long a stage waits for its environment to be stored in the cache
# before it goes on without, and for one to arrive before it gives up: a
# restore half done cannot be built over, so that wait is the run's own.
SAVE_WAIT_S = 1800
RESTORE_WAIT_S = 6 * 3600
# Where several runs share one machine the launcher names a lock file here,
# and a stage that builds an environment holds it while it works.
INSTALL_LOCK = "MODELPNT_INSTALL_LOCK"


class held:
    """Hold a lock file for a block, waiting for whoever has it. Without a
    path, or where the system has no such lock, it holds nothing. The lock
    is the system's own, so a run that dies lets go of it."""

    def __init__(self, path):
        self.path, self.file = path, None

    def __enter__(self):
        try:
            import fcntl
        except ImportError:
            return self
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.file = open(self.path, "a")
            fcntl.flock(self.file, fcntl.LOCK_EX)
        return self

    def __exit__(self, *_):
        if self.file:
            self.file.close()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob(path):
    """A file's Git blob id, as Hugging Face lists it for a small file."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_fetched(recipe, inputs, needed=()):
    """The files the recipe's [fetch] section pins are, byte for byte, the
    pinned ones. modelpnt checked them before staging; this checks what
    actually arrived, whoever staged it. `needed` are inputs the recipe
    must have pinned there, so a missing line is not a missing check."""
    pinned = {item["input"]: item for item in recipe.get("fetch", [])}
    for name in needed:
        if name not in pinned:
            raise ValueError(f"the recipe pins no [fetch] entry for {name}")
    for name, item in pinned.items():
        wanted = {"sha256": item.get("sha256"), "blob": item.get("blob")}
        if not any(wanted.values()):
            raise ValueError(f"the recipe's [fetch] entry for {name} has no pin")
        path = Path(inputs) / name
        if wanted["sha256"] and sha256(path) != wanted["sha256"]:
            raise ValueError(f"wrong SHA-256 for {name}")
        if wanted["blob"] and git_blob(path) != wanted["blob"]:
            raise ValueError(f"wrong Git blob for {name}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def machine_id():
    """This boot of this machine. A stage whose products stay on the local
    disk is only finished on the machine that ran it."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return platform.node()


def load_job(environment=os.environ):
    """What modelpnt's launcher told this run, as (job, out, inputs)."""
    job = read_json(environment["MODELPNT_JOB"])
    if not isinstance(job, dict) or not isinstance(job.get("recipe"), dict):
        raise ValueError("this script is a modelpnt batch recipe: run it with `modelpnt colab run --recipe`")
    return job, Path(environment["MODELPNT_OUT_DIR"]), Path(environment["MODELPNT_INPUT_DIR"])


def ask_cache(action, body, wait_s=SAVE_WAIT_S, environment=os.environ, clock=time.time, sleep=time.sleep):
    """Ask the launcher, which holds the storage token, to restore or save
    a built environment (modelpnt_env_cache.py). Returns its reply, or None
    when the run has no cache. Raises TimeoutError when no reply came in
    time, after telling the launcher to stop."""
    folder = environment.get("MODELPNT_CACHE_DIR")
    if not folder:
        return None
    ident = f"{action}-{int(clock() * 1000)}"
    write_json(Path(folder) / "request.json", dict(body, id=ident, action=action))
    deadline = clock() + wait_s
    while clock() < deadline:
        reply = read_json(Path(folder) / f"reply-{ident}.json")
        if isinstance(reply, dict):
            return reply
        sleep(1)
    # Tell the launcher to stop: what it sends from here on would be read
    # while the next stage is already writing.
    write_json(Path(folder) / "cancel.json", {"id": ident})
    raise TimeoutError(f"the environment cache did not answer a {action} in {wait_s} s")


class Run:
    """One run's output folder, and the stages finished in it."""

    def __init__(self, job, out, clock=time.time, machine=machine_id, work=None, cache=ask_cache):
        # `cache(action, body, wait_s)` is how the launcher is asked.
        self.job = job
        self.recipe = job["recipe"]
        self.out = Path(out)
        # Where the stages build: the process's own folder unless told.
        self.work = Path(work) if work else Path.cwd()
        self.cache = cache
        self.lock = os.environ.get(INSTALL_LOCK, "")
        self.private = self.recipe["output_use"] == "private-study"
        # The folder is chosen by modelpnt. A private-study recipe that
        # finds itself anywhere else stops before writing anything.
        if self.private and PRIVATE_MARK not in self.out.name:
            raise ValueError(f"private-study outputs go under a {PRIVATE_MARK} folder")
        self.clock = clock
        self.machine = machine()
        self.stages = {}

    def name(self, filename):
        """An output's file name. A private-study one carries the mark
        itself, so it is recognised after it leaves its folder. Any other
        use, owner-accepted included, keeps the plain name."""
        return f"{PRIVATE_MARK}-{filename}" if self.private else filename

    def path(self, filename):
        return self.out / self.name(filename)

    def _marker(self, stage):
        return self.out / "stages" / f"{stage}.json"

    def _local_marker(self, stage):
        return self.work / LOCAL_MARKERS / f"{stage}.json"

    def proven(self, stage, key="", shared=False):
        """The stage's marker, if everything it claims can be shown now:
        the same inputs and pins, every output present with its recorded
        hash, and local products only on the machine that made them.
        Anything less and the stage runs again.

        A `shared` stage is also proven by the marker kept beside its
        products: a run under another prefix, in a work folder an earlier
        run built in, has an empty output folder and the very environment
        it needs."""
        marker = self._holds(read_json(self._marker(stage)), key)
        if marker or not shared:
            return marker
        marker = self._holds(read_json(self._local_marker(stage)), key)
        if marker and marker.get("local") and not marker.get("files"):
            # Say so in this run's own folder, which is what gets uploaded.
            write_json(self._marker(stage), dict(marker, reused=True))
            return marker
        return None

    def _holds(self, marker, key):
        if not isinstance(marker, dict) or marker.get("key") != key:
            return None
        for name, digest in marker.get("files", {}).items():
            path = self.out / name
            if not path.is_file() or sha256(path) != digest:
                return None
        local = marker.get("local", [])
        if local and (marker.get("machine") != self.machine or not all(Path(p).exists() for p in local)):
            return None
        if not marker.get("files") and not local:
            return None
        return marker

    def recorded(self, stage):
        """What a stage reported when it last finished in this folder,
        proven or not: facts to repeat, never a reason to skip."""
        marker = read_json(self._marker(stage))
        info = marker.get("info") if isinstance(marker, dict) else None
        return info if isinstance(info, dict) else {}

    def stage(self, stage, work, outputs=(), local=(), key="", cache=(), shared=False):
        """Run a stage unless it is proven finished. `work` returns facts
        worth keeping (timings, memory); `outputs` are file names in the
        output folder, `local` are paths on this machine's disk.

        `shared` says the stage's products depend on `key` alone and on
        nothing of this run's own inputs, so a later run in the same work
        folder on the same machine may use them: its marker is kept beside
        them as well. Only a stage with local products and no outputs can
        be shared.

        `cache` names folders of the work folder that are everything a
        shared stage built. They are restored from the bucket's environment
        cache instead of built when it holds them for this key, and stored
        there after a build."""
        shared = bool(shared or cache) and bool(local) and not outputs
        marker = self.proven(stage, key, shared)
        if marker:
            self.stages[stage] = {"seconds": marker["seconds"], "skipped": True, "info": marker.get("info", {})}
            return self.stages[stage]["info"]
        write_json(self.out / "progress.json", {"stage": stage, "started_unix": self.clock()})
        if not shared:
            return self._run(stage, work, outputs, local, key, [], False)
        # One environment is built at a time on a machine that several runs
        # share. The time spent waiting is the run's own.
        asked = self.clock()
        with held(self.lock):
            waited = round(self.clock() - asked, 3)
            # Whoever held the lock may have built this very environment.
            marker = self.proven(stage, key, shared)
            if marker:
                self.stages[stage] = {"seconds": marker["seconds"], "skipped": True, "info": marker.get("info", {})}
            else:
                self._run(stage, work, outputs, local, key, list(cache), True)
        if waited >= 1:
            self.stages[stage]["waited_s"] = waited
        return self.stages[stage]["info"]

    def adopt(self, stage, key, local, info, seconds=0.0):
        """Record as finished a stage whose products were already on this
        machine when the run began, because its image was built with them
        (prebuilt.py, which decides whether they are the right ones). The
        marker is an ordinary one, so the stage is then proven like any
        other, and stops being so if a product goes missing."""
        marker = {
            "stage": stage, "key": key, "seconds": seconds, "finished_unix": self.clock(), "info": info,
            "files": {}, "local": [str(p) for p in local], "machine": self.machine, "prebuilt": True,
        }
        write_json(self._marker(stage), marker)
        write_json(self._local_marker(stage), marker)

    def _run(self, stage, work, outputs, local, key, cache, shared):
        started = self.clock()
        cached = self._restored(stage, key, cache, local) if cache else None
        info = cached["info"] if cached else (work() or {})
        seconds = round(self.clock() - started, 3)
        missing = [name for name in outputs if not (self.out / name).is_file()]
        if missing:
            raise RuntimeError(f"stage {stage} did not write {', '.join(missing)}")
        marker = {
            "stage": stage, "key": key, "seconds": seconds, "finished_unix": self.clock(), "info": info,
            "files": {name: sha256(self.out / name) for name in outputs},
            "local": [str(p) for p in local], "machine": self.machine if local else "",
        }
        if cached:
            marker["restored"] = True
        write_json(self._marker(stage), marker)
        if shared:
            write_json(self._local_marker(stage), marker)
        self.stages[stage] = {"seconds": seconds, "skipped": bool(cached), "info": info}
        if cached:
            self.stages[stage]["restored"] = True
        elif cache:
            self.stages[stage]["cache"] = self._saved(stage, key, cache, info)
        return info

    def _saved(self, stage, key, cache, info):
        """Offer what the stage built to the cache. Failing to store it
        costs the next runtime a build, never this run its result."""
        try:
            saved = self.cache("save", {"key": self._cache_key(stage, key), "paths": cache, "info": info},
                               SAVE_WAIT_S)
        except TimeoutError:
            return "timeout"
        return (saved or {}).get("state", "off")

    def _cache_key(self, stage, key):
        material = json.dumps([self.recipe["name"], stage, key], sort_keys=True)
        return hashlib.sha256(material.encode()).hexdigest()

    def _restored(self, stage, key, cache, local):
        """The cache's reply if it put the stage's products in place, all
        of them: a hit that leaves a local path missing is not one. A
        restore that never answers ends the stage: its folders may be half
        written, and nothing can safely be built over them."""
        reply = self.cache("restore", {"key": self._cache_key(stage, key), "paths": cache}, RESTORE_WAIT_S)
        if not isinstance(reply, dict) or reply.get("state") != "hit" or not isinstance(reply.get("info"), dict):
            return None
        if not all(Path(p).exists() for p in local):
            return None
        return reply

    def result(self, revisions, extra):
        """result.json: what ran, on what, under which licence and with
        which restriction, whatever the output's file name says."""
        recipe = self.recipe
        outputs = {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(self.out.iterdir())
            if p.is_file() and p.name not in ("progress.json", "status.json", "run.log", self.name("result.json"))
        }
        value = {
            "recipe": recipe["name"], "colab_id": self.job.get("colab_id", ""),
            "output_use": recipe["output_use"], "restriction": recipe.get("restriction", ""),
            "produces": recipe.get("produces", "object-mesh"), "private": self.private,
            "licence": recipe["licence"], "licence_url": recipe["licence_url"], "gated": recipe["gated"],
            "revisions": revisions, "params": recipe.get("params", {}),
            "unverified": recipe.get("unverified", []),
            "stages": {name: stage_summary(s) for name, s in self.stages.items()},
            "outputs": outputs,
        }
        value.update(extra)
        write_json(self.path("result.json"), value)
        return value


def stage_summary(stage):
    """What result.json says of a stage: how long, and whether it ran here,
    was skipped as proven or was restored from the environment cache, and
    for a run on a prebuilt image whether the image's environment was used."""
    summary = {"seconds": stage["seconds"], "skipped": stage["skipped"]}
    summary.update({name: stage[name] for name in ("restored", "cache", "waited_s", "image") if name in stage})
    return summary


def check_gpu(min_vram_gb, torch):
    """The GPU, or an error naming what is missing. Cards are sold by
    decimal gigabytes, so a 24 GB card passes a 24 GB minimum."""
    if not torch.cuda.is_available():
        raise RuntimeError("this recipe needs a CUDA GPU")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < min_vram_gb * 10**9:
        raise RuntimeError(
            f"this recipe needs {min_vram_gb} GB of GPU memory; {properties.name} has "
            f"{properties.total_memory / 10**9:.1f} GB"
        )
    return {"name": properties.name, "total_vram_bytes": properties.total_memory}


def glb_header(path):
    """Whether the file is a whole binary glTF 2 container."""
    path = Path(path)
    with path.open("rb") as source:
        head = source.read(12)
    if len(head) < 12:
        return False
    magic, version, length = struct.unpack("<4sII", head)
    return magic == b"glTF" and version == 2 and length == path.stat().st_size


def validate_glb(path, load=None):
    """Geometry facts read back from the file that was written. Without
    trimesh the geometry is reported as skipped, with the reason."""
    report = {"file": Path(path).name, "bytes": Path(path).stat().st_size, "header_ok": glb_header(path)}
    if not report["header_ok"]:
        raise ValueError("the output is not a complete GLB file")
    if load is None:
        try:
            import trimesh
        except ImportError:
            report["geometry"] = {"skipped": "trimesh is not installed"}
            return report
        load = lambda p: trimesh.load(p, force="mesh")  # noqa: E731
    mesh = load(str(path))
    areas = mesh.area_faces
    report["geometry"] = {
        "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
        "bounds": [[float(v) for v in corner] for corner in mesh.bounds],
        "extents": [float(v) for v in mesh.extents],
        "watertight": bool(mesh.is_watertight),
        "degenerate_faces": int(sum(1 for area in areas if area < 1e-12)),
    }
    if report["geometry"]["vertices"] == 0 or report["geometry"]["faces"] == 0:
        raise ValueError("the output mesh is empty")
    return report


def _render_pyrender(glb, targets, size):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import numpy
    from PIL import Image
    import pyrender
    import trimesh

    loaded = trimesh.load(str(glb))
    scene = pyrender.Scene.from_trimesh_scene(loaded, ambient_light=[0.45, 0.45, 0.45])
    centre, radius = loaded.centroid, max(loaded.extents) * 1.6
    renderer = pyrender.OffscreenRenderer(size, size)
    try:
        for target, degrees in targets:
            angle = numpy.radians(degrees)
            eye = centre + radius * numpy.array([numpy.sin(angle), 0.35, numpy.cos(angle)])
            forward = (centre - eye) / numpy.linalg.norm(centre - eye)
            right = numpy.cross(forward, [0.0, 1.0, 0.0])
            right /= numpy.linalg.norm(right)
            pose = numpy.eye(4)
            pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, numpy.cross(right, forward), -forward, eye
            camera = scene.add(pyrender.PerspectiveCamera(yfov=numpy.pi / 4.0), pose=pose)
            light = scene.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
            colour, _depth = renderer.render(scene)
            scene.remove_node(camera)
            scene.remove_node(light)
            Image.fromarray(colour).save(target)
    finally:
        renderer.delete()
    return {"renderer": "pyrender-egl", "textured": True}


def _render_matplotlib(glb, targets, size):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import trimesh

    mesh = trimesh.load(str(glb), force="mesh")
    # glTF is Y-up; the plot is Z-up. Thin a dense mesh so drawing ends.
    vertices = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    faces = mesh.faces[:: max(1, len(mesh.faces) // 20000)]
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centre, half = (low + high) / 2, (high - low).max() / 2
    for target, degrees in targets:
        figure = pyplot.figure(figsize=(size / 100, size / 100), dpi=100)
        axes = figure.add_subplot(projection="3d")
        axes.add_collection3d(Poly3DCollection(vertices[faces], facecolor=(0.72, 0.72, 0.72), edgecolor="none"))
        for setter, middle in zip((axes.set_xlim, axes.set_ylim, axes.set_zlim), centre):
            setter(middle - half, middle + half)
        axes.view_init(elev=20, azim=degrees)
        axes.set_axis_off()
        figure.savefig(target)
        pyplot.close(figure)
    return {"renderer": "matplotlib", "textured": False,
            "note": "flat grey silhouette of thinned geometry: shape only, not material"}


def render_preview(glb, targets, size=512, renderers=(_render_pyrender, _render_matplotlib)):
    """Turntable frames of the GLB, as (path, azimuth in degrees). Tries a
    textured headless render, then an untextured software one. If neither
    can run, no image is written and the reasons are returned."""
    reasons = []
    for render in renderers:
        try:
            report = render(glb, targets, size)
        except Exception as error:  # any renderer failure is a reason, not a crash
            reasons.append(f"{render.__name__.removeprefix('_render_')}: {type(error).__name__}")
            for target, _ in targets:
                Path(target).unlink(missing_ok=True)
            continue
        report["frames"] = [Path(target).name for target, _ in targets]
        report["tried"] = reasons
        return report
    return {"skipped": "no headless renderer could run", "tried": reasons, "frames": []}


def environment_report():
    """Versions of what actually ran, read from the running process."""
    report = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        report.update(torch=torch.__version__, cuda=torch.version.cuda)
    except ImportError:
        report["torch"] = "not installed"
    return report
