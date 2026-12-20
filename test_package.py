"""Standard library checks. No credentials, downloads, GPU or interpreter setup."""
import configparser
import json
import hashlib
import zipfile
import unittest
from pathlib import Path

import refresh


class TestPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((refresh.ROOT / "modelpnt.json").read_text("utf-8"))
        cls.listing = json.loads((refresh.ROOT / "registry.json").read_text("utf-8"))
        cls.config = configparser.ConfigParser(interpolation=None)
        cls.config.read(refresh.ROOT / refresh.ENTRY, encoding="utf-8")

    def test_allowlist_and_provenance(self):
        model = self.model
        self.assertRegex(model["source"]["commit"], r"^[0-9a-f]{40}$")
        names = set(refresh.BASE) | {"modelpnt.json", "registry.json"}
        if model["native_build_tools"]:
            names.update(refresh.OPTIONAL)
        files = {n: (refresh.ROOT / n).read_bytes() for n in names}
        self.assertEqual(refresh.checksums(files), (refresh.ROOT / "SHA256SUMS").read_bytes())
        self.assertEqual(model["checkpoint"], dict(self.config["recipe"]))
        self.assertEqual(model["variants"]["512"], refresh.ENTRY)
        self.assertFalse(model["policy"]["hosted_execution"])
        self.assertFalse(model["policy"]["commercial"])
        for key, value in model["runtime"].items():
            self.assertEqual(self.config["pins"][key], value)

    def test_recipe_files(self):
        batch = self.config["batch"]
        scripts = [batch["entry"]] + batch["support"].split(",")
        for script in scripts:
            path = (refresh.ROOT / refresh.RECIPE / script.strip()).resolve()
            self.assertIn(path.relative_to(refresh.ROOT).as_posix(), refresh.BASE)
            compile(path.read_bytes(), str(path), "exec")
        self.assertEqual(self.config["params"]["background"], "alpha-only")
        self.assertEqual(self.config["params"]["session_pipeline"], "resident")
        self.assertEqual(set(self.config["fetch"]), {"dino/config.json", "dino/preprocessor_config.json",
                                                     "dino/model.safetensors"})

    def test_listing(self):
        info = self.listing
        self.assertEqual(set(info), set("name version title description license restricted inputs outputs".split()))
        self.assertTrue(info["restricted"])
        self.assertEqual(info["name"], self.config["recipe"]["name"])
        self.assertEqual(info["version"], self.model["version"])
        for role in ["inputs", "outputs"]:
            self.assertEqual(info[role][0], self.config["batch"][role].split(",")[0])

    def test_native_variant(self):
        import runpy
        import tempfile
        if not self.model["native_build_tools"]:
            self.assertFalse(any((refresh.ROOT / name).exists() for name in refresh.OPTIONAL))
            return
        generate = runpy.run_path(str(refresh.ROOT / refresh.OPTIONAL[0]))["generate"]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "native-pack.zip"
            target = dict(abi="cpython-310-x86_64-linux-gnu", platform="linux-x86_64", python="3.10.18",
                          gpu="NVIDIA GeForce RTX 4090", cc=[8, 9], cuda="12.4", cxx11=False,
                          driver="595.112.07", libc=["glibc", "2.39"], torch="2.6.0+cu124")
            digest = hashlib.sha256(json.dumps(dict(self.config["pins"]), sort_keys=True).encode()).hexdigest()
            with zipfile.ZipFile(archive, "w") as fixture:
                fixture.writestr("manifest.json", json.dumps(dict(fingerprint=dict(
                    version=1, pins_sha256=digest, target=target))))
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                generate("0"*64, root=Path(tmp), pack=archive)
            for pin, parallel, qualify in (("build", False, False), (sha, False, False), (sha, True, False),
                                           (sha, True, True)):
                folder = generate(pin, root=Path(tmp), pack=archive if pin != "build" else None,
                                  parallel=parallel, qualify_cuda124=qualify)
                recipe = configparser.ConfigParser(interpolation=None)
                recipe.read(folder / "recipe.ini", encoding="utf-8")
                self.assertEqual(recipe["pins"]["native_pack"], pin)
                self.assertEqual(recipe["params"].get("native_install", "serial"), "parallel" if parallel else "serial")
                self.assertEqual(recipe["params"].get("native_driver_policy", "exact"), "cuda124" if qualify else "exact")
                self.assertEqual((folder / "native_driver.py").is_file(), qualify)
                if pin != "build":
                    self.assertEqual(recipe["params"]["native_python"], target["python"])
                    self.assertEqual(recipe["params"]["native_driver"], target["driver"])
                self.assertNotIn("runpod_image", recipe["batch"])
                self.assertEqual("fetch" in recipe, pin != "build")
                for script in recipe["batch"]["support"].split(","):
                    path = folder / script.strip()
                    self.assertEqual(path.parent, folder)
                    compile(path.read_bytes(), str(path), "exec")

    def test_source_bundle_is_deterministic_and_excludes_local_artifacts(self):
        import tempfile
        from unittest.mock import patch
        names = set(refresh.BASE + refresh.OPTIONAL) | {"SHA256SUMS", "modelpnt.json", "registry.json"}
        files = {name: (refresh.ROOT / name).read_bytes() for name in names}
        with tempfile.TemporaryDirectory() as tmp, patch.object(refresh, "assemble", side_effect=lambda *a, **k: files.copy()):
            first, second = Path(tmp) / "one.zip", Path(tmp) / "two.zip"
            self.assertEqual(refresh.bundle(None, None, first), refresh.bundle(None, None, second))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(set(archive.namelist()), names | {"README.md", "refresh.py", "test_package.py"})
                self.assertIsNone(archive.testzip())
            with self.assertRaises(FileExistsError):
                refresh.bundle(None, None, first)
            files["modelpnt.json"] = b"changed"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                refresh.bundle(None, None, Path(tmp) / "bad.zip")

    def test_refresh_rejects_unpinned(self):
        with self.assertRaises(ValueError):
            refresh.assemble(Path("."), "HEAD", False)
