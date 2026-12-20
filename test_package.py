"""Standard library checks. No credentials, downloads, GPU or interpreter setup."""
import configparser
import json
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
            for pin in ("build", "a" * 64):
                folder = generate(pin, root=Path(tmp))
                recipe = configparser.ConfigParser(interpolation=None)
                recipe.read(folder / "recipe.ini", encoding="utf-8")
                self.assertEqual(recipe["pins"]["native_pack"], pin)
                self.assertNotIn("runpod_image", recipe["batch"])
                self.assertEqual("fetch" in recipe, pin != "build")
                for script in recipe["batch"]["support"].split(","):
                    path = folder / script.strip()
                    self.assertEqual(path.parent, folder)
                    compile(path.read_bytes(), str(path), "exec")

    def test_refresh_rejects_unpinned(self):
        with self.assertRaises(ValueError):
            refresh.assemble(Path("."), "HEAD", False)
