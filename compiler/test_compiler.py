"""Run on Colab, including before a CUDA build is attempted."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import adapter
from profiles import Profile, digest, verify_file


class Contract(unittest.TestCase):
    def test_pin_and_profiles(self):
        self.assertRegex(adapter.REVISION, r"^[0-9a-f]{40}$")
        base = Profile()
        base.verify("NVIDIA A100-SXM4-40GB", 8, 0)
        for args in [dict(batch=0), dict(batch=3), dict(precision="int8"), dict(level=6),
                     dict(workspace_mib=0), dict(sm=75, precision="bf16")]:
            with self.assertRaises(ValueError):
                Profile(**args)
        with self.assertRaises(ValueError):
            base.verify("NVIDIA L4", 8, 9)
        with self.assertRaises(ValueError):
            base.verify("NVIDIA A100", 8, 6)
        Profile(gpu="L4", sm=89).verify("NVIDIA L4", 8, 9)

    def test_artifact_separation(self):
        ids = {Profile(batch=batch, precision=p).identity(dict(driver=d))
               for p in ("fp32", "fp16", "bf16") for d in ("a","b") for batch in (1,2,4,8,16,32)}
        self.assertEqual(len(ids), 36)

    def test_pin_mismatch(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"file"
            p.write_bytes(b"test")
            expected = digest(p)
            verify_file(p, expected)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_file(p, expected)

    def test_graph_validation(self):
        import torch
        from engines import compare
        ref = torch.tensor([[1., 2.], [1., 2.]])
        self.assertEqual(compare(torch, ref, ref)["relative_l2_max"], 0.)
        bad = ref.clone()
        bad[0] *= -1
        self.assertLess(compare(torch, bad, ref)["cosine_min"], 0.)
        with self.assertRaises(ValueError):
            compare(torch, ref*float("nan"), ref)

    def test_neighborhood(self):
        import sparse
        import torch
        xyz = torch.tensor([[[0, 0, 0], [0, 0, 1]], [[0, 0, 1], [0, 0, 0]]], device="cuda")
        indices = sparse.neighborhood(xyz)
        self.assertEqual(indices[:, :, 13].tolist(), [[0, 1], [0, 1]])
        self.assertEqual(indices[:, :, 14].tolist(), [[1, 2], [2, 0]])
        self.assertEqual(indices[:, :, 12].tolist(), [[2, 0], [1, 2]])
        self.assertEqual(indices[:, :, 0].tolist(), [[2, 2], [2, 2]])
        with self.assertRaises(ValueError):
            sparse.neighborhood(xyz*0)

    def test_children(self):
        import expand
        import torch
        xyz = torch.tensor([[[0, 1, 2], [3, 4, 5]]], device="cuda")
        flags = torch.zeros(1, 2, 8, dtype=torch.bool, device="cuda")
        flags[0, 0, [1, 4]] = True
        flags[0, 1, 7] = True
        rows, coords = expand.child_table(xyz, flags)
        self.assertEqual(rows.tolist(), [[1, 4, 15]])
        self.assertEqual(coords.tolist(), [[[1, 2, 4], [0, 2, 5], [7, 9, 11]]])
        with self.assertRaises(ValueError):
            expand.child_table(xyz, flags & False)

    def test_segments(self):
        for args in (dict(first=29, count=2), dict(first=-1), dict(stage=4), dict(tokens=0)):
            with self.assertRaises(ValueError):
                Profile(**args)

    def test_manifest(self):
        definition = json.loads(Path(__file__).with_name("model.json").read_bytes())
        self.assertEqual(definition["revision"], adapter.REVISION)
        self.assertEqual(definition["model"], adapter.MODEL)
        self.assertFalse(definition["redistribute_weights"])


if __name__ == "__main__":
    unittest.main()
