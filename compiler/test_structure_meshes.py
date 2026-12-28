import unittest

import torch

from structure_meshes import ROUTES, cases_for


class MeshInputs(unittest.TestCase):
    def setUp(self):
        self.features = torch.zeros(2,1029,1024)
        self.features[1].fill_(1)
        self.ref = torch.zeros(2,32,32,32, dtype=torch.bool)
        self.ref[:, 0] = True
        self.grids = {tag:self.ref.clone() for tag in ROUTES}

    def cases(self):
        return cases_for(self.grids, self.features, self.ref, "cpu")

    def test_matched_inputs(self):
        tag = "trt_photos"
        self.grids[tag][1,0,0,0] = False
        cases = self.cases()
        self.assertEqual(len(cases), 18)
        for case in cases:
            i = case["index"]
            self.assertEqual(case["coords"].shape[1], 1023 if i == 1 and case["backend"] == tag else 1024)
            self.assertEqual(case["features"].data_ptr(), self.features[i].data_ptr())

    def test_reference_change(self):
        self.grids["native_serial"][0,0,0,0] = False
        with self.assertRaises(ValueError):
            self.cases()

    def test_bad_grids(self):
        for item in (torch.zeros_like(self.ref), torch.ones_like(self.ref),
                     self.ref.float(), self.ref[:1]):
            self.grids["onnx_guidance"] = item
            with self.assertRaises(ValueError):
                self.cases()
        del self.grids["onnx_guidance"]
        with self.assertRaises(ValueError):
            self.cases()
