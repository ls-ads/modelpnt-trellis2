import unittest
import torch

from geometry import guided


class GuidanceTest(unittest.TestCase):
    def test_schedule(self):
        params = dict(guidance_interval=[.6, 1.], guidance_strength=2., guidance_rescale=0.)
        config = dict(params=params, args=dict(sigma_min=0.))
        y = torch.tensor([[1., 2., 3.]])
        x = torch.zeros_like(y)
        calls = []

        def predict(features):
            calls.append(features)
            return features

        torch.testing.assert_close(guided(predict, y, x, .5, config), y)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(guided(predict, y, x, .6, config), 2*y)
        self.assertEqual(len(calls), 3)
        params["guidance_rescale"] = .5
        torch.testing.assert_close(guided(predict, y, x, 1., config), 1.5*y)
        params["guidance_strength"] = 0.
        torch.testing.assert_close(guided(predict, y, x, .7, config), x)
