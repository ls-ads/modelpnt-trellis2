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

    def test_paired_guidance(self):
        params = dict(guidance_interval=[.6, 1.], guidance_strength=7.5, guidance_rescale=.7)
        config = dict(params=params, args=dict(sigma_min=1e-5))
        features = torch.arange(1., 13.).reshape(2, 2, 3)
        x = features.flip(-1)
        calls = []

        def predict(context):
            calls.append(context)
            return context.square() + 3

        for t in (.6, .9, 1.):
            serial = guided(predict, features, x, t, config)
            calls.clear()
            paired = guided(predict, features, x, t, config, paired=True)
            self.assertEqual(len(calls), 1)
            torch.testing.assert_close(calls[0][:2], features)
            torch.testing.assert_close(calls[0][2:], torch.zeros_like(features))
            torch.testing.assert_close(paired, serial)

        calls.clear()
        guided(predict, features, x, .59, config, paired=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].shape, features.shape)
        with self.assertRaises(ValueError):
            guided(lambda c: c[:2], features, x, .9, config, paired=True)
