"""Scheduling checks run inside the modelpnt Colab bundle."""
import unittest
import torch

from structure_routes import evolve


class ScheduleTest(unittest.TestCase):
    def test_shapes_and_order(self):
        config = dict(args=dict(sigma_min=1e-5),
                      params=dict(guidance_interval=[.6,1.], guidance_rescale=.7, guidance_strength=7.5))
        noise = torch.arange(1.,13.).reshape(2,2,3)
        features = noise.flip(1)
        times = (1., .6, .4, 0.)
        calls = []

        def predict(x, t, cond):
            self.assertEqual(x.shape, cond.shape)
            calls.append(x.shape[0])
            return x*.25 + cond*t

        ref = evolve(predict, noise, features, times, config, "serial")
        self.assertEqual(calls, [1]*10)
        calls.clear()
        paired = evolve(predict, noise, features, times, config, "guidance")
        self.assertEqual(calls, [2,2,1]*2)
        torch.testing.assert_close(paired, ref)
        calls.clear()
        photos = evolve(predict, noise, features, times, config, "photos")
        self.assertEqual(calls, [2]*5)
        torch.testing.assert_close(photos, ref)
        with self.assertRaises(ValueError):
            evolve(predict, noise, features, times, config, "unexpected")
        with self.assertRaises(ValueError):
            evolve(predict, noise[:1], features, times, config, "photos")
