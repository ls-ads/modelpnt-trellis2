import unittest

import torch

from engines import explicit_stream
from structure_tail import LENGTHS, SCHEDULES, replay, switch_at


class TailTests(unittest.TestCase):
    def test_euler_step_selection(self):
        grid = [i/12 for i in range(12, -1, -1)]
        self.assertEqual(len(SCHEDULES), 12)
        for n in (0, *LENGTHS):
            tail = switch_at(grid, n)
            self.assertEqual(len(tail), n)
            self.assertEqual(tail, set(grid[-n-1:-1]))
            self.assertNotIn(0., tail)
        for times, n in ((grid, 3), (grid[:-1], 2), (grid[:3]+grid[2:-1], 1),
                         ([1.]*12+[0.], 8)):
            with self.assertRaises(ValueError):
                switch_at(times, n)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_replay_preserves_predictions(self):
        with torch.no_grad(), explicit_stream(torch):
            x = torch.arange(16, device="cuda", dtype=torch.float32)
            fn = replay(lambda a, b: a*b + 1, (x, x))
            pos = fn(x, x)
            neg = fn(x, -x)
            self.assertTrue(torch.equal(pos, x*x + 1))
            self.assertTrue(torch.equal(neg, 1-x*x))
            for bad in (x.half(), x[:1], x.cpu()):
                with self.assertRaises(ValueError):
                    fn(x, bad)
            with self.assertRaises(ValueError):
                fn(x)
