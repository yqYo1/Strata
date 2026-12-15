import math
import unittest

import torch

from distributions import gates, measures, summarize


class Scores(unittest.TestCase):
    def test_direction_and_labels(self):
        p = torch.tensor([[.5, .25, .1, .07, .05, .03]], dtype=torch.double)
        q = torch.tensor([[.01, .2, .25, .2, .2, .14]], dtype=torch.double)
        y = torch.tensor([1])
        ref = summarize(measures(p.log(), p.log(), y))
        out = summarize(measures(p.log(), q.log(), y))
        self.assertAlmostEqual(ref["ppl"], 4)
        self.assertAlmostEqual(out["ppl"], 5)
        self.assertAlmostEqual(out["kl"], sum(a*math.log(a/b) for a, b in zip(p[0].tolist(), q[0].tolist())))
        self.assertLess(out["js"], math.log(2))
        self.assertEqual(out["top5"], 0)
        self.assertTrue(all(gates(ref, ref).values()))
        self.assertFalse(any(gates(ref, out).values()))
