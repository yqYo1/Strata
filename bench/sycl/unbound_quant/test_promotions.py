import unittest
from types import SimpleNamespace

import torch
from promotions import ARMS, MASK, PARTS, Promotions, bit


class TestPromotions(unittest.TestCase):
    def test_prefix_pairs(self):
        self.assertEqual(ARMS[:2], ("teacher", "gguf"))
        for i in range(1, 5):
            self.assertEqual(MASK[ARMS[i]] ^ MASK[ARMS[i+4]], 4)
        self.assertEqual([sum(bit(l, p) == flag for l in range(40) for p in PARTS)
                          for flag in (1, 2, 4)], [10, 10, 1])

    def test_selection(self):
        for l in range(40):
            for p in PARTS:
                early = l < 10
                last = l == 39
                expected = {
                    "gguf": False,
                    "gate": early and p == "gate",
                    "up": early and p == "up",
                    "early": early and p != "down",
                    "last": last and p == "gate",
                    "both_gates": (early or last) and p == "gate",
                    "mixed": (early and p == "up") or (last and p == "gate"),
                    "trunk": (early and p != "down") or (last and p == "gate"),
                }
                for arm, selected in expected.items():
                    w = torch.arange(4.).reshape(2, 1, 2)
                    obj = SimpleNamespace(index=l, arm=arm, source={p: (None, w)}, parts={p: -w})
                    out = Promotions.linear(obj, p, 1, torch.ones(1, 2))
                    self.assertEqual(out.item(), -5 if selected else 5, (arm, l, p))
