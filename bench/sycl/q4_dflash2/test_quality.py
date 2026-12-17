import math
from pathlib import Path
import tempfile
import unittest

from quality import HEADER, COUNT, forced, offsets, compare_logits


class Quality(unittest.TestCase):
    def test_full_distribution(self):
        same = compare_logits([1., 2.], [11., 12.], 0)
        self.assertAlmostEqual(same[0], 0.)
        self.assertAlmostEqual(same[1], 0.)
        kl, tv, flip, a, b, h1, h2 = compare_logits([math.log(3), 0.], [0., math.log(3)], 1)
        self.assertAlmostEqual(kl, .5 * math.log(3))
        self.assertAlmostEqual(tv, .5)
        self.assertEqual((flip, h1, h2), (1, 0, 1))
        self.assertAlmostEqual(a, math.log(4))
        self.assertAlmostEqual(b, math.log(4/3))
        with self.assertRaises(RuntimeError):
            compare_logits([float("nan"), 1.], [1., 2.], 1)

    def test_committed_rows(self):
        self.assertEqual(len(list(forced())), COUNT)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rows"
            row = dict(read_tokens=9, drafts_accepted=1, drafts_offered=2)
            data = HEADER.pack(0x53474F4C, 3, 2, 0, 8) + bytes(24)
            last = HEADER.pack(0x53474F4C, 1, 2, 1, 10) + bytes(8)
            path.write_bytes(data + last)
            self.assertEqual(offsets(path, row, 2, 3), [(24, 3, 0), (32, 3, 1), (72, 1, 0)])
            for bad in (data + last[:-1], data + data, last):
                path.write_bytes(bad)
                with self.assertRaises(RuntimeError):
                    offsets(path, row, 2, 3)
