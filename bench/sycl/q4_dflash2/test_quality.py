import math
from pathlib import Path
import tempfile
import unittest

from quality import HEADER, COUNT, forced, offsets, compare_logits


class Quality(unittest.TestCase):
    def test_eviction_replay(self):
        from natural import replay_cache
        swaps = [(0, 2, 1, 0, 100), (1, 2, 1, 1, 80), (0, 1, 2, 0, 100)]
        self.assertEqual(replay_cache(swaps, 1), (0, 0, 280))
        self.assertEqual(replay_cache(swaps, 2), (1, 100, 380))
        with self.assertRaises(RuntimeError):
            replay_cache(swaps + [(0, 2, 1, 0, 99)], 2)

    def test_layer_inputs(self):
        from natural import first_layer, layer_inputs
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "layers"
            path.write_text("".join(f"{8+i//40} {i%40} 7 {i:016x} {4:016x} a b\n" for i in range(80)))
            a = layer_inputs(path, [7, 7])
            b = a.copy()
            b[41] = (7, 0, 4)
            b[43] = (7, 43, 3)
            self.assertEqual(first_layer(a, b), {"activation": (1, 1), "ids": (1, 3)})
            b[40] = (6, 0, 0)
            self.assertEqual(first_layer(a, b), {"width": (1, 0)})
            with self.assertRaises(RuntimeError):
                layer_inputs(path, [7, 8])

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

    def test_natural_first_divergence(self):
        from natural import inspect_rows, difference
        import struct
        with tempfile.TemporaryDirectory() as root:
            captures = []
            row = dict(read_tokens=13, drafts_accepted=1, drafts_offered=1)
            for i in (0, 1):
                p = Path(root) / str(i)
                prefix = HEADER.pack(0x53474F4C, 1, 2, 0, 1) + bytes(8)
                live = HEADER.pack(0x53474F4C, 2, 2, 1, 12)
                p.write_bytes(prefix + live + struct.pack("<ffff", 2, i, 1, 2-2*i))
                with self.assertRaises(RuntimeError):
                    offsets(p, row, 2, 2)
                pos = offsets(p, row, 2, 2, natural=True)
                captures.append((p, inspect_rows(p, pos, 2)[0]))
            diff = difference(*captures, 2)
            self.assertEqual(diff["logits"][0], 0)
            self.assertEqual(diff["argmax"][0], 1)
            self.assertEqual(diff["argmax"][-2:], [1., 1.])
            self.assertNotIn("logits", difference(captures[0], captures[0], 2))

    def test_natural_terminal_matches(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "rows"
            p.write_bytes(HEADER.pack(0x53474F4C, 4, 2, 0, 8) + bytes(32))
            row = dict(read_tokens=9, drafts_accepted=2, drafts_offered=3)
            self.assertEqual(offsets(p, row, 2, 1, natural=True), [(24, 4, 0)])
            with self.assertRaises(RuntimeError):
                offsets(p, row, 2, 1)
            for accepted in (0, 4):
                with self.assertRaises(RuntimeError):
                    offsets(p, dict(row, drafts_accepted=accepted), 2, 2, natural=True)
