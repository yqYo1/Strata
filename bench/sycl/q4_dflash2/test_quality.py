import math
from pathlib import Path
import tempfile
import unittest

from quality import HEADER, COUNT, forced, offsets, compare_logits


class Quality(unittest.TestCase):
    def test_matched_hidden(self):
        from rows import simulate_q81
        h = [127., 0.5, -0.5, 1.5] + [0.]*60
        self.assertEqual(simulate_q81(h), [127., 1., -1., 2.] + [0.]*60)
        self.assertEqual(simulate_q81(h, True), [127., 0., 0., 2.] + [0.]*60)

    def test_q8_layouts(self):
        from rows import unpack
        import struct
        for kind, header in ((8, "<e"), (9, "<exx")):
            blob = struct.pack(header, 0.5) + bytes([253, 1] * 16)
            self.assertEqual(list(unpack(blob, kind)), [-1.5, 0.5]*16)
        data = struct.pack("<f256b16h", -0.25, *([2, -1]*128), *([8]*16))
        self.assertEqual(list(unpack(data, 15)), [-0.5, 0.25]*128)
        with self.assertRaises(RuntimeError):
            list(unpack(data[:-1]+b"X", 15))

    def test_q4_superblock(self):
        from rows import unpack
        import struct
        # First and fifth subblocks use the low and high six-bit metadata.
        scales = bytes([0x81, 0, 0, 0, 0x43, 0, 0, 0, 0x54, 0, 0, 0])
        block = struct.pack("<ee", 0.5, 1.0) + scales + bytes([0x32]*128)
        values = list(unpack(block, 12))
        self.assertEqual(values, [-2.0]*32 + [0.0]*96 + [15.0]*32 + [0.0]*96)

    def test_q6_superblock(self):
        from rows import unpack
        import struct
        block = bytes([0x32]*64 + [0x65]*64 + [0xe4]*64 + [254]*16) + struct.pack("<e", 0.25)
        expected = [15, 7, -1.5, -9.5, 13.5, 5.5, -3, -11]
        self.assertEqual(list(unpack(block, 14)), [v for v in expected for _ in range(32)])
        with self.assertRaises(RuntimeError):
            list(unpack(block[1:], 14))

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
