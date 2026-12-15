import unittest

import numpy as np

from integer_groups import Packed, avx2_reference, encode, nibbles, split


class IntegerGroups(unittest.TestCase):
    def test_signed(self):
        x = np.arange(16, dtype=np.uint8)[None, :]
        np.testing.assert_array_equal(split(nibbles(x)), x)
        packed = Packed(nibbles(x), np.array([[255]], dtype=np.uint8), np.ones(1, dtype='<f2'))
        np.testing.assert_array_equal(packed.expand(), np.arange(-8, 8)[None, :][:, (x[0]+8)%16]*15)

    def test_storage(self):
        for k in (512, 2048):
            rows = np.stack([np.zeros(k), np.ones(k), -np.ones(k)])
            for group in (8, 16, 32):
                p = encode(rows, group)
                self.assertEqual(p.bpw(), 4 + 4/group + 16/k)
                np.testing.assert_allclose(p.expand() * p.scale[:, None].astype('f'), rows, atol=0.001)

    def test_extrema(self):
        for k in (512, 2048):
            w = np.repeat(np.arange(-120, 106, dtype=np.int8)[:, None], k, axis=1)
            for a in (-127, 0, 127):
                x = np.full(k, a, dtype=np.int8)
                np.testing.assert_array_equal(avx2_reference(w, x), w.astype('i') @ x.astype('i'))
            with self.assertRaises(ValueError):
                avx2_reference(w, np.full(k, -128, dtype=np.int8))

    def test_invalid(self):
        for x in (np.zeros((2, 17)), np.full((2, 512), np.inf)):
            with self.assertRaises(ValueError):
                encode(x, 16)
