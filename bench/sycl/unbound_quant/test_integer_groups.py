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


class DeviceLayouts(unittest.TestCase):
    def test_fixed_payload(self):
        from integer_groups import pack_fixed, unpack_fixed

        for k in (512, 2048):
            w = np.random.default_rng(k).normal(size=(16, k))
            p = encode(w, 8, share_tail=True)
            payload = pack_fixed(p)
            self.assertEqual(payload.shape, (16, k*144//256))
            self.assertEqual(unpack_fixed(payload).scale.tobytes(), p.scale.tobytes())
            np.testing.assert_array_equal(unpack_fixed(payload).expand(), p.expand())
            p.gains[0, -1] = 0x12
            with self.assertRaises(ValueError):
                pack_fixed(p)

    def test_all_gains_and_codes(self):
        from integer_groups import avx2_deferred, xe2_dot, xe2_pack, xe2_vnni

        # All 256 combinations with neighbors that expose byte carries.
        for k in (512, 2048):
            codes = np.tile(np.arange(16, dtype=np.uint8), (16, k//16))
            gains = np.broadcast_to(np.arange(16, dtype=np.uint8)[:, None], (16, k//8))
            p = Packed(nibbles(codes), nibbles(gains), np.ones(16, dtype='<f2'))
            words, factors = xe2_pack(p)
            self.assertEqual(words.nbytes + factors.nbytes, 288*k//32)
            vnni = xe2_vnni(words, factors)
            expected = p.expand()
            recovered = vnni.view('i1').reshape(-1, 8, 16, 4).transpose(2, 0, 1, 3).reshape(16, k)
            np.testing.assert_array_equal(recovered, expected)
            a = np.random.default_rng(k).integers(-127, 128, (8, k), dtype='i1')
            a[0], a[1] = 127, -127
            ref = expected.astype('i') @ a.astype('i').T
            np.testing.assert_array_equal(xe2_dot(vnni, a), ref)
            for idx, x in enumerate(a):
                np.testing.assert_array_equal(avx2_deferred(p, x), ref[:, idx])


class GgufSource(unittest.TestCase):
    def test_q4k_scale_and_minimum(self):
        from comparison import q4_k

        block = bytearray(144)
        block[:4] = np.array([0.5, 0.25], dtype='<f2').tobytes()
        block[4:16] = bytes([0xc1, 0, 0, 0, 0x82, 0, 0, 0, 0x43, 0, 0, 0])
        block[16:48] = bytes([0x56]*32)
        block[80:112] = bytes([0xe2]*32)
        expected = np.zeros((1, 8, 32))
        expected[0, 0] = 0.5*1*6 - 0.25*2
        expected[0, 4] = 0.5*51*2 - 0.25*36
        np.testing.assert_array_equal(q4_k(block), expected)
