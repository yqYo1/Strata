import unittest
import numpy as np
from batch_quant import fixed_rows
from integer_groups import encode, pack_fixed, unpack_fixed


class Batch(unittest.TestCase):
    def test_reference(self):
        for k in (512, 2048):
            x = np.random.default_rng(k).normal(size=(37, k)).astype('f')
            x[0] = 0
            x[1] = -0.25
            x[2] *= 0.00001
            x[3:, -64:] *= 3
            original = unpack_fixed(pack_fixed(encode(x, 8, share_tail=True)))
            np.testing.assert_array_equal(fixed_rows(x), original.expand()*original.scale[:, None].astype('f'))

    def test_calibration(self):
        from calibrated import calibrated_codes, importance
        for k in (512, 2048):
            w = np.random.default_rng(k).normal(size=(6, k)).astype('f')
            w[0] = 0
            h = importance(np.stack([w[1]**2, w[0]]), np.array([1, 0]))
            np.testing.assert_allclose(h[0], h[1], rtol=1e-6)
            q, s = calibrated_codes(w, h)
            self.assertTrue(np.all((q >= -120) & (q <= 105)))
            np.testing.assert_array_equal(s, s.astype('e'))
            np.testing.assert_array_equal(q[0], 0)
            for row in q:
                for j in range(0, k, 8):
                    if j >= k-64 and j % 16:
                        continue
                    x = row[j:j+(16 if j >= k-64 else 8)].astype(int)
                    self.assertTrue(any(np.all((x % g == 0) & (x >= -8*g) & (x <= 7*g))
                                        for g in range(1, 16)))
