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
