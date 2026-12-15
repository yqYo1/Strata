from itertools import product
import unittest

import numpy as np

from gain_path import _path, encode_path, expand, offsets
from integer_groups import unpack_fixed


class Paths(unittest.TestCase):
    def test_minimum(self):
        rng=np.random.default_rng(305)
        for size in (8,16):
            x=rng.normal(0,38,32)
            h=rng.uniform(.5,2,32)
            scratch=np.zeros(4,'u1')
            for mode in (0,1,2):
                got=_path(x,h,0,size,1.,mode,np.zeros((4,2),'i'),scratch)
                costs=np.zeros((32//size,2,16))
                for j in range(len(costs)):
                    xs=x[j*size:(j+1)*size]
                    for s,g in product(range(2),range(1,16)):
                        add=(0,s*(g//2),g//2)[mode]
                        q=np.clip(np.rint((xs-add)/g),-8,7)
                        costs[j,s,g]=np.dot((xs-(q*g+add))**2,h[j*size:(j+1)*size])
                def score(path):
                    return sum(costs[j,0 if j==0 else path[j-1]%2,g] for j,g in enumerate(path))
                want=min(score(p) for p in product(range(1,16),repeat=len(costs)))
                self.assertAlmostEqual(got,want)
                self.assertAlmostEqual(score(scratch[::size//8]),want)

    def test_tail(self):
        gains=np.array([[7,7,6,6,2,2,5,5]],'u1')
        np.testing.assert_array_equal(offsets(gains,1),[[0,0,3,3,0,0,0,0]])
        for k in (512,2048):
            w=np.random.default_rng(k).normal(size=(4,k)).astype('f')
            w[0]=0
            data=encode_path(w,np.ones((2,k),'f'),1)
            p=unpack_fixed(data)
            self.assertEqual(data.nbytes*8,4.5*w.size)
            self.assertEqual(float(np.abs(expand(p,1)[0]).max()),0.)
            self.assertTrue(np.isfinite(p.scale).all())

    def test_streaming(self):
        from gain_path import path_codes
        for k in (512,2048):
            rng=np.random.default_rng(k)
            w=rng.normal(size=(20,k)).astype("f")
            w[0]=0
            h=rng.uniform(.125,8,(4,k)).astype("f")
            for mode in (0,1,2):
                p=unpack_fixed(encode_path(w,h,mode))
                codes,scale=path_codes(w,h,mode)
                np.testing.assert_array_equal(codes,expand(p,mode))
                np.testing.assert_array_equal(scale,p.scale)
