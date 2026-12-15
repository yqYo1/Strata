import unittest
import numpy as np
import x2a


class TestX2A(unittest.TestCase):
    def test_blocks(self):
        rng = np.random.default_rng(570)
        w = rng.normal(size=(16, 512)).astype('f')
        w[0] = 0
        x = rng.normal(size=(4, 512)).astype('f')
        x[0] = 0
        eye = np.eye(128, dtype='f')
        h = x2a.transform(eye)
        np.testing.assert_allclose(h @ h.T, eye, atol=1e-6)
        for rotate in (True, False):
            a, sd = x2a.activation(x, rotate)
            for bits in (4, 5):
                packet = x2a.encode(w, bits, rotate)
                fields = x2a.planes(*packet, bits)
                self.assertEqual(sum(v.nbytes for v in fields if v is not None), w.size//128*(70 if bits==4 else 86))
                for src, dst in zip(packet, x2a.restore(fields)):
                    np.testing.assert_array_equal(src, dst)
                q, u, d = packet
                self.assertTrue((u>=1).all() and (u<=127).all() and (d>0).all())
                c = (q.astype('i2')*u[..., None]).reshape(w.shape)
                scale = d.astype('f').reshape(len(w), -1)
                got = x2a.product(a, sd, c, scale)
                ref = np.zeros_like(got)
                z = 1 << (bits-1)
                for b in range(4):
                    v = a[:, b*128:(b+1)*128].astype('i').reshape(-1, 4, 32)
                    raw = q[b::4].astype('i')+z
                    dots = (v[:, None]*raw).sum(-1)-z*v.sum(-1)[:, None]
                    ref += (dots*u[b::4]).sum(-1).astype('f')*(sd[:, b, None]*scale[:, b])
                np.testing.assert_array_equal(got.view('u4'), ref.view('u4'))
                self.assertLess(np.linalg.norm(got-x@w.T)/np.linalg.norm(x@w.T), .16)

    def test_planes(self):
        for bits in (4, 5):
            q = (np.arange(128)%(1<<bits)-(1<<(bits-1))).astype('i1').reshape(1, 4, 32)
            np.testing.assert_array_equal(x2a.restore(x2a.planes(q, None, None, bits))[0], q)

class FeedbackTest(unittest.TestCase):
    def test_dense_solution(self):
        import feedback
        rng = np.random.default_rng(42)
        k = 256
        x = rng.standard_normal((k, 7)).astype('f')
        x[:, -1] = x[:, 1]
        ridge = .1
        direction = feedback.directions(x, ridge)
        for j in [0, 12, 127, 128, 255]:
            suffix = x[j:].astype('d')
            truth = np.linalg.solve(suffix.T@suffix+ridge*np.eye(7), suffix[0])
            np.testing.assert_allclose(direction[j], truth, atol=1e-6)
        w = rng.standard_normal((5,k)).astype('f')
        u = np.full((5,8), 10, 'u1')
        d = np.full((5,2), .03, 'f')
        first, second = feedback.optimize(w,x,u,d,8,ridge,direction)
        # Independently minimize the dense Hessian quadratic after each
        # fixed column and round the next coefficient on the same grid.
        h = x.astype('d')@x.astype('d').T + ridge*np.eye(k)
        oracle = np.zeros_like(w, dtype='d')
        for j in range(k):
            corr = np.linalg.solve(h[j:,j:], h[j:,:j]@(w[:,:j]-oracle[:,:j]).T)[0]
            oracle[:,j] = np.rint((w[:,j]+corr)/.3).clip(-8,7)*.3
        np.testing.assert_array_equal(first, np.rint(oracle/.3))
        def cost(q):
            err = w-.3*q
            return np.square(err@x).sum(1)+ridge*np.square(err).sum(1)
        self.assertTrue((cost(second)<=cost(first)+1e-6).all())
