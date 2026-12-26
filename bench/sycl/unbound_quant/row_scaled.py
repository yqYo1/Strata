"""Offline reference for the fork's row_int arithmetic. No packed inference dispatch."""
import numpy as np
from numba import njit, prange
import torch

from full_weights import PARTS, check


def rotate(x, sign):
    y = x * sign
    span = 1
    while span < len(sign):
        t = y.reshape(-1, 2, span)
        left = t[:, 0].copy()
        t[:, 0] += t[:, 1]
        t[:, 1] = left - t[:, 1]
        span *= 2
    return y * np.float32(len(sign)**-.5)


@njit(parallel=True)
def fit(w, limit, stride):
    # Set one unit per row. Search a small neighborhood of each group's
    # absolute-peak gain, including both lattice parities for four bits.
    n, k = w.shape
    unit = np.empty(n, np.float32)
    codes = np.empty_like(w, dtype=np.int16)
    meta = np.empty((n, k//32, 2), np.int16)
    for r in prange(n):
        peak = np.max(np.abs(w[r]))
        d = max(float(peak)/(31*limit), 2.**-26)
        unit[r] = d
        for i in range(0, k, 32):
            m = np.max(np.abs(w[r, i:i+32]))
            center = int(np.rint(m/(limit*d)))
            best = np.inf
            gain, off = 1, limit
            for g in range(max(1, center-3), min(31, center+1)+1):
                for b in range(-1, 2):
                    offset = limit + stride*b
                    err = 0.
                    inv = .5/(g*d)
                    for j in range(i, i+32):
                        q = min(limit, max(0, int(np.rint(w[r,j]*inv + .5*offset))))
                        diff = w[r,j] - (2*q-offset)*g*d
                        err += diff*diff
                    if err < best:
                        gain, off, best = g, offset, err
            meta[r, i//32, 0] = gain
            meta[r, i//32, 1] = off
            for j in range(i, i+32):
                q = min(limit, max(0, int(np.rint(w[r,j]*(.5/(gain*d)) + .5*off))))
                codes[r,j] = (2*q-off)*gain
    return codes, unit, meta


@njit(parallel=True)
def compensate(w, scale, codes, meta, basis):
    # One reverse sweep on ||E||² + 8 ||E B||². B spans eight
    # shared directions. Update the projection after each change.
    n, k = w.shape
    improvements = np.empty(n, np.float64)
    for i in prange(n):
        residual = np.zeros(8, np.float64)
        d = float(scale[i])/4096.
        for j in range(k):
            error = w[i,j] - d*codes[i,j]
            for a in range(8):
                residual[a] += error*basis[j,a]
        before = 0.
        after = 0.
        for a in range(8):
            before += 8.*residual[a]**2
        for j in range(k-1, -1, -1):
            gain = meta[i,j//32,0]
            off = meta[i,j//32,1]
            old = codes[i,j]
            diff = w[i,j] - d*old
            before += diff*diff
            slope = diff
            norm = 1.
            for a in range(8):
                slope += 8.*residual[a]*basis[j,a]
                norm += 8.*basis[j,a]**2
            target = old + slope/(norm*d)
            raw = min(15, max(0, int(np.rint(.5*(target/gain + off)))))
            new = (2*raw-off)*gain
            codes[i,j] = new
            after += (w[i,j]-d*new)**2
            if old != new:
                for a in range(8):
                    residual[a] += d*(old-new)*basis[j,a]
        for a in range(8):
            after += 8.*residual[a]**2
        improvements[i] = before-after
    return improvements


@njit
def product(a, w):
    out = np.empty((len(a), len(w)), np.int32)
    for i in range(len(a)):
        for j in range(len(w)):
            acc = np.int32(0)
            for l in range(w.shape[1]):
                acc = np.int32(acc + np.int32(a[i,l])*np.int32(w[j,l]))
            out[i,j] = acc
    return out


class RowScaled:
    def __init__(self, weights, capture=None, export=None):
        self.export = export
        self.capture = capture
        size = weights.size_report()
        total = size["trunk_bytes"]
        for layer in range(40):
            for part in PARTS:
                t = weights.tensors[f"blk.{layer}.ffn_{part}_exps.weight"][0]
                k, bits = (512, 6 if layer >= 5 else 4) if part == "down" else (2048, 4)
                check(t.shape[0] == k and t.elements == 256*1048576, "expert geometry")
                total += t.elements*(bits*4+1)//32 + t.elements//k*2 - t.expected_bytes()
        check(total == 22614987264, "trunk budget")
        print("row payload", total, total*8/size["trunk_weights"], flush=True)

    def observe(self, x):
        check(x.shape == (256, 2048), 'shared calibration geometry')
        self.cal = x.numpy().copy()

    def load(self, routed):
        self.signs = {}
        self.cache = {}
        self.checked = set()
        for k in (512, 2048):
            rng = np.random.default_rng(570 + 2*routed.index + int(k == 512))
            self.signs[k] = rng.choice(np.array([-1, 1], 'f'), k)

        # Pool only pre-routing hidden states. Each token contributes once.
        v = rotate(self.cal, self.signs[2048]).astype('d')
        values, vectors = np.linalg.eigh(v @ v.T)
        self.spectrum = values[-8:].copy()
        self.basis = np.linalg.qr(v.T @ vectors[:, -8:])[0].copy()
        check(np.max(np.abs(self.basis.T @ self.basis - np.eye(8))) < 1.e-10, 'basis')

        self.max_gate = 0.
        if self.export is not None:
            self.export.layer(self, routed)

    def encode(self, routed, part, e):
        k = routed.source[part][0].size(2)
        sign = self.signs[k]
        w = routed.source[part][0][e].numpy()
        ref = rotate(w, sign)
        six = k == 512 and routed.index >= 5
        codes, unit, meta = fit(ref, 63 if six else 15, 4 if six else 1)
        scale = (unit * 4096).astype('f2').astype('f')
        check(np.all(np.isfinite(scale) & (scale >= 2**-14)), 'scale')
        if k == 2048:
            improvement = compensate(ref, scale, codes, meta, self.basis)
            check(improvement.min() >= -1.e-12, 'objective increased')
        if (self.export is None and part not in self.checked) or (self.export is not None and e == 0):
            rel = np.linalg.norm(ref - codes*(scale[:, None]/4096))/np.linalg.norm(ref)
            print('row check', routed.index, part, e, float(rel), flush=True)
            check(rel < .30, 'weight mapping')
        return codes, scale, meta, 6 if six else 4

    def handoff(self, gate, up):
        z = -gate.numpy()
        maximum = float(np.max(np.abs(z)))
        check(maximum < 80, "ordered activation range")
        self.max_gate = max(self.max_gate, maximum)
        n = np.trunc(z*np.float32(1.4426950408889634)+np.copysign(np.float32(.5),z))
        r = (z-n*np.float32(.693145751953125))-n*np.float32(1.4286068203094172e-6)
        p = np.float32(1/40320)
        for den in (5040,720,120,24,6,2,1,1):
            p = p*r+np.float32(1/den)
        return torch.from_numpy((-z/(1+np.ldexp(p,n.astype("i4"))))*up.numpy())

    def linear(self, routed, part, e, x):
        if routed.arm == 'gguf':
            return torch.nn.functional.linear(x, routed.source[part][1][e])
        check(routed.arm in ('row','ordered','uniform4','lut4','mid_gate','mid_up','mid_both'), 'unknown arm')
        k = x.size(1)
        sign = self.signs[k]
        key = (part, e)
        emit = self.capture is not None and self.capture.eligible(routed.index, e, len(x))
        if emit:
            check(key not in self.cache, "repeated expert")
        if key not in self.cache:
            codes, scale, meta, bits = self.encode(routed, part, e)
            self.cache[key] = codes, scale
        codes, scale = self.cache[key]
        v = rotate(x.contiguous().numpy(), sign)
        peak = np.abs(v).max(axis=1, keepdims=True)
        d = np.where(peak == 0, np.float32(0), np.maximum(peak/127, np.float32(1.e-30)))
        a = np.rint(v/np.where(d == 0, np.float32(1), d)).clip(-127, 127).astype('i1')
        raw = product(a, codes)
        if part not in self.checked:
            check(np.array_equal(raw, a.astype('i8') @ codes.astype('i8').T), 'integer dot')
            self.checked.add(part)
        y = (raw.astype('f')*scale)*(d/4096)
        if emit:
            self.capture.save(routed.index, part, x.numpy(), sign, codes, scale,
                              meta, bits, a, d, raw, y)
        return torch.from_numpy(y)
