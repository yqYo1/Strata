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
            for j in range(i, i+32):
                q = min(limit, max(0, int(np.rint(w[r,j]*(.5/(gain*d)) + .5*off))))
                codes[r,j] = (2*q-off)*gain
    return codes, unit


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
    def __init__(self, weights):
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

    def load(self, routed):
        self.signs = {}
        self.cache = {}
        self.checked = set()
        for k in (512, 2048):
            rng = np.random.default_rng(570 + 2*routed.index + int(k == 512))
            self.signs[k] = rng.choice(np.array([-1, 1], 'f'), k)

    def linear(self, routed, part, e, x):
        if routed.arm == 'gguf':
            return torch.nn.functional.linear(x, routed.source[part][1][e])
        check(routed.arm == 'row', 'unknown arm')
        k = x.size(1)
        sign = self.signs[k]
        key = (part, e)
        if key not in self.cache:
            w = routed.source[part][0][e].numpy()
            ref = rotate(w, sign)
            six = k == 512 and routed.index >= 5
            codes, unit = fit(ref, 63 if six else 15, 4 if six else 1)
            scale = (unit * 4096).astype('f2').astype('f')
            check(np.all(np.isfinite(scale) & (scale >= 2**-14)), 'scale')
            self.cache[key] = codes, scale
            if part not in self.checked:
                rel = np.linalg.norm(ref - codes*(scale[:, None]/4096))/np.linalg.norm(ref)
                print('row check', routed.index, part, e, float(rel), flush=True)
                check(rel < .30, 'weight mapping')
        codes, scale = self.cache[key]
        v = rotate(x.contiguous().numpy(), sign)
        peak = np.abs(v).max(axis=1, keepdims=True)
        d = np.where(peak == 0, np.float32(0), np.maximum(peak/127, np.float32(1.e-30)))
        a = np.rint(v/np.where(d == 0, np.float32(1), d)).clip(-127, 127).astype('i1')
        raw = product(a, codes)
        if part not in self.checked:
            check(np.array_equal(raw, a.astype('i8') @ codes.astype('i8').T), 'integer dot')
            self.checked.add(part)
        return torch.from_numpy((raw.astype('f')*scale)*(d/4096))
