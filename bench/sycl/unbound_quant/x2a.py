"""Offline X2A projection oracle. FP32 butterflies and ordered block reductions."""
import numpy as np
from numba import njit, prange


@njit(inline="always")
def butterfly(v):
    stride = 1
    while stride < 128:
        for j in range(0, 128, 2*stride):
            for i in range(j, j+stride):
                a, b = v[i], v[i+stride]
                v[i], v[i+stride] = a+b, a-b
        stride *= 2
    for i in range(128):
        v[i] *= np.float32(128**-0.5)


@njit(parallel=True)
def transform(x):
    y = x.copy()
    for i in prange(len(x)):
        butterfly(y[i])
    return y


@njit(parallel=True)
def fit(x, z):
    # Fit four free scales, then project them onto a shared half scale.
    result = np.empty((len(x), 4), np.float32)
    for i in prange(len(x)):
        for g in range(4):
            peak = 0.
            for j in range(g*32, g*32+32):
                a = x[i, j]
                peak = max(peak, a/(z-1), -a/z)
            best, scale = np.inf, 0.
            if peak > 0:
                for p in range(8):
                    trial = peak*(0.82+0.04*p)
                    xy, yy = 0., 0.
                    for j in range(g*32, g*32+32):
                        a = x[i, j]
                        q = min(z-1, max(-z, int(np.rint(a/trial))))
                        xy += a*q
                        yy += q*q
                    if yy and -xy*xy/yy < best:
                        best, scale = -xy*xy/yy, xy/yy
            result[i, g] = scale
    return result


def encode(w, bits, rotate):
    if bits not in (4, 5) or w.dtype != np.float32 or w.shape[-1]%128 or not np.isfinite(w).all():
        raise ValueError("X2A input")
    x = w.reshape(-1, 128)
    if rotate:
        x = transform(x)
    z = 1 << (bits-1)
    s = fit(x, z)
    d = np.maximum(s.max(1, keepdims=True)/127, 2.**-24)
    v = x.reshape(-1, 4, 32)
    best = np.full(len(x), np.inf)
    codes = np.empty(v.shape, 'i1')
    gain = np.empty(s.shape, 'u1')
    scale = np.empty(len(x), 'f2')
    for _ in range(3):
        d = np.maximum(d, 2.**-24).astype('f2').astype('f')
        u = np.rint(s/d).clip(1, 127)
        q = np.rint(v/(d*u)[..., None]).clip(-z, z-1)
        c = (q*u[..., None]).reshape(-1, 128)
        err = ((c*d-x)**2).sum(1)
        take = err < best
        codes[take], gain[take], scale[take] = q[take], u[take], d[take, 0]
        best[take] = err[take]
        d = (c*x).sum(1, keepdims=True)/np.maximum((c*c).sum(1, keepdims=True), 1)
    if not np.isfinite(best).all():
        raise ValueError("X2A fit overflow")
    return codes, gain, scale


def planes(q, u, d, bits):
    z = 1 << (bits-1)
    if bits not in (4, 5) or q.min() < -z or q.max() >= z:
        raise ValueError("code")
    raw = (q+z).astype('u1')
    low = (raw[..., :16]&15) | (raw[..., 16:]<<4)
    high = np.packbits(raw>>4, axis=-1, bitorder="little") if bits==5 else None
    return low, high, u, d


def restore(packet):
    low, high, u, d = packet
    raw = np.concatenate((low&15, low>>4), axis=-1)
    if high is not None:
        raw |= np.unpackbits(high, axis=-1, bitorder="little")<<4
    return raw.astype('i1')-(8 if high is None else 16), u, d


def activation(x, rotate):
    a = x.reshape(-1, 128)
    if rotate:
        a = transform(a)
    d = np.maximum(np.abs(a).max(1)/127, np.float32(1e-30))
    return np.rint(a/d[:, None]).clip(-127, 127).astype('i1').reshape(x.shape), d.reshape(len(x), -1)


@njit
def product(a, step, w, d):
    # w holds signed code times gain. Every partial is within int32.
    y = np.empty((len(a), len(w)), np.float32)
    for m in range(len(a)):
        for n in range(len(w)):
            value = np.float32(0)
            for b in range(d.shape[1]):
                dot = np.int32(0)
                for j in range(128*b, 128*b+128):
                    dot += np.int32(a[m, j])*np.int32(w[n, j])
                value += np.float32(dot)*(d[n, b]*step[m, b])
            y[m, n] = value
    return y
