"""Bounded-memory encoder for the fixed group-8 grid used by the quality evaluator."""
import numpy as np
from numba import njit, prange


@njit(inline="always")
def _code(x, step):
    return np.float32(min(max(np.rint(x / step), np.float32(-8)), np.float32(7)))


@njit(inline="always")
def _error8(row, offset, step):
    # Match the pairwise reduction of the eight FP32 squared errors in encode().
    d0 = row[offset+0] - _code(row[offset+0], step) * step
    d1 = row[offset+1] - _code(row[offset+1], step) * step
    d2 = row[offset+2] - _code(row[offset+2], step) * step
    d3 = row[offset+3] - _code(row[offset+3], step) * step
    d4 = row[offset+4] - _code(row[offset+4], step) * step
    d5 = row[offset+5] - _code(row[offset+5], step) * step
    d6 = row[offset+6] - _code(row[offset+6], step) * step
    d7 = row[offset+7] - _code(row[offset+7], step) * step
    return ((d0*d0 + d1*d1) + (d2*d2 + d3*d3)) + ((d4*d4 + d5*d5) + (d6*d6 + d7*d7))


@njit(parallel=True)
def _expand(rows, scales):
    n, k = rows.shape
    output = np.empty(rows.shape, np.int8)
    units = np.empty(n, np.float32)
    for r in prange(n):
        best = np.inf
        gains = np.empty(k // 8, np.int32)
        for s in range(scales.shape[0]):
            unit = scales[s, r]
            cost = 0.0
            for pos in range(0, k, 8):
                if pos >= k - 64 and pos % 16:
                    continue
                share = pos >= k - 64
                smallest = np.inf
                chosen = 0
                for g in range(1, 16):
                    step = unit * np.float32(g)
                    error = _error8(rows[r], pos, step)
                    if share:
                        error += _error8(rows[r], pos+8, step)
                    if error < smallest:
                        smallest, chosen = error, g
                cost += smallest
                gains[pos//8] = chosen
                if share:
                    gains[pos//8+1] = chosen
            if cost < best:
                best = cost
                units[r] = unit
                for j in range(k):
                    gain = np.float32(gains[j//8])
                    output[r, j] = _code(rows[r, j], unit * gain) * gain
    return output, units


def fixed_codes(w):
    if w.dtype != np.float32 or w.ndim != 2 or w.shape[1] not in (2048, 512) or not np.isfinite(w).all():
        raise ValueError("invalid expert input")
    peak = np.maximum(w.max(1)/7, -w.min(1)/8)
    scales = np.stack([np.maximum(peak*(clip/15), 2**-24)
                       for clip in (1., 0.95, 0.9, 0.85, 0.8)]).astype('<f2').astype('f')
    if not np.isfinite(scales).all():
        raise ValueError("scale overflow")
    return _expand(np.ascontiguousarray(w), scales)


def fixed_rows(w):
    codes, unit = fixed_codes(w)
    return codes * unit[:, None]
