"""Offline diagonal activation metric and row refit for byte-expandable W4."""
import numpy as np
from numba import njit, prange


def importance(second, count):
    """Shrink per-expert moments toward the layer mean with 64 pseudo-observations."""
    if second.ndim != 2 or count.shape != (len(second),) or (count < 0).any() or count.sum() == 0:
        raise ValueError("calibration coverage")
    pooled = second.sum(0) / count.sum()
    moment = (second + 64 * pooled) / (count[:, None] + 64)
    mean = np.maximum(moment.mean(1, keepdims=True), 1e-20)
    return np.clip(moment / mean, .125, 8).astype('f')


@njit(parallel=True)
def _choose(w, importance, scales):
    rows, k = w.shape
    codes = np.empty_like(w, dtype=np.int8)
    units = np.empty(rows, np.float32)
    for r in prange(rows):
        h = importance[r // (rows // len(importance))]
        best = np.inf
        trial = np.empty(k, np.int8)
        for unit in scales[:, r]:
            total = 0.
            for j in range(0, k, 8):
                if j >= k-64 and j % 16:
                    continue
                end = j + (16 if j >= k-64 else 8)
                cost = np.inf
                selected = 1
                for g in range(1, 16):
                    d = unit * np.float32(g)
                    inv = np.float32(1) / d
                    err = 0.
                    for i in range(j, end):
                        x = w[r, i]
                        q = min(max(np.rint(x*inv), np.float32(-8)), np.float32(7))
                        err += h[i] * (x-q*d)**2
                    if err < cost:
                        cost = err
                        selected = g
                total += cost
                inv = np.float32(1) / (unit * np.float32(selected))
                for i in range(j, end):
                    trial[i] = min(max(np.rint(w[r, i]*inv), -8), 7) * selected
            if total < best:
                best = total
                units[r] = unit
                codes[r, :] = trial
    return codes, units


def calibrated_codes(w, h):
    if (w.ndim != 2 or w.shape[1] not in (512, 2048) or h.ndim != 2 or
            not len(h) or len(w) % len(h) or w.shape[1] != h.shape[1] or
            not np.isfinite(w).all() or not np.isfinite(h).all() or (h <= 0).any()):
        raise ValueError("invalid calibration")
    peak = np.maximum(w.max(1)/7, -w.min(1)/8)
    scales = np.maximum(peak * np.array([1., .95, .9, .85, .8], 'f')[:, None]/15, 2**-24)
    scales = scales.astype('<f2').astype('f')
    if not np.isfinite(scales).all():
        raise ValueError("scale overflow")
    codes, units = _choose(w, h, scales)
    # Weighted scalar least squares for the selected integer vector. Keep
    # the same codes, including shared tail gains. Store only a half per row.
    shape = (len(h), -1, w.shape[-1])
    q = codes.reshape(shape).astype('f')
    weighted = q * h[:, None]
    den = (weighted*q).sum(-1, dtype='d').ravel()
    num = (weighted*w.reshape(shape)).sum(-1, dtype='d').ravel()
    fit = np.divide(num, den, out=units.astype('d'), where=den>0).astype('<f2').astype('f')
    delta = (den*(fit.astype('d')+units)-2*num)*(fit-units)
    return codes, np.where((fit > 0) & np.isfinite(fit) & (delta <= 0), fit, units)
