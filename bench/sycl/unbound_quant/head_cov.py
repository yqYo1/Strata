"""Fit the existing 6-bit output projection against held-apart calibration activations."""

from hashlib import sha256
import math

from numba import njit, prange
import numpy as np
from full_weights import check

D = 32
B = 64


def gram(calibration):
    # Do not center. A shared projection has no intercept to absorb the mean.
    x = np.ascontiguousarray(calibration, dtype=np.float64).reshape(256, B, D)
    check(np.isfinite(x).all(), "calibration finite")
    groups = x.transpose(1, 2, 0)
    cov = groups @ groups.swapaxes(1, 2)
    mean = cov.trace(axis1=1, axis2=2) / D
    check((mean > 0).all(), "unseen head group")
    # Damp all held-out directions, including those absent from the 256 rows.
    h = np.ascontiguousarray(0.75 * cov / mean[:, None, None] + 0.25 * np.eye(D))
    check(
        np.isfinite(h).all() and np.linalg.eigvalsh(h).min() >= 0.24999,
        "head covariance",
    )
    print("covariance sha", sha256(x).hexdigest(), sha256(h).hexdigest(), flush=True)
    return h


@njit
def normal(value):
    # Binary16, nearest-even, same normal-only scale constraint as the baseline.
    mag = min(max(abs(value), 2.0**-14), 65504.0)
    step = math.ldexp(1.0, math.frexp(mag)[1] - 11)
    return math.copysign(float(round(mag / step)) * step, value)


@njit(parallel=True)
def minimize(weights, q, d, h):
    costs = np.empty((len(q), 2), np.float64)
    for r in prange(len(q)):
        u = d[r]
        if not u:
            costs[r, 0] = 0.0
            costs[r, 1] = 0.0
            continue
        index = r % B
        g = np.empty(D, np.float64)
        for step in range(3):
            # Recompute H e before each sweep. Small updates to g do not
            # accumulate across a scale change.
            val = 0.0
            for j in range(D):
                s = 0.0
                for k in range(D):
                    s += h[index, j, k] * (weights[r, k] - u * q[r, k])
                g[j] = s
                val += (weights[r, j] - u * q[r, j]) * s
            if step == 0:
                costs[r, 0] = val
            if step == 2:
                costs[r, 1] = val
                break

            # First reverse, then forward. Moving q_j by a changes
            # J by (a*u)^2 H_jj - 2*(a*u)*g_j.
            for k in range(D):
                j = (D - 1 - k) if step == 0 else k
                target = q[r, j] + g[j] / (u * h[index, j, j])
                z = min(31, max(-32, round(target)))
                change = (z - q[r, j]) * u
                if change * (change * h[index, j, j] - 2 * g[j]) < 0:
                    for i in range(D):
                        g[i] -= change * h[index, j, i]
                    q[r, j] = z
            # Exact minimum for the scale with fixed codes on this lattice.
            num = 0.0
            den = 0.0
            for j in range(D):
                s = 0.0
                for k in range(D):
                    s += h[index, j, k] * q[r, k]
                den += q[r, j] * s
                num += weights[r, j] * s
            if den > 0:
                proposed = normal(num / den)
                if (proposed - u) * ((proposed + u) * den - 2 * num) < 0:
                    u = proposed
        d[r] = u
    return costs


def refit(x, codes, units, h):
    check(
        x.shape == codes.shape
        and x.shape[1] == D
        and len(x) % B == 0
        and h.shape == (B, D, D)
        and len(units) == len(x)
        and codes.dtype == np.int8
        and units.dtype == np.float16
        and np.isfinite(units).all()
        and np.isfinite(x).all(),
        "refit shape",
    )
    bare = units == 0
    check(not np.any(x[bare]) and not np.any(codes[bare]), "zero head unit")
    d = units.astype(np.float64)
    q = np.ascontiguousarray(codes.copy())
    c = minimize(np.ascontiguousarray(x, dtype=np.float64), q, d, h)
    check(
        np.isfinite(c).all() and np.all(c >= 0) and np.all(c[:, 1] <= c[:, 0] * (1 + 1e-11) + 1e-20),
        "coordinate objective increased",
    )
    fitted = d.astype(np.float16)
    check(
        np.isfinite(fitted).all()
        and np.array_equal(fitted.astype(np.float64), d)
        and q.min() >= -32
        and q.max() <= 31
        and np.all(np.abs(fitted[~bare]) >= np.finfo(np.float16).tiny),
        "grid",
    )
    return q, fitted, c.sum(axis=0)


def selfcheck(fit):
    # Halfway cases in every binade and both signs, including the normal floor.
    vals = np.arange(1024, 31743, dtype=np.uint16).view(np.float16).astype(np.float64)
    more = np.nextafter(vals.astype(np.float16), np.float16(np.inf)).astype(np.float64)
    mid = (vals + more) * 0.5
    for mag in (mid, np.nextafter(mid, 0.0), np.nextafter(mid, 65504.0)):
        for sign in (1, -1):
            check(
                np.array_equal([normal(sign * v) for v in mag], (sign * mag).astype(np.float16)),
                "unit nearest-even",
            )

    rng = np.random.default_rng(570)
    x = rng.normal(0, 0.04, (B, D)).astype(np.float32)
    x[0] = 0
    x[1, :] = np.float32(1.0e-7)
    x[2, :] = np.arange(-16, 16) * 0.001953125
    y = rng.normal(size=(256, B, D))
    y[:, :, 1:] += y[:, :, :1] * 1.4
    h = gram(y)
    q, d = fit(x, 6)
    q1, d1, c = refit(x, q, d, h)
    # Independent direct objective at every possible coordinate and both
    # adjacent scale points around the constrained minimum.
    before = 0.0
    after = 0.0
    x = x.astype(np.float64)
    for i in range(B):
        s = float(d[i])
        w = q[i].astype(np.float64)

        def loss(a, u):
            v = x[i] - a * u
            return np.einsum("...i,ij,...j->...", v, h[i], v)

        before += loss(w, s)
        if s:
            for order in (range(D - 1, -1, -1), range(D)):
                for j in order:
                    a = np.tile(w, (64, 1))
                    a[:, j] = np.arange(-32, 32)
                    test = loss(a, s)
                    if test.min() < test[int(w[j]) + 32]:
                        w[j] = test.argmin() - 32
                if np.any(w):
                    z = (x[i] @ h[i] @ w) / (w @ h[i] @ w)
                    hf = np.float16(np.copysign(max(abs(z), 2**-14), z))
                    for step in [
                        hf,
                        np.nextafter(hf, np.float16(np.inf)),
                        np.nextafter(hf, np.float16(-np.inf)),
                    ]:
                        if abs(step) >= np.finfo(np.float16).tiny and loss(w, float(step)) < loss(w, s):
                            s = float(step)
        after += loss(w, s)
        check(np.array_equal(w, q1[i]) and float(d1[i]) == s, "independent head solve")
    check(
        np.allclose(c, [before, after], rtol=1e-11, atol=1e-20) and after < before,
        "independent head costs",
    )
    print("head refit checked", before, after, flush=True)
