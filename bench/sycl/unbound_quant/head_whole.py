"""Output projection fit using correlations across the full 2048 input channels."""

from hashlib import sha256

from numba import njit, prange
import numpy as np

from full_weights import check
from head_cov import B, D, normal

M = 256
DAMP = 0.25


def factors(observed, diagonal):
    x = np.ascontiguousarray(observed, dtype=np.float64).reshape(M, B, D)
    scale = np.sqrt((1.0 - DAMP) * D / (x * x).sum(axis=(0, 2)))
    a = np.ascontiguousarray(x.transpose(1, 2, 0) * scale[:, None, None])
    # Damping and per-block normalization are unchanged from the local fit.
    blocks = a @ a.swapaxes(1, 2) + DAMP * np.eye(D)
    check(
        np.isfinite(a).all() and np.allclose(blocks, diagonal, atol=1.0e-13, rtol=1.0e-13),
        "local terms must stay fixed",
    )
    print("moment factor", sha256(a).hexdigest(), flush=True)
    return a.reshape(B * D, M)


@njit(inline="always")
def dot(x, y):
    # Fixed tree for each coordinate. Avoid one library call per code.
    a = b = c = d = 0.0
    for j in range(0, M, 4):
        a += x[j] * y[j]
        b += x[j + 1] * y[j + 1]
        c += x[j + 2] * y[j + 2]
        d += x[j + 3] * y[j + 3]
    return (a + b) + (c + d)


@njit(parallel=True)
def solve(x, q, units, a):
    # With the error vector e = w - dq, J = DAMP * e'e + |A'e|^2.
    # Each worker owns complete vocabulary rows, including every code group.
    width = a.shape[0] // D
    n = len(q) // width
    totals = np.zeros((n, 3), np.float64)
    norms = np.empty(width * D, np.float64)
    for j in range(width * D):
        norms[j] = DAMP + dot(a[j], a[j])
    for row in prange(n):
        r = np.empty(M, np.float64)
        projected = np.empty(M, np.float64)
        base = row * width
        for pass_id in range(3):
            for h in range(M):
                r[h] = 0.0
            sse = 0.0
            for b in range(width):
                k = base + b
                for j in range(D):
                    e = x[k, j] - units[k] * q[k, j]
                    sse += e * e
                    for h in range(M):
                        r[h] += e * a[b * D + j, h]
            totals[row, pass_id] = DAMP * sse + dot(r, r)
            if pass_id == 2:
                break

            for ib in range(width):
                b = width - 1 - ib if pass_id == 0 else ib
                k = base + b
                unit = units[k]
                if unit == 0.0:
                    continue
                for jj in range(D):
                    j = D - 1 - jj if pass_id == 0 else jj
                    f = b * D + j
                    err = x[k, j] - unit * q[k, j]
                    grad = DAMP * err + dot(a[f], r)
                    candidate = round(q[k, j] + grad / (unit * norms[f]))
                    z = min(31, max(-32, candidate))
                    change = (z - q[k, j]) * unit
                    if change * (change * norms[f] - 2 * grad) < 0.0:
                        for h in range(M):
                            r[h] -= change * a[f, h]
                        q[k, j] = z

                # Change just one unit at a time. Keep this block projected
                # into the common residual of all 2048 inputs.
                for h in range(M):
                    projected[h] = 0.0
                g = 0.0
                curvature = 0.0
                for j in range(D):
                    code = float(q[k, j])
                    g += code * (x[k, j] - unit * code)
                    curvature += code * code
                    for h in range(M):
                        projected[h] += code * a[b * D + j, h]
                den = DAMP * curvature + dot(projected, projected)
                if den > 0.0:
                    grad = DAMP * g + dot(projected, r)
                    proposal = normal(unit + grad / den)
                    step = proposal - unit
                    if step * (step * den - 2 * grad) < 0.0:
                        for h in range(M):
                            r[h] -= step * projected[h]
                        units[k] = proposal
    return totals


def refit(x, codes, units, a):
    check(
        x.shape == codes.shape
        and x.ndim == 2
        and x.shape[1] == D
        and len(x) % B == 0
        and units.shape == (len(x),)
        and a.shape == (B * D, M)
        and codes.dtype == np.int8
        and units.dtype == np.float16
        and np.isfinite(units).all()
        and np.isfinite(x).all(),
        "whole rows",
    )
    zero = units == 0
    check(not np.any(x[zero]) and not np.any(codes[zero]), "zero groups")
    q = np.ascontiguousarray(codes.copy())
    d = units.astype(np.float64)
    loss = solve(np.ascontiguousarray(x, dtype=np.float64), q, d, a)
    check(
        np.isfinite(loss).all()
        and np.all(loss >= 0)
        and np.all(loss[:, 1:] <= loss[:, :-1] * (1 + 1.0e-11) + 1.0e-20),
        "row objective increased",
    )
    stored = d.astype(np.float16)
    check(
        np.array_equal(stored.astype(np.float64), d)
        and np.isfinite(stored).all()
        and np.all(np.abs(stored[~zero]) >= np.finfo(np.float16).tiny)
        and q.min() >= -32
        and q.max() <= 31
        and not np.any(q[zero]),
        "invalid fitted head",
    )
    return q, stored, loss.sum(axis=0)


def selfcheck(fit):
    from head_cov import gram

    rng = np.random.default_rng(521)
    x = rng.normal(size=(M, B, D))
    x[:, 1:] += x[:, :1] * 1.25
    a = factors(x, gram(x))
    w = rng.normal(0.0, 0.1, (B, D)).astype(np.float32)
    w[0] = 0.0
    w[1] = np.float32(1.0e-7)
    q, d = fit(w, 6)
    qc, dc, s = refit(w, q, d, a)
    err = w.astype(np.float64) - dc[:, None].astype(np.float64) * qc
    direct = DAMP * np.sum(err * err) + np.sum((err.ravel() @ a) ** 2)
    check(s[-1] < s[0] and np.isclose(s[-1], direct, rtol=1.0e-11, atol=1.0e-20), "full width cost")
    # Three independent 64-input rows, including a zero block and both
    # directions. Rebuild the dense matrix and enumerate all 64 code choices.
    v = a[: 2 * D].copy()
    h = v @ v.T + DAMP * np.eye(2 * D)
    check(np.abs(h[D:, :D]).max() > 0.25, "coupled groups")
    y = w[:6].astype(np.float64)
    got = q[:6].copy()
    du = d[:6].astype(np.float64)
    loss = solve(y, got, du, v)
    q0 = q[:6].astype(np.float64)
    d0 = d[:6].astype(np.float64)
    grid = np.arange(-32, 32, dtype=np.float64)
    for i in range(3):
        sl = slice(2 * i, 2 * i + 2)
        z = q0[sl]
        u = d0[sl]

        def error():
            return (y[sl] - z * u[:, None]).ravel()

        for sweep in range(3):
            e = error()
            check(np.isclose(e @ h @ e, loss[i, sweep], rtol=1.0e-11, atol=1.0e-20), "independent row cost")
            if sweep == 2:
                break
            for b in [1, 0] if sweep == 0 else [0, 1]:
                if u[b] == 0.0:
                    continue
                for j in range(D - 1, -1, -1) if sweep == 0 else range(D):
                    test = np.tile(error(), (64, 1))
                    test[:, b * D + j] = y[2 * i + b, j] - grid * u[b]
                    costs = np.einsum("ij,ij->i", test @ h, test)
                    if costs.min() < costs[int(z[b, j]) + 32]:
                        z[b, j] = grid[costs.argmin()]
                if np.any(z[b]):
                    basis = np.zeros((2, D))
                    basis[b] = z[b]
                    t = basis.ravel()
                    best = ((error() + u[b] * t) @ h @ t) / (t @ h @ t)
                    step = np.float16(np.copysign(max(abs(best), 2**-14), best))
                    candidates = [
                        u[b],
                        step,
                        np.nextafter(step, np.float16(np.inf)),
                        np.nextafter(step, np.float16(-np.inf)),
                    ]
                    options = [float(z) for z in candidates if abs(z) >= np.finfo(np.float16).tiny]
                    e = error()

                    def objective(val):
                        f = e - (val - u[b]) * t
                        return f @ h @ f

                    u[b] = min(options, key=objective)
    check(np.array_equal(du, d0) and np.array_equal(got, q0), "exhaustive row reference")
    print("whole row checked", *s, flush=True)
