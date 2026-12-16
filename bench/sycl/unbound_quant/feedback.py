"""Full input covariance feedback via sample-space solves, with fixed X2A scales."""
import numpy as np
from numba import njit, prange
from x2a import transform


@njit
def directions(x, ridge):
    # For each column j return (ridge I + X[:,j:] X[:,j:].T)^-1 X[:,j].
    # Rank-one updates traverse K backwards. No cross-block terms are dropped.
    k, count = x.shape
    inv = np.eye(count)/ridge
    result = np.empty_like(x)
    v = np.empty(count, np.float64)
    for j in range(k-1, -1, -1):
        denom = 1.
        for a in range(count):
            val = 0.
            for b in range(count):
                val += inv[a,b]*x[j,b]
            v[a] = val
            denom += v[a]*x[j,a]
        for a in range(count):
            delta = v[a]/denom
            result[j,a] = delta
            for b in range(count):
                inv[a,b] -= delta*v[b]
    return result


@njit(parallel=True)
def optimize(w, x, gain, scale, z, ridge, direction):
    # Residual in calibration-output space from already committed columns.
    # The continuous suffix optimum is computed at each new column.
    n, k = w.shape
    count = x.shape[1]
    first = np.empty((n,k), np.int8)
    second = np.empty_like(first)
    for i in prange(n):
        residual = np.zeros(count, np.float32)
        for j in range(k):
            unit = scale[i,j//128]*gain[i,j//32]
            target = w[i,j]
            for a in range(count):
                target += residual[a]*direction[j,a]
            code = max(-z, min(z-1, int(np.rint(target/unit))))
            first[i,j] = code
            error = w[i,j]-np.float32(code)*unit
            for a in range(count):
                residual[a] += error*x[j,a]
        # One reverse coordinate pass on squared output error plus ridge.
        for j in range(k-1,-1,-1):
            unit = scale[i,j//128]*gain[i,j//32]
            current = np.float32(first[i,j])*unit
            slope = (w[i,j]-current)*ridge
            norm = ridge
            for a in range(count):
                slope += residual[a]*x[j,a]
                norm += x[j,a]*x[j,a]
            code = max(-z, min(z-1, int(np.rint((current+slope/norm)/unit))))
            second[i,j] = code
            change = current-np.float32(code)*unit
            for a in range(count):
                residual[a] += change*x[j,a]
    return first, second


def refine(w, calibration, bits, packet):
    if calibration is None:
        return packet[0], packet[0]
    _, u, d = packet
    v = transform(w.reshape(-1,128)).reshape(w.shape)
    x = transform(calibration.reshape(-1,128)).reshape(calibration.shape).T.copy()
    ridge = max(1.e-20, 0.02*np.square(x, dtype='d').sum()/w.shape[1])
    first, second = optimize(v, x, u.reshape(len(w),-1), d.astype('f').reshape(len(w),-1),
                             1<<(bits-1), ridge, directions(x, ridge))
    return first.reshape(-1,4,32), second.reshape(-1,4,32)
