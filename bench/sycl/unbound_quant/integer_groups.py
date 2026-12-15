"""Offline W4 x unsigned group gain -> signed byte. Never writes model files."""
from dataclasses import dataclass

import numpy as np


def nibbles(x):
    if x.dtype != np.uint8 or x.ndim != 2 or x.shape[1] % 2 or np.any(x > 15):
        raise ValueError("expected pairs of unsigned nibbles")
    return x[:, ::2] | (x[:, 1::2] << 4)


def split(x):
    return np.stack((x & 15, x >> 4), axis=-1).reshape(len(x), -1)


@dataclass(frozen=True)
class Packed:
    codes: np.ndarray
    gains: np.ndarray
    scale: np.ndarray

    def expand(self):
        code = split(self.codes).astype(np.int8)
        code = (code ^ 8) - 8
        gain = split(self.gains).astype(np.int8)
        return (code.reshape(*gain.shape, -1) * gain[..., None]).reshape(code.shape)

    def bpw(self):
        return 8 * (self.codes.nbytes + self.gains.nbytes + self.scale.nbytes) / (2 * self.codes.size)


def encode(w, group):
    """Search row scales and all 15 positive group gains for nearest reconstruction."""
    if (w.ndim != 2 or not w.size or group not in (8, 16, 32) or w.shape[1] % (2 * group)
            or not np.isfinite(w).all()):
        raise ValueError("expected finite rows with an even number of groups")
    w = w.astype(np.float32).reshape(len(w), -1, group)
    peak = np.maximum(w.max((1, 2)) / 7, -w.min((1, 2)) / 8)
    loss = np.full(len(w), np.inf)
    scale = np.zeros(len(w), dtype='<f2')
    gains = np.zeros(w.shape[:2], dtype=np.uint8)
    for clip in (1.0, 0.95, 0.9, 0.85, 0.8):
        s = np.maximum(peak * (clip / 15), 2**-24).astype('<f2')
        if not np.isfinite(s).all():
            raise ValueError("scale overflow")
        unit = s.astype(np.float32)[:, None, None]
        best = np.full(w.shape[:2], np.inf)
        chosen = np.zeros_like(gains)
        for gain in range(1, 16):
            step = unit * gain
            diff = w - np.clip(np.rint(w / step), -8, 7) * step
            err = np.sum(diff * diff, axis=2)
            chosen[err < best] = gain
            best = np.minimum(err, best)
        cost = best.sum(1)
        take = cost < loss
        scale[take], gains[take], loss[take] = s[take], chosen[take], cost[take]
    step = scale.astype(np.float32)[:, None] * gains
    q = np.clip(np.rint(w / step[..., None]), -8, 7).astype(np.int8)
    return Packed(nibbles((q.reshape(len(w), -1) & 15).astype(np.uint8)), nibbles(gains), scale)


def avx2_reference(weights, activation):
    """Model abs/sign, maddubs, madd_epi16(ones), then int32 reductions."""
    if (weights.dtype != np.int8 or activation.dtype != np.int8 or weights.ndim != 2
            or activation.shape != (weights.shape[1],) or weights.shape[1] not in (512, 2048)
            or np.any(activation == -128)):
        raise ValueError("unsupported W8/A8 shape or signed activation range")
    mag = np.abs(weights.astype(np.int16))
    signed = np.sign(weights).astype(np.int16) * activation
    pairs = (mag * signed).reshape(len(weights), -1, 2).sum(2, dtype=np.int32)
    if np.any((pairs < -32768) | (pairs > 32767)):
        raise ArithmeticError("VPMADDUBSW saturation")
    return pairs.sum(1, dtype=np.int32)
