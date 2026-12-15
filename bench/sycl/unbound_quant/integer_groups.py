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


def encode(w, group, *, share_tail=False):
    """Search row scales and all 15 positive group gains for nearest reconstruction."""
    if (w.ndim != 2 or not w.size or group not in (8, 16, 32) or w.shape[1] % (2 * group)
            or not np.isfinite(w).all()):
        raise ValueError("expected finite rows with an even number of groups")
    if share_tail and (group != 8 or w.shape[1] not in (512, 2048)):
        raise ValueError("shared tail requires group 8 expert rows")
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
            if share_tail:
                # Equal cost for each half enforces a common argmin. Halving
                # preserves the contribution of the pair to the row search.
                tail = err[:, -8:].reshape(len(w), 4, 2)
                tail[:] = tail.mean(axis=2, keepdims=True)
            chosen[err < best] = gain
            best = np.minimum(err, best)
        cost = best.sum(1)
        take = cost < loss
        scale[take], gains[take], loss[take] = s[take], chosen[take], cost[take]
    step = scale.astype(np.float32)[:, None] * gains
    q = np.clip(np.rint(w / step[..., None]), -8, 7).astype(np.int8)
    return Packed(nibbles((q.reshape(len(w), -1) & 15).astype(np.uint8)), nibbles(gains), scale)


def pack_fixed(p):
    """Disk rows: K/2 code bytes, K/16-2 gain bytes, two FP16 scale bytes."""
    words = group8_words(p)
    tail = split(p.gains[:, -4:])
    if not np.array_equal(tail[:, ::2], tail[:, 1::2]):
        raise ValueError("tail gains must be shared")
    return np.hstack((words.view('u1'), p.gains[:, :-4], nibbles(tail[:, ::2]),
                      p.scale.reshape(-1, 1).view('u1')))


def unpack_fixed(data):
    if data.ndim != 2 or data.dtype != np.uint8 or data.shape[1] not in (288, 1152):
        raise ValueError("invalid expert payload")
    mid = data.shape[1] * 8 // 9
    raw = data[:, :mid].reshape(len(data), -1, 4)
    codes = np.concatenate((raw & 15, raw >> 4), axis=-1).reshape(len(data), -1)
    gains = np.hstack((data[:, mid:-4], split(data[:, -4:-2]) * 17))
    return Packed(nibbles(codes), gains, data[:, -2:].copy().view('<f2').ravel())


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


def group8_words(p):
    """Pair positions j and j+4 so a 32-bit load supplies two four-byte dots."""
    n, half_k = p.codes.shape
    if half_k not in (256, 1024) or p.gains.shape != (n, half_k // 8):
        raise ValueError("expected group 8 expert matrix")
    q = split(p.codes).reshape(n, -1, 8)
    return (q[:, :, :4] | (q[:, :, 4:] << 4)).copy().view('<u4')[:, :, 0]


def avx2_deferred(p, a):
    """One CPU expert row layout. Model signed pair products before scaling."""
    words = group8_words(p)
    if a.dtype != np.int8 or a.shape != (words.shape[1]*8,) or np.any(a == -128):
        raise ValueError("expected symmetric A8")
    magnitudes = split(p.gains).astype(np.int16)
    total = np.zeros(len(words), dtype=np.int32)
    for half in (0, 1):
        code = (words.view(np.uint8).reshape(*words.shape, 4) >> (4*half)) & 15
        weight = (code ^ 8).astype(np.int16) - 8
        x = a.reshape(-1, 8)[:, half*4:half*4+4]
        products = np.abs(weight) * (np.sign(weight) * x)
        pairs = products.reshape(*words.shape, 2, 2).sum(-1, dtype=np.int32)
        if np.any(np.abs(pairs) > 2032):
            raise ArithmeticError("unscaled pair overflow")
        # Two identical signed 16-bit gains for each 4-byte group in VPMADDWD.
        partial = (pairs * magnitudes[..., None]).sum(-1, dtype=np.int32)
        total += partial.sum(1, dtype=np.int32)
    return total


def xe2_pack(p):
    """SoA planes. A K32 by N16 tile uses 256 bytes plus 32 bytes."""
    words = group8_words(p)
    n = len(words)
    if n % 16:
        raise ValueError("full N16 tiles required")
    codes = words.reshape(n//16, 16, -1, 4).transpose(0, 2, 3, 1).copy()
    gains = p.gains.reshape(n//16, 16, -1, 2).transpose(0, 2, 3, 1).copy()
    return codes, gains


def xe2_vnni(codes, gains):
    """Dword arithmetic, one lane per output column. No cross-byte carries."""
    if (codes.dtype != np.dtype('<u4') or codes.ndim != 4 or codes.shape[-2:] != (4, 16)
            or gains.dtype != np.uint8 or gains.shape != codes.shape[:2] + (2, 16)):
        raise ValueError("unexpected K32 N16 tile")
    g = np.stack((gains & 15, gains >> 4), axis=-2).reshape(codes.shape).astype('<u4')
    # Each byte starts in [0,15]. Center it at 128 after scaling, then flip
    # its sign bit. Before XOR every byte lies in [8,233], even for g=15.
    bias = (128 - 8*g) * 0x01010101
    out = np.empty((*codes.shape[:3], 2, 16), dtype='<u4')
    for half in (0, 1):
        u = ((codes >> (4*half)) & 0x0f0f0f0f) ^ 0x08080808
        out[..., half, :] = (u*g + bias) ^ 0x80808080
    return out.reshape(*codes.shape[:2], 8, 16)


def xe2_dot(vnni, a):
    """Integer oracle for independent M8 x N16 x K32 tiles."""
    n, k = vnni.shape[:2]
    if a.dtype != np.int8 or a.shape != (8, k*32) or np.any(a == -128):
        raise ValueError("expected M8 tile of symmetric A8")
    b = vnni.view(np.int8).reshape(n, k, 8, 16, 4)
    return np.einsum("mkij,nkioj->nom", a.reshape(8, k, 8, 4), b,
                     dtype=np.int32).reshape(n*16, 8)
