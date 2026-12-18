"""Emit a checked Xe2/AVX2 strip plus the independent offline reference."""
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from full_weights import check, PARTS


def pack(codes, scale, meta, bits):
    n, k = codes.shape
    groups = k//32
    g, off = meta.transpose(2, 0, 1)
    limit = (1 << bits)-1
    stride = 4 if bits == 6 else 1
    bias = (off-limit)//stride
    check(((g >= 1) & (g <= 31) & (bias >= -4) & (bias <= 3)).all(), "metadata")
    check(np.array_equal(off, limit + stride*bias), "offset")
    q = (codes.reshape(n, groups, 32)//g[..., None] + off[..., None])//2
    check(((q >= 0) & (q <= limit)).all(), "code range")
    check(np.array_equal(codes, ((2*q-off[..., None])*g[..., None]).reshape(n,k)), "lattice")

    def plane(x, width):
        per = 32//width
        words = x.reshape(n//16, 16, groups, 32//per, per).astype('<u4')
        shift = np.arange(per, dtype='<u4')*width
        return np.bitwise_or.reduce(words << shift, axis=-1).transpose(0,2,3,1)

    lo = plane(q & 15, 4)
    hi = plane(((q >> 4)-2) & 3, 2) if bits == 6 else np.empty(0, '<u4')
    tags = ((g << 3) | (bias & 7)).reshape(n//16,16,groups).transpose(0,2,1).astype('u1')
    fields = (lo, hi, tags, scale.astype('<f2'))
    check(sum(f.nbytes for f in fields) == n*(k*bits//8+groups+2), "payload")
    return fields


class Capture:
    def __init__(self):
        self.parts = {}
        self.experts = {}

    def eligible(self, layer, expert, rows):
        return layer in (0,5) and rows >= 32 and self.experts.setdefault(layer, expert) == expert

    def save(self, layer, part, x, sign, codes, scale, meta, bits, a, d, raw, y):
        key = (layer,part)
        check(key not in self.parts, "duplicate part")
        check(np.array_equal(raw[:32], a[:32].astype('i8') @ codes.astype('i8').T), "packet oracle")
        fields = (x[:32], sign, a[:32], d[:32]/4096, codes, raw[:32], y[:32],
                  *pack(codes, scale, meta, bits))
        check(all(np.isfinite(f).all() for f in fields), "finite")
        self.parts[key] = b''.join(f.tobytes(order='C') for f in fields)

    def finish(self):
        data = b''.join(self.parts[layer,part] for layer in (0,5) for part in PARTS)
        check(len(data) < 32 << 20, "fixture size")
        path = Path(tempfile.mkdtemp(prefix="strata-row-input-"))/"packet"
        with path.open("xb") as f:
            f.write(data)
        digest = hashlib.sha256(data).hexdigest()
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "packet identity")
        print("packet", self.experts, path, len(data), digest, flush=True)
