"""Offline row scale and rank-eight error feedback for the AVX2 codebooks."""
import numpy as np
from numba import njit, prange

from full_weights import check
from row_recheck import Packed
from row_scaled import rotate, RowScaled


@njit(inline="always")
def nearest(x, levels):
    # Symmetric positive half. Break ties toward zero.
    t = abs(x)
    i = 0
    for step in (4, 2, 1):
        j = i + step
        if 2*t > levels[j-1]+levels[j]:
            i = j
    return -levels[i] if x < 0 else levels[i]


@njit(parallel=True)
def optimize(w, levels):
    n, k = w.shape
    scale = np.empty(n, np.float32)
    for r in prange(n):
        norm = 0.
        for j in range(k):
            norm += float(w[r,j])**2
        d = max((norm/k)**.5 * 2.8 / levels[-1], 2.**-26)
        for _ in range(4):
            cross = 0.
            square = 0
            for j in range(k):
                c = nearest(w[r,j]/d, levels)
                cross += w[r,j]*c
                square += c*c
            d = max(cross/square, 2.**-26)
        scale[r] = d*4096
    return scale


@njit(parallel=True)
def compensate(w, levels, scale, basis):
    n, k = w.shape
    codes = np.empty((n, k), np.int16)
    changes = np.empty(n, np.float64)
    for r in prange(n):
        residual = np.zeros(8, np.float64)
        d = scale[r]/4096.
        before = 0.
        after = 0.
        for j in range(k):
            q = nearest(w[r,j]/d, levels)
            codes[r,j] = q
            err = w[r,j]-d*q
            before += err*err
            for a in range(8):
                residual[a] += err*basis[j,a]
        for a in range(8):
            before += 8.*residual[a]**2
        for j in range(k-1, -1, -1):
            old = codes[r,j]
            slope = w[r,j]-d*old
            norm = 1.
            for a in range(8):
                slope += 8.*residual[a]*basis[j,a]
                norm += 8.*basis[j,a]**2
            q = nearest(old+slope/(norm*d), levels)
            codes[r,j] = q
            after += (w[r,j]-d*q)**2
            if q != old:
                for a in range(8):
                    residual[a] += d*(old-q)*basis[j,a]
        for a in range(8):
            after += 8.*residual[a]**2
        changes[r] = before-after
    return codes, changes


class TagFree(Packed):
    def __init__(self, weights):
        super().__init__(weights)
        self.books = {"uniform4": np.arange(1, 16, 2, dtype="i4"),
                      "lut4": np.array([1,3,5,7,9,12,16,22], dtype="i4")}
        # Gate/up only. Count the actual sign table separately from weights.
        size = weights.size_report()
        payload = 22614987264 - 2*40*256*32768 + self.table.nbytes
        if not isinstance(self, Mixed):
            print("tag-free bytes including signs", payload, "bpw", 8*payload/size["trunk_weights"], flush=True)
        for levels in self.books.values():
            points = np.r_[-levels[::-1], levels]
            for x in np.arange(-30., 30., .125):
                check(abs(x-nearest(x, levels)) == np.min(abs(x-points)), "level mapping")

    def load(self, routed):
        super().load(routed)
        self.seen = {arm: set() for arm in self.books}

    def encode(self, routed, part, e):
        if part == "down":
            return super().encode(routed, part, e)
        return self.fit_book(routed, part, e, self.books[routed.arm])

    def fit_book(self, routed, part, e, levels):
        w = rotate(routed.source[part][0][e].numpy(), self.signs[2048])
        unit = optimize(w, levels).astype("f2").astype("f")
        check(np.all(np.isfinite(unit) & (unit >= 2**-14)), "tag-free scale")
        codes, change = compensate(w, levels, unit, self.basis)
        check(change.min() >= -1.e-12, "tag-free correction")
        if part not in self.checked:
            book = np.r_[-levels[::-1], levels]
            indices = np.searchsorted(book, codes)
            check(np.array_equal(book[indices], codes), "invalid code")
            rel = np.linalg.norm(w-codes*(unit[:,None]/4096))/np.linalg.norm(w)
            check(rel < .30, "tag-free mapping")
        return codes, unit, None, 4

    def linear(self, routed, part, e, x):
        if routed.arm == "gguf":
            return super().linear(routed, part, e, x)
        # Arm order is fixed. Drop cached matrices before processing a new codebook.
        if not self.seen[routed.arm]:
            self.cache.clear()
            self.checked = self.seen[routed.arm]
        return RowScaled.linear(self, routed, part, e, x)


# Match the exact 16-lane, 8-nibble word order of the CPU cost screen.
# Construct the words in 16-row strips, decode by independent scalar indexing.
@njit
def restore_lut(words, book, n, k):
    result = np.empty((n,k), np.int16)
    for r in range(n):
        for j in range(k):
            w = (r//16)*(k//32)+j//32
            word = words[w*64 + (j%32)//8*16 + r%16]
            result[r,j] = book[(word >> (4*(j%8))) & 15]
    return result


def pack_lut(codes, levels):
    n,k = codes.shape
    check((n,k) == (512,2048), "lut shape")
    book = np.r_[-levels[::-1], levels]
    reverse = np.full(45, 255, dtype=np.uint8)
    reverse[book+22] = np.arange(16)
    indices = reverse[codes+22].reshape(n//16,16,k//32,4,8)
    pairs = indices[...,::2] | (indices[...,1::2] << 4)
    packed = np.ascontiguousarray(pairs.transpose(0,2,3,1,4)).view("<u4").ravel()
    decoded = restore_lut(packed, book, n, k)
    check(packed.nbytes == 524288 and np.array_equal(codes, decoded), "lut packed codes")
    return packed, decoded


def roundtrip(codes, levels):
    return pack_lut(codes, levels)[1]


class Mixed(TagFree):
    parts = {"ordered": (), "mid_gate": ("gate",), "mid_up": ("up",), "mid_both": ("gate","up")}
    start, stop = 16, 32

    def __init__(self, weights):
        super().__init__(weights)
        size = weights.size_report()
        levels = self.books["lut4"]
        book = np.r_[-levels[::-1], levels]
        roundtrip(np.tile(book, (512,128)), levels)
        for name, parts in self.parts.items():
            payload = 22614987264 + self.table.nbytes - (self.stop-self.start)*len(parts)*256*32768
            print("mixed bytes including signs", name, payload, 8*payload/size["trunk_weights"], flush=True)

    def load(self, routed):
        super().load(routed)
        self.seen = {arm:set() for arm in self.parts}
        self.banks = {False:{}, True:{}}
        self.maxima = {arm:0. for arm in self.parts}

    def selected(self, routed, part):
        return self.start <= routed.index < self.stop and part in self.parts[routed.arm]

    def encode(self, routed, part, e):
        if not self.selected(routed, part):
            return Packed.encode(self, routed, part, e)
        codes, scale, _, bits = self.fit_book(routed, part, e, self.books["lut4"])
        return roundtrip(codes, self.books["lut4"]), scale, None, bits

    def tail_reference(self, routed, part, e):
        if self.selected(routed, part):
            return self.fit_book(routed, part, e, self.books["lut4"])
        return RowScaled.encode(self, routed, part, e)

    def linear(self, routed, part, e, x):
        if routed.arm == "gguf":
            return RowScaled.linear(self, routed, part, e, x)
        self.cache = self.banks[self.selected(routed, part)]
        self.checked = self.seen[routed.arm]
        y = Packed.linear(self, routed, part, e, x)
        if part == "gate":
            self.maxima[routed.arm] = max(self.maxima[routed.arm], float(np.max(np.abs(y.numpy()))))
        return y
