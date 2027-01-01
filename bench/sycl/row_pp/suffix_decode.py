"""CPU controls for routed projection weights, integer activations and ordered SiLU."""

import numpy as np
from numba import njit, prange
import torch
from torch.nn import functional as F

from full_weights import PARTS, check
from row_scaled import RowScaled, product, rotate
from suffix_experts import FixedRows


@njit(parallel=True)
def integer_rows(a, codes, offsets):
    # Parallelize independent experts, keeping the checked INT32 dot.
    y = np.empty((len(a), codes.shape[1]), np.int32)
    for e in prange(256):
        start, end = offsets[e], offsets[e+1]
        if end > start:
            y[start:end] = product(a[start:end], codes[e])
    return y


@njit(parallel=True)
def inverse_rows(codes, units, signs):
    # D*H is the adjoint of the activation rotation H*D. The integer
    # butterfly fits comfortably in INT32 even for the largest 6-bit tag.
    size = codes.shape[1]
    out = np.empty(codes.shape, np.float32)
    for row in prange(len(codes)):
        u = codes[row].astype(np.int32)
        width = 1
        while width < size:
            for start in range(0, size, width * 2):
                for j in range(start, start+width):
                    a, b = u[j], u[j+width]
                    u[j], u[j+width] = a+b, a-b
            width *= 2
        scale = np.float64(units[row]) / (4096.0 * np.sqrt(np.float64(size)))
        for j in range(size):
            out[row, j] = np.float32(u[j] * scale * signs[j])
    return out


def inverse(codes, units, signs):
    e, n, k = codes.shape
    v = inverse_rows(codes.reshape(e*n, k), units.reshape(-1), signs).reshape(e, n, k)
    # Independently construct two columns of the signed Sylvester matrix.
    # Test all rows, including tags whose top code plane is signed.
    indexes = np.arange(k, dtype=np.uint32)
    for column in (0, k - 3):
        parity = np.bitwise_count(indexes & column).astype("i4") & 1
        direction = (1 - 2 * parity) * int(signs[column])
        sums = codes @ direction
        expected = (sums * (units.astype("d") / (4096.0 * np.sqrt(float(k))))).astype("f")
        check(np.array_equal(expected, v[:, :, column]), "inverse transform")
    return torch.from_numpy(v)


def prepare(x, signs):
    rotated = rotate(x, signs)
    peak = np.abs(rotated).max(axis=1, keepdims=True)
    d = np.where(peak == 0, np.float32(0), np.maximum(peak / 127, np.float32(1.e-30)))
    a = np.rint(rotated / np.where(d == 0, np.float32(1), d)).clip(-127, 127)
    check(np.isfinite(d).all() and np.isfinite(a).all(), "activation range")
    return a.astype("i1"), d


def validate_projections():
    # Include a fully empty middle expert range and owners at both ends.
    rng = np.random.default_rng(64176)
    for k, bound in ((512, 2449), (2048, 589)):
        x = rng.standard_normal((7, k), dtype=np.float32)
        x[0] = 0
        signs = rng.choice(np.array([-1, 1], dtype=np.float32), k)
        a, step = prepare(x, signs)
        check(a.dtype == np.int8 and step.dtype == np.float32 and
              not np.any(a[0]) and step[0, 0] == 0 and (np.abs(a[1:]).max(1) == 127).all(),
              "activation preflight")
        c = rng.integers(-bound, bound + 1, (256, 4, k), dtype=np.int16)
        owners = np.array([0, 0, 0, 128, 255, 255, 255])
        offsets = np.concatenate(([0], np.bincount(owners, minlength=256).cumsum()))
        a[1:3] = np.array([[127], [-127]], dtype=np.int8)
        c[0, :2] = np.array([[bound], [-bound]], dtype=np.int16)
        dots = integer_rows(a, c, offsets)
        ref = np.stack([c[e].astype("i8") @ row.astype("i8") for e, row in zip(owners, a, strict=True)])
        check(dots.dtype == np.int32 and np.array_equal(dots, ref), "signed dot endpoints")

        units = np.full((256, 4), 0.125, dtype=np.float32)
        restored = inverse(c, units, signs).numpy()
        # For four full rows also compare every column to a dense, independently
        # generated Sylvester matrix. Form the integer sums before normalization.
        j = np.arange(k, dtype=np.uint32)
        parity = np.bitwise_count(j[:, None] & j).astype("i4") & 1
        exact = c[0].astype("i4") @ (1 - 2 * parity)
        want = (exact * signs * (np.float64(0.125) / (4096 * np.sqrt(float(k))))).astype("f")
        check(np.array_equal(restored[0], want), "inverse columns")
    print("projection endpoints passed", flush=True)


def fixed_silu(gate, order):
    # A future assignment changes the position of earlier tokens in a
    # flat expert-major array. Put each token/choice in its own fixed
    # position before calling the same 32-row SiLU as the weight control.
    rows, cols = gate.shape
    check(cols == 512 and order.shape == (rows,), "SiLU shape")
    normalized = gate.new_zeros(((rows + 31) // 32 * 32, cols))
    normalized[order] = gate
    for first in range(0, len(normalized), 32):
        normalized[first:first+32] = F.silu(normalized[first:first+32])
    return normalized[order]


class PairTrace:
    """Keep the original A8 pipeline live for just one matched prefix."""

    def __init__(self, length):
        self.length = length
        self.a = None
        self.changed = False
        self.isolated = 0

    def record(self, layer, order, x, ids, routing, gate, up, activated, middle, down, y, out):
        from suffix_experts import bits

        n = self.length * 8
        rank = order.argsort()[:n]
        fields = dict(x=x[:self.length], ids=ids[:self.length], route=routing[:self.length],
                      gate=gate[rank], up=up[rank], silu=activated[rank], middle=middle[rank],
                      step=torch.from_numpy(down[1])[rank], a=torch.from_numpy(down[0])[rank],
                      y=y[rank], out=out[:self.length])
        if self.a is None:
            self.a, self.rank = fields, rank
            return
        different = {}
        for key, b in fields.items():
            a = self.a[key]
            mask = bits(a) != bits(b)
            count = int(mask.sum())
            if count:
                i, j = mask.nonzero()[0].tolist()
                m = float((a.float() - b.float()).abs().max())
                different[key] = (count, m, i, j, a[i, j].item(), b[i, j].item())
        print("legacy fields", layer, len(gate), n, int((rank != self.rank).sum()),
              different, flush=True)
        check(not set(different).intersection(("x", "ids", "route", "gate", "up")),
              "prefix diverged before SiLU")
        if "silu" in different:
            # Test for a position dependence with identical complete input
            # rows, identical neighbours (zeros), and one activation call.
            _, _, i, j, left, right = different["silu"]
            p, q = int(self.rank[i]), int(rank[i])
            sample = fields["gate"][i]
            synthetic = torch.zeros_like(gate)
            synthetic[p] = synthetic[q] = sample
            raw = F.silu(synthetic)
            normal = fixed_silu(synthetic, torch.arange(len(gate)))
            truth = F.silu(sample.double())[j].item()
            actual = (raw[p, j].item(), raw[q, j].item())
            same = torch.equal(bits(normal[p]), bits(normal[q]))
            print("legacy isolate", layer, i, j, p, q, sample[j].item(), left, right,
                  *actual, truth, normal[p, j].item(), int(same), flush=True)
            check(same and p != q and actual == (left, right), "SiLU witness")
            self.isolated += 1
        check(not different or "silu" in different, "unexplained legacy difference")
        self.changed = "out" in different
        self.a = self.rank = None


class Physical(FixedRows):
    """Only the experts vary. All arms use the original GGUF dense weights."""

    def __init__(self, weights, index, bank):
        super().__init__(weights, index)
        self.arm = self.variant = "gguf"
        self.codes, self.units, self.restored = {}, {}, {}
        self.bank = bank
        bank.signs = {}
        bank.cache = {}
        bank.max_gate = 0.
        for k in (2048, 512):
            rng = np.random.default_rng(570 + 2*index + int(k == 512))
            bank.signs[k] = rng.choice(np.array([-1, 1], "f"), k)
        bank.bind_strip(index)
        bank.checked = set(PARTS)
        check(bank.base + 256 * bank.stride <= bank.data.nbytes and
              (index != 39 or bank.base + 256 * bank.stride == bank.data.nbytes), "packed extent")
        for part in PARTS:
            k = 512 if part == "down" else 2048
            n = 1048576 // k
            six = k == 512 and index >= 5
            codes = np.empty((256, n, k), np.int16)
            units = np.empty((256, n), np.float32)
            for expert in range(256):
                c, u, bits = bank.read_strip(index, part, expert, audit=True)
                check(bits == (6 if six else 4), "packed type")
                codes[expert], units[expert] = c, u
            check(np.abs(codes).max() <= (2449 if six else 589), "integer range")
            self.restored[part] = inverse(codes, units, bank.signs[k])
            self.codes[part], self.units[part] = codes, units
        self.verified = set()
        self.counts = {}
        self.trace = None

    def linear(self, part, e, x):
        if self.variant == "gguf":
            return super().linear(part, e, x)
        check(self.variant == "weight", "unexpected FP32 path")
        return F.linear(x, self.restored[part][e])

    def project_integer(self, part, prepared, offsets, owners):
        a, step = prepared
        raw = integer_rows(a, self.codes[part], offsets)
        if (self.variant, part) not in self.verified:
            for i in (0, len(a) // 2, len(a)-1):
                expert = int(owners[i])
                expected = self.codes[part][expert].astype("i8") @ a[i].astype("i8")
                check(np.array_equal(raw[i], expected), "integer projection")
            self.verified.add((self.variant, part))
        y = (raw.astype("f") * self.units[part][owners]) * (step / 4096)
        check(np.isfinite(y).all(), "nonfinite expert output")
        return torch.from_numpy(y)

    def forward(self, x, indices, routing):
        self.counts[self.variant] = self.counts.get(self.variant, 0) + 1
        if self.variant in ("gguf", "weight"):
            return super().forward(x, indices, routing)
        check(self.variant in ("a8", "ordered"), "activation control")
        check(x.dtype == routing.dtype == torch.float32 and
              indices.shape == routing.shape == (len(x), 8), "expert input")
        keys = indices.sort(-1).values
        check(keys.min() >= 0 and keys.max() < 256 and
              torch.all(keys[:, 1:] > keys[:, :-1]), "unique expert assignments")
        self.routes = indices.clone()
        owners, order = torch.sort(indices.flatten(), stable=True)
        tokens, slots = order // 8, order % 8
        offsets = F.pad(owners.bincount(minlength=256).cumsum(0), (1, 0)).numpy()
        owners = owners.numpy()
        check(offsets.shape == (257,) and offsets[-1] == len(x)*8, "group extent")
        a, steps = prepare(x.contiguous().numpy(), self.bank.signs[2048])
        shared = a[tokens.numpy()], steps[tokens.numpy()]
        gate, up = (self.project_integer(p, shared, offsets, owners) for p in ("gate", "up"))
        if self.variant == "ordered":
            middle = self.bank.handoff(gate, up)
        else:
            activated = F.silu(gate) if self.trace is not None else fixed_silu(gate, order)
            middle = activated * up
        down = prepare(middle.contiguous().numpy(), self.bank.signs[512])
        y = self.project_integer("down", down, offsets, owners)
        if self.counts[self.variant] == 1:
            self.compare_scalar(x, tokens, offsets, gate, up, middle, y)
        out = torch.zeros_like(x)
        for e in range(256):
            start, end = offsets[e:e + 2]
            if end > start:
                r, cols = tokens[start:end], slots[start:end]
                out.index_add_(0, r, y[start:end] * routing[r, cols, None])
        if self.trace is not None:
            self.trace.record(self.index, order, x, indices, routing, gate, up, activated,
                              middle, down, y, out)
        return out

    def compare_scalar(self, x, tokens, offsets, gate, up, middle, y):
        e = int(np.argmax(np.diff(offsets)))
        start = offsets[e]
        end = min(start + 3, offsets[e+1])
        r = tokens[start:end]
        self.arm = "ordered"
        try:
            for part, original, expected in zip(PARTS, (x[r], x[r], middle[start:end]),
                                                (gate, up, y), strict=True):
                self.bank.cache[part, e] = self.codes[part][e], self.units[part][e]
                result = RowScaled.linear(self.bank, self, part, e, original)
                check(torch.equal(result.view(torch.int32), expected[start:end].view(torch.int32)),
                      "grouped vs single-expert projection")
        finally:
            self.arm = "gguf"
            self.bank.cache.clear()
