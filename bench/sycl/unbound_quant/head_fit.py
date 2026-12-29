"""Real Unbound output weights for the independent signed DPAS head screen."""

from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import os
import numpy as np
import torch
from full_weights import check

N, K = 248320, 2048
B = K // 32
TRUNKS = ("gguf", "ordered", "mid_both")
WIDTHS = (8, 6, 4)
PROJECTIONS = (8, "cov6", "whole6")


def fit(flat, bits):
    """Fit real-valued signed code groups. Constrain the scale to the actual FP16 lattice."""
    check(
        flat.ndim == 2 and flat.shape[1] == 32 and bits in (4, 6) and np.isfinite(flat).all(),
        "head fit inputs",
    )
    edge = 1 << (bits - 1)
    x = flat.astype(np.float64)
    peak = np.abs(x).max(axis=1)
    score = np.full(len(x), np.inf)
    units = np.zeros(len(x), np.float16)
    codes = np.zeros(x.shape, np.int8)
    for direction in (1.0, -1.0):
        # Both signs matter for the extra negative integer.
        y = direction * x
        first = np.maximum(-y.min(axis=1) / edge, y.max(axis=1) / (edge - 1))
        for start in (first, peak / edge, 0.9 * first):
            d = start
            for _ in range(4):
                h = np.maximum(d, 2.0**-14).astype(np.float16)
                s = h.astype(np.float64)
                q = np.clip(np.rint(y / s[:, None]), -edge, edge - 1)
                residual = y - q * s[:, None]
                trial = np.einsum("ij,ij->i", residual, residual)
                take = trial < score
                score[take] = trial[take]
                units[take] = direction * h[take]
                codes[take] = q[take].astype(np.int8)
                denom = np.einsum("ij,ij->i", q, q)
                d = np.einsum("ij,ij->i", y, q) / np.maximum(denom, 1.0)
    units[peak == 0] = 0
    check(np.isfinite(score).all() and np.isfinite(units).all(), "head unit range")
    return codes, units


def pack(q, d, bits):
    check(
        bits in WIDTHS
        and q.dtype == np.int8
        and d.dtype == np.float16
        and len(d)
        and len(d) % (16 * B) == 0
        and q.shape == (len(d), 32)
        and q.min() >= -(1 << (bits - 1))
        and q.max() < (1 << (bits - 1))
        and np.isfinite(d).all(),
        "wire shape",
    )
    tiles = len(d) // 16
    wire = np.zeros((tiles, 8 + 16 * bits), dtype="<u4")
    # [group][K block][weight plane][K word][column within 16]
    wire[:, :8].view("<u2")[:] = d.view("<u2").reshape(-1, 16, B).transpose(0, 2, 1).reshape(tiles, 16)
    values = q.reshape(-1, 16, B, 32).transpose(0, 2, 1, 3).reshape(tiles, 16, 32).astype(np.uint8)
    for shift, width in ((0, 4), (4, 2)) if bits == 6 else ((0, bits),):
        per = 32 // width
        u = wire[:, 8 + 16 * shift : 8 + 16 * (shift + width)].reshape(tiles, width, 16)
        for j in range(per):
            a = values[:, :, j::per].transpose(0, 2, 1)
            u |= ((a.astype(np.uint32) >> shift) & ((1 << width) - 1)) << (j * width)

    # Inverse uses each original output row and K position, independently
    # of the loop over interleaved planes above.
    def rows(x):
        return x.reshape(-1, B, 16).transpose(0, 2, 1).ravel()

    check(np.array_equal(rows(wire[:, :8].view("<u2")), d.view("<u2")), "unit permutation")
    for j in range(32):
        width = min(bits, 4) if bits < 8 else 8
        at = 8 + 16 * (j * width // 32)
        raw = (wire[:, at : at + 16] >> (j * width % 32)) & ((1 << width) - 1)
        if bits == 6:
            at = 72 + 16 * (j // 16)
            raw += ((wire[:, at : at + 16] >> (2 * (j % 16))) & 3) * 16
        check(
            np.array_equal(rows(raw), q[:, j].view(np.uint8) & ((1 << bits) - 1)), "head code permutation"
        )
    return wire


def reference():
    import head_cov
    import head_whole

    head_cov.selfcheck(fit)
    head_whole.selfcheck(fit)
    x = np.zeros((16 * B, 32), np.float32)
    x[:] = (np.arange(32, dtype=np.float32) - 16) * 2**-10
    x[0] = 0
    x[1::2] *= -1
    for bits in WIDTHS:
        edge = 1 << (bits - 1)
        integer = (np.arange(x.size).reshape(x.shape) % (edge * 2) - edge).astype(np.int8)
        units = np.full(len(x), -0.5, np.float16)
        z = pack(integer, units, bits)
        check(z.nbytes == 16 * K * (bits / 8 + 1 / 16), "packed size")
        print("head wire", bits, sha256(z).hexdigest(), flush=True)
        if bits == 8:
            continue
        exact = integer.astype(np.float32) * 0.03125
        exact[0] = 0.0
        for data in (exact, -exact, x):
            q, d = fit(data, bits)
            recovered = q.astype(np.float32) * d.astype(np.float32)[:, None]
            if data is not x:
                check(np.array_equal(data, recovered), "signed code coverage")
            check(d[0] == 0 and np.all(q[0] == 0), "zero block")
            for row in (1, 2, 17, len(x) - 1):
                unit = float(d[row])
                valid = np.arange(-edge, edge)
                err = (data[row, :, None] - valid * unit) ** 2
                use = err[np.arange(32), q[row].astype(int) + edge]
                check(np.array_equal(err.min(axis=1), use), "independent signed nearest")
        print("head unit checks", bits, flush=True)


def prepare(path, weights, head, hidden, labels, arms, calibration):
    import head_cov
    import head_whole

    check(
        arms == ("teacher", *TRUNKS)
        and labels.shape in ((24, 111), (48, 111))
        and head.shape == (N, K)
        and not any(path.iterdir()),
        "head inputs",
    )
    t, raw = weights.tensors["output.weight"]
    check(t.type_name == "Q8_0" and raw.shape == (N, 34 * B), "head storage")
    for name, arr in zip(TRUNKS, hidden[1:], strict=True):
        check(tuple(arr.shape) == (*labels.shape, K) and torch.isfinite(arr).all(), "head hidden")
        arr.contiguous().numpy().astype("<f4", copy=False).tofile(path / name)
    labels.cpu().numpy().astype("<i8").tofile(path / "labels")
    h = head_cov.gram(calibration)
    a = head_whole.factors(calibration, h)
    costs = np.zeros(3, np.float64)
    cov_sse = 0.0
    chunks = 0
    for width in (8, 6):
        sse = 0.0
        target = path / ("8" if width == 8 else "cov6")
        second = (path / "whole6").open("xb") if width == 6 else nullcontext()
        with target.open("xb") as stream, second as fitted:
            for start in range(0, N, 2048):
                sl = slice(start, start + 2048)
                w = head[sl].numpy().reshape(-1, 32)
                if width == 8:
                    data = raw[sl].reshape(-1, 34)
                    d = data[:, :2].copy().view("<f2").reshape(-1)
                    q = data[:, 2:].copy().view(np.int8)
                    check(
                        np.array_equal(
                            d.astype(np.float32)[:, None] * q,
                            weights.read("output.weight", sl).numpy().reshape(-1, 32),
                        ),
                        "GGUF head agreement",
                    )
                else:
                    q, d = fit(w, width)
                    qc, dc, loss = head_whole.refit(w, q, d, a)
                    q, d, _ = head_cov.refit(w, q, d, h)
                    costs += loss
                    chunks += len(dc)
                    diff = w.astype(np.float64) - dc.astype(np.float64)[:, None] * qc
                    cov_sse += np.einsum("ij,ij", diff, diff)
                    pack(qc, dc, 6).tofile(fitted)
                delta = w.astype(np.float64) - d.astype(np.float64)[:, None] * q
                sse += np.einsum("ij,ij", delta, delta)
                pack(q, d, width).tofile(stream)
        check(target.stat().st_size == N * B * (4 * width + 2), "projection extent")
        print("real head", target.name, target.stat().st_size, "MSE", sse / (N * K), flush=True)
    check(
        chunks == N * B and costs[2] < costs[0] and (path / "whole6").stat().st_size == N * B * 26,
        "whole6 coverage",
    )
    print(
        "real head whole6",
        N * B * 26,
        "MSE",
        cov_sse / (N * K),
        "costs",
        *costs,
        "blocks",
        chunks,
        flush=True,
    )


def begin(weights, head, hidden, labels, arms, calibration):
    folder = Path(os.environ["STRATA_HEAD_DATA"]).resolve(strict=True)
    check(
        folder.parent == Path("/tmp")
        and folder.name.startswith("strata-head-input-")
        and folder.stat().st_uid == os.getuid()
        and not folder.stat().st_mode & 0o077,
        "private head folder",
    )
    prepare(folder, weights, head, hidden, labels, arms, calibration)
    return np.memmap(folder / "teacher", mode="w+", dtype="<f4", shape=(*labels.shape, N))


def seal(buffer, metrics):
    import hashlib

    buffer.flush()
    path = Path(buffer.filename).parent
    np.save(path / "control.npy", metrics, allow_pickle=False)
    for item in sorted(path.iterdir()):
        with item.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        print("data", item.name, item.stat().st_size, value, flush=True)


def synthetic():
    folder = Path(os.environ["STRATA_HEAD_DATA"])
    check(
        folder.resolve(strict=True).parent == Path("/tmp")
        and folder.name.startswith("strata-head-input-")
        and folder.stat().st_uid == os.getuid()
        and not folder.stat().st_mode & 0o077
        and not any(folder.iterdir()),
        "private synthetic folder",
    )
    for name in PROJECTIONS:
        b = 8 if name == 8 else 6
        # Cycle all signed codes in every word lane, with both unit signs.
        edge = 1 << (b - 1)
        i = np.arange(16 * B * 32).reshape(16 * B, 32)
        q = (((i * 13 + i // 32) % (2 * edge)) - edge).astype(np.int8)
        d = (np.where(i[:, 0] % 96 == 32, -1.0, 1.0) * (1 + np.arange(16 * B) % 53) / 2048).astype(
            np.float16
        )
        if name == "whole6":
            q = q[:, ::-1].copy()
            d = -d
        z = pack(q, d, b).tobytes()
        with (folder / str(name)).open("xb") as stream:
            for _ in range(N // 16 // 10):
                stream.write(z * 10)
    f = np.arange(8 * K).reshape(8, K)
    real = ((f * 3 + f // K) % 131 - 65).astype("<f4") / 17.0
    real[0] = 0.0
    real[1, :32] = 0.0
    real[2, 32:64] = np.float32(0.00001)
    real.astype("<f4").tofile(folder / "synthetic")
    for item in sorted(folder.iterdir()):
        import hashlib

        with item.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        print("data", item.name, item.stat().st_size, value, flush=True)
