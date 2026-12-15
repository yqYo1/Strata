"""Matched BF16 and mixed trunk rows. Called by the verified probe."""
from collections import defaultdict
import hashlib

import numpy as np

from bf16_slices import ROWS, first_row, selections, target
from integer_groups import avx2_deferred, encode, pack_fixed, unpack_fixed, xe2_dot, xe2_pack, xe2_vnni


def fixed(w, vectors):
    p = encode(w, 8, share_tail=True)
    payload = pack_fixed(p)
    restored = unpack_fixed(payload)
    if payload.nbytes * 256 != w.size * 144 or any(
            not np.array_equal(getattr(p, field), getattr(restored, field))
            for field in ("codes", "gains", "scale")):
        raise ValueError("fixed payload mismatch")
    weight = restored.expand()
    b = xe2_vnni(*xe2_pack(restored))
    a = vectors.T.astype(np.int8)
    expected = weight.astype(np.int32) @ a.astype(np.int32).T
    for i in (0, 8):
        if not np.array_equal(xe2_dot(b, a[i:i+8]), expected[:, i:i+8]):
            raise ValueError("fixed Xe2 product")
    for i, row in enumerate(a):
        if not np.array_equal(avx2_deferred(restored, row), expected[:, i]):
            raise ValueError("fixed AVX2 product")
    return weight * restored.scale[:, None].astype('f')


def q4_k(data):
    blocks = np.frombuffer(data, dtype='u1').reshape(-1, 144)
    factors = blocks[:, :4].copy().view('<f2').astype('f')
    a, b, c = np.split(blocks[:, 4:16], 3, axis=1)
    scales = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4)))
    mins = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4)))
    packed = blocks[:, 16:].reshape(len(blocks), 4, 32)
    q = np.stack((packed & 15, packed >> 4), axis=2).reshape(len(blocks), 8, 32)
    return (factors[:, 0:1] * scales)[..., None] * q - (factors[:, 1:] * mins)[..., None]


def original(f, offset, kind, k, read_q6):
    f.seek(offset)
    if kind == "Q4_K":
        return q4_k(f.read(ROWS*k//256*144)).reshape(ROWS, k)
    if kind == "Q6_K":
        return read_q6(f, offset, ROWS, k)
    if kind == "Q8_0":
        b = np.frombuffer(f.read(ROWS*k//32*34), dtype="u1").reshape(-1, 34)
        return (b[:, :2].copy().view('<f2').astype('f') * b[:, 2:].view('i1')).reshape(ROWS, k)
    raise ValueError(kind)


def compare(model, read_q6, *, held_out):
    raw = target(held_out).read_bytes()
    digest = ("581f21cdc68734593564dc03267a4e4b1e80f348702ec66ee98b76dbeda400c0" if held_out else
              "9309201233afffbfad4873c9a52212e9f935a130fc75f63a6472c5d2f2a7339b")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("BF16 sample")
    bf = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    rng = np.random.default_rng(570 if held_out else 5600)
    x = {k: rng.integers(-127, 128, (16, k), dtype=np.int16).astype('d').T for k in (2048, 512)}
    table = {t.name: t for t in model.tensors}
    errors = defaultdict(lambda: np.zeros((6, 2), dtype='d'))
    count = 0
    ratios_per_slice = []
    with model.path.open("rb") as f:
        for layer, part, expert, k in selections(held_out):
            name = f"blk.{layer}.ffn_{part}_exps.weight"
            t = table[name]
            if t.shape != [k, 1048576//k, 256]:
                raise ValueError(name)
            w = bf[count:count+ROWS*k].reshape(ROWS, k)
            count += w.size
            offset = model.data_start + t.offset
            offset += (expert*t.shape[1] + first_row(held_out)) * (t.expected_bytes()//(256*t.shape[1]))
            ref = original(f, offset, t.type_name, k, read_q6)
            if not 0 < np.linalg.norm(w-ref) < 0.30*np.linalg.norm(w):
                raise ValueError(("BF16 mismatch", name, expert))
            versions = [ref]
            for group in (8, 16):
                p = encode(w, group)
                versions.append(p.expand() * p.scale[:, None].astype('f'))
            versions.append(versions[1] if t.type_name == "Q4_K" else ref)
            versions.append(fixed(w, x[k]) if t.type_name == "Q4_K" else ref)
            for i, delta in enumerate([w] + [w-v for v in versions]):
                diff = delta.astype('d')
                values = np.sum(diff**2), np.sum((diff @ x[k])**2)
                if i == 1:
                    baseline = np.array(values)
                if i == 5 and t.type_name == "Q4_K":
                    ratios_per_slice.append(np.sqrt(values / baseline))
                for key in ("all", part, t.type_name):
                    errors[key][i] += values
    if count != len(bf):
        raise ValueError("sample length")
    print("weights", count, "pairs of weight/product relative errors: GGUF G8 G16 mixed fixed")
    for key, value in errors.items():
        ratios = np.sqrt(value[1:] / value[0])
        if not np.isfinite(ratios).all():
            raise ValueError(key)
        print(key, *(f"{x:.8f}" for x in ratios.flat))
    changed = np.array(ratios_per_slice)
    if not np.isfinite(changed).all():
        raise ValueError("undefined slice ratio")
    print("changed", len(changed), "wins", (changed < 1).sum(0), "worst", changed.max(0))
