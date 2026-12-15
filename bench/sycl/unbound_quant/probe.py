"""Unbound expert numerical screen. Usage and limits in docs/QWEN4_ARC.md."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = (Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M"
         / "Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf")


def require(condition, why):
    if not condition:
        raise RuntimeError(why)


def verify():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    rev = git("rev-parse", "HEAD").decode().strip()
    require(sys.argv[1:] in ([rev], [rev, "--bf16"], [rev, "--held-out"]) and sys.flags.isolated
            and sys.dont_write_bytecode, "use -IB and full HEAD")
    for p in (HERE / "probe.py", HERE / "integer_groups.py", HERE / "comparison.py",
              HERE / "bf16_slices.py", ROOT / "tools/gguf_reader.py",
              ROOT / "docs/QWEN4_ARC.md"):
        require(p.read_bytes() == git("show", f"{rev}:{p.relative_to(ROOT)}"), p)
    require(os.getenv("OPENBLAS_NUM_THREADS") == "1", "one BLAS thread")
    require(hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest() ==
            "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "Python")
    import numpy as np
    require(np.__version__ == "2.5.3" and
            hashlib.sha256(Path(np._core._multiarray_umath.__file__).read_bytes()).hexdigest() ==
            "ceec5ba13ab88318632307fdd2df74f317fa293ce77be559c4298ddd1f4306b0", "NumPy")
    with MODEL.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() ==
                "fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d", "Unbound shard 1")
    print("inputs verified", rev, flush=True)


def read_q6(f, offset, rows, width):
    f.seek(offset)
    n = rows * width // 256
    blocks = np.frombuffer(f.read(210 * n), dtype=np.uint8).reshape(n, 210)
    low = blocks[:, :128].reshape(n, 2, 64)
    high = blocks[:, 128:192].reshape(n, 2, 1, 32)
    q = np.concatenate((low & 15, low >> 4), axis=-1).reshape(n, 2, 4, 32)
    q |= ((high >> np.arange(0, 8, 2, dtype=np.uint8)[:, None]) & 3) << 4
    gains = blocks[:, 192:208].view(np.int8).astype('f')
    scale = blocks[:, 208:].copy().view('<f2').astype('f')
    return ((q.astype('f').reshape(n, 16, 16) - 32) * (scale * gains)[..., None]).reshape(rows, width)


def uniform(w, size):
    v = w.reshape(len(w), -1, size)
    s = np.maximum(np.maximum(v.max(2) / 7, -v.min(2) / 8), 2**-24).astype('<f2').astype('f')
    return (np.rint(v / s[..., None]).clip(-8, 7) * s[..., None]).reshape(w.shape)


def main():
    model = GGUFFile(MODEL)
    expected = {f"blk.{layer}.ffn_{part}_exps.weight":
                ([512, 2048, 256] if part == "down" else [2048, 512, 256])
                for layer in range(40) for part in ("gate", "up", "down")}
    tensors = [t for t in model.tensors if t.name in expected]
    require(len(tensors) == 120 and {t.name: t.shape for t in tensors} == expected, "expert inventory")
    print("expert payload bytes", sum(t.expected_bytes() for t in tensors), "weights",
          sum(t.elements for t in tensors))
    rng = np.random.default_rng(5600)
    with MODEL.open("rb") as f:
        for width in (2048, 512):
            source = [t for t in tensors if t.type_name == "Q6_K" and t.shape[0] == width]
            require(source, "Q6_K coverage")
            w = np.vstack([read_q6(f, model.data_start + t.offset + e * t.expected_bytes() // 256, 16, width)
                           for t in source for e in (0, 127, 255)])
            x = rng.integers(-127, 128, size=(16, width), dtype=np.int16).astype(np.int8)
            oracle = w.astype('d') @ x.astype('d').T

            def report(label, bpw, restored):
                y = restored.astype('d') @ x.astype('d').T
                print(width, len(source), len(w), label, bpw, np.linalg.norm(restored-w)/np.linalg.norm(w),
                      np.linalg.norm(y-oracle)/np.linalg.norm(oracle), flush=True)

            report("row", 4 + 16/width, uniform(w, width))
            report("fp16g32", 4.5, uniform(w, 32))
            for group in (32, 16, 8):
                packed = encode(w, group)
                weight = packed.expand()
                dot = weight.astype(np.int32) @ x.astype(np.int32).T
                for col, a in enumerate(x):
                    require(np.array_equal(avx2_reference(weight, a), dot[:, col]), "integer mismatch")
                if group == 8:
                    vnni = xe2_vnni(*xe2_pack(packed))
                    decoded = vnni.view('i1').reshape(len(w)//16, -1, 8, 16, 4)
                    restored = decoded.transpose(0, 3, 1, 2, 4).reshape(w.shape)
                    require(np.array_equal(restored, weight), "Xe2 weight order")
                    for start in (0, 8):
                        tile = xe2_dot(vnni, x[start:start+8])
                        require(np.array_equal(tile, dot[:, start:start+8]), "Xe2 tiled product")
                    for col, a in enumerate(x):
                        require(np.array_equal(avx2_deferred(packed, a), dot[:, col]), "AVX2 gain")
                report(f"i4g{group}", packed.bpw(), weight * packed.scale[:, None].astype('f'))


if __name__ == "__main__":
    verify()
    sys.path[:0] = [str(HERE), str(ROOT / "tools")]
    import numpy as np
    from gguf_reader import GGUFFile
    from integer_groups import avx2_deferred, avx2_reference, encode, xe2_dot, xe2_pack, xe2_vnni
    if sys.argv[-1] in ("--bf16", "--held-out"):
        from comparison import compare
        compare(GGUFFile(MODEL), read_q6, held_out=sys.argv[-1] == "--held-out")
    else:
        main()
