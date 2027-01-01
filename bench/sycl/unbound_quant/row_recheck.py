"""Evaluate the shipped row-v1 bytes on disjoint repository passages."""
from pathlib import Path
import hashlib
import subprocess

from numba import njit
import numpy as np

from full_weights import BASE, PARTS, check
from row_scaled import RowScaled
from row_export import verify_strip

SOURCE = "725fa9c127752b4ff61a80bdf29d0f61209ee00a"
OVERLAY = BASE / "row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"
GATE = 524288 + 32768 + 1024


def passages(tokenizer, prior):
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)
    git("merge-base", "--is-ancestor", SOURCE, "HEAD")
    folder = "bench/results/2026-10-15-pr6-recovery-audit/"
    jp = git("ls-tree", "-r", "--name-only", SOURCE, folder).decode().splitlines()
    jp = [s for s in jp if s.endswith(".ja.md")][:8]
    en = [f"docs/{s}.md" for s in ("HOW_IT_WORKS", "DETAILS", "AI_SETUP", "BENCHMARKS",
                                     "INSTALL", "MODELS", "MCP_SERVER", "TROUBLESHOOTING")]
    py = [f"serve/{s}.py" for s in ("responses", "images", "config_file", "mcp",
                                     "runconfig", "prometheus", "server", "cpu_affinity")]

    def chunks(ids):
        return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}
    seen = set()
    for text in prior:
        seen.update(chunks(tokenizer.encode(text, add_special_tokens=False).ids))
    result = []
    for name in jp + en + py:
        text = git("show", SOURCE+":"+name).decode()
        # Start each example on a line boundary, without concatenating files.
        lines = text.splitlines(keepends=True)
        starts = [i for i, line in enumerate(lines) if line.strip()]
        selected = []
        for fraction in (1, 3):
            for i in starts[len(starts)*fraction//5:]:
                ids = tokenizer.encode("".join(lines[i:i+100]), add_special_tokens=False).ids[:112]
                if len(ids) == 112 and seen.isdisjoint(chunks(ids)):
                    result.append(ids)
                    seen.update(chunks(ids))
                    selected.append(i+1)
                    break
        check(len(selected)==2, (name, selected))
        print("passage", name, *selected, flush=True)
    check(len(result)==48, "passage count")
    print("token digest", hashlib.sha256(np.asarray(result, dtype="<i4").tobytes()).hexdigest(), flush=True)
    return result


def japanese_passages(tokenizer, prior, previous):
    """Freeze the first 112 tokens per authored document, without replacements."""
    def chunks(ids):
        return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}
    seen = set()
    for ids in previous:
        seen.update(chunks(ids))
    for text in prior:
        seen.update(chunks(tokenizer.encode(text, add_special_tokens=False).ids))
    texts = Path(__file__).with_name("japanese.txt").read_text().strip().split("\n---\n")
    # Freeze membership and order for the stratified document bootstrap.
    for i,sha in enumerate(("259e1a8304a66089d87a9dee14dfb928d86ea38147a03d04e997ca159e42419e",
                            "d5f7492212f2c1185b99dfede0414c272c5abe94db06e181e29decb4f8de5938",
                            "124117ae6d2759a164469c67dfd43446d00bd899a4d2adcf1ddd24b4c0244360")):
        check(hashlib.sha256("\n---\n".join(texts[8*i:8*(i+1)]).encode()).hexdigest()==sha,
              ("Japanese stratum", i))
    samples = []
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:112]
        check(len(ids)==112 and seen.isdisjoint(chunks(ids)), ("Japanese overlap or length", i))
        samples.append(ids)
        seen.update(chunks(ids))
    check(len(samples)==24, "Japanese passage count")
    print("Japanese token digest", hashlib.sha256(np.asarray(samples, dtype="<i4").tobytes()).hexdigest(),
          flush=True)
    return samples


@njit
def unpack(lo, hi, tags, n, k, six):
    codes = np.empty((n,k), np.int16)
    for block in range(n//16):
        for t in range(k//32):
            tile = block*(k//32)+t
            for lane in range(16):
                tag = np.int32(tags[16*tile+lane])
                bias = ((tag & 7)^4)-4
                off = 63+4*bias if six else 15+bias
                for p in range(4):
                    word = lo[64*tile+p*16+lane]
                    upper = np.int64(hi[32*tile+(p//2)*16+lane]) >> (16*(p%2)) if six else np.int64(0)
                    for j in range(8):
                        q = np.int32((word >> (j*4)) & 15)
                        if six:
                            q += np.int32((((upper >> (j*2)) & 3)^2)*16)
                        codes[block*16+lane,32*t+p*8+j] = (2*q-off)*(tag>>3)
    return codes


def preflight():
    from row_packet import pack
    rng = np.random.default_rng(3357)
    for bits in (4,6):
        stride = 1 if bits==4 else 4
        top = (1<<bits)-1
        meta = np.empty((32,4,2), dtype=np.int16)
        meta[...,0] = rng.integers(1,32,(32,4))
        meta[...,1] = top+stride*rng.integers(-4,4,(32,4))
        q = rng.integers(0,top+1,(32,4,32),dtype=np.int16)
        codes = ((2*q-meta[...,1,None])*meta[...,0,None]).reshape(32,128)
        lo, hi, tags, _ = pack(codes, np.ones(32), meta, bits)
        lo, hi, tags = (a.ravel() for a in (lo,hi,tags))
        for a in (lo,hi,tags):
            a.flags.writeable = False
        check(verify_strip(lo,hi,tags,codes,bits), "reference strip")
        check(np.array_equal(unpack(lo,hi,tags,32,128,bits==6),codes), "round trip")
    print("packed preflight passed", flush=True)


class Packed(RowScaled):
    def __init__(self, weights):
        super().__init__(weights)
        self.data = np.memmap(OVERLAY/"experts.bin", dtype="u1", mode="r")
        self.table = np.fromfile(OVERLAY/"row-signs.bin", dtype="<f4").reshape(40,2560)
        check(len(self.data)==19524485120 and (np.abs(self.table)==1).all(), "overlay size or signs")

    def load(self, routed):
        super().load(routed)
        self.bind_strip(routed.index)

    def bind_strip(self, layer):
        check(np.array_equal(np.concatenate([self.signs[2048], self.signs[512]]),
                             self.table[layer]), "packed signs")
        self.stride = 3*(524288+32768)+6144+(262144 if layer>=5 else 0)
        self.gate = GATE
        self.base = 256*(layer*(3*(524288+32768)+6144)+max(layer-5,0)*262144)

    def read_strip(self, layer, part, e, *, audit):
        k = 512 if part=="down" else 2048
        n = 1048576//k
        six = k==512 and layer>=5
        pos = self.base+int(e)*self.stride+PARTS.index(part)*self.gate
        lo = self.data[pos:pos+524288].view("<u4")
        pos += 524288
        hi = self.data[pos:pos+(262144 if six else 0)].view("<u4")
        pos += hi.nbytes
        tags = self.data[pos:pos+32768]
        pos += 32768
        unit = self.data[pos:pos+2*n].view("<f2").astype("f")
        check((tags>=8).all() and (unit>=2**-14).all() and np.isfinite(unit).all(), "packed metadata")
        codes = unpack(lo, hi, tags, n, k, six)
        if audit:
            check(verify_strip(lo,hi,tags,codes,6 if six else 4), "unpacked strip")
        return codes, unit, 6 if six else 4

    def encode(self, routed, part, e):
        first = part not in self.checked
        codes, unit, bits = self.read_strip(routed.index, part, e, audit=first)
        if first:
            ref, scale, _, _ = super().encode(routed,part,e)
            check(np.array_equal(codes,ref) and np.array_equal(unit,scale), "conversion mismatch")
        return codes, unit, None, bits

    def tail_reference(self, routed, part, e):
        return super().encode(routed, part, e)

    def linear(self, routed, part, e, x):
        y = super().linear(routed, part, e, x)
        if routed.arm not in ("ordered", "mid_gate", "mid_up", "mid_both") or part != "gate":
            return y
        gate = y.numpy()
        check(np.isfinite(gate).all(), "nonfinite gate")
        extreme = np.argwhere(np.abs(gate)>=80)
        if len(extreme):
            from row_scaled import rotate
            codes, scales = self.cache[part, e]
            ref, units, _, _ = self.tail_reference(routed,part,e)
            check(np.array_equal(codes,ref) and np.array_equal(scales,units), "tail encoding")
            for row, col in extreme:
                data = x[int(row)].numpy()
                a = rotate(data[None].copy(), self.signs[2048])[0]
                step = np.max(np.abs(a))/np.float32(127)
                check(step>1.e-30, "tail step")
                q = np.rint(a/step).clip(-127,127).astype("i8")
                dot = q @ codes[col].astype("i8")
                value = (np.float32(dot)*scales[col])*(step/np.float32(4096))
                check(value.tobytes()==gate[row,col].tobytes(), "tail dot")
                w, g, _ = routed.source[part]
                v = data.astype("d")
                base = [float(v @ weight[e,int(col)].numpy().astype("d")) for weight in (w,g)]
                position = int(self.positions[row])
                print("outlier", getattr(self,"variant",routed.arm), routed.index, int(e),
                      position//111, position%111, int(col),
                      float(value), *base, flush=True)
        return y

    def handoff(self, gate, up):
        g = gate.numpy()
        mask = np.abs(g)>=80
        if not np.any(mask):
            return super().handoff(gate, up)
        from torch import from_numpy
        limited = np.where(mask, np.float32(0), g)
        out = super().handoff(from_numpy(limited), up).numpy()
        z = g[mask]
        u = up.numpy()[mask]
        self.max_gate = max(self.max_gate, float(np.max(np.abs(z))))
        silu = np.where(z>=80, z, np.float32(-0.))
        neg = (z<=-80) & (z>-110)
        x = z[neg]*np.float32(.5)
        n = np.trunc(x*np.float32(1.4426950408889634)+np.copysign(np.float32(.5),x))
        r = (x-n*np.float32(.693145751953125))-n*np.float32(1.4286068203094172e-6)
        p = np.float32(1/40320)
        for den in (5040,720,120,24,6,2,1,1):
            p = p*r+np.float32(1/den)
        decay = np.ldexp(p,n.astype("i4"))
        silu[neg] = (z[neg]*decay)*decay
        out[mask] = silu*u
        d = z.astype("d")
        ref = d*np.exp(np.minimum(d,0))/(1+np.exp(-np.abs(d)))
        check(np.all(np.abs(silu-ref)<=4.e-7*np.abs(ref)+2.e-45), "tail SiLU")
        check(np.isfinite(out).all(), "tail product")
        return from_numpy(out)
