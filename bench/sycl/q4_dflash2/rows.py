"""Inspect first matched width-one Unbound placement changes with binary64 dot products."""
import hashlib
import math
from pathlib import Path
import re
import struct

from screen import digest, require
from qwen4_dflash2_check import TRUNK


def unpack(blob, kind):
    """Reconstruct values directly from GGML block fields, without native dot kernels."""
    stride = {8: 34, 9: 36, 12: 144, 14: 210, 15: 292}[kind]
    require(blob and len(blob) % stride == 0, "partial quant block")
    for start in range(0, len(blob), stride):
        block = blob[start:start+stride]
        if kind in (8, 9):
            scale, = struct.unpack_from("<e", block)
            for q in struct.unpack_from("<32b", block, stride-32):
                yield scale*q
        elif kind == 15:
            scale, = struct.unpack_from("<f", block)
            codes = struct.unpack_from("<256b", block, 4)
            require(tuple(sum(codes[i:i+16]) for i in range(0, 256, 16)) ==
                    struct.unpack_from("<16h", block, 260), "Q8_K sums")
            for q in codes:
                yield scale*q
        elif kind == 12:
            d, minimum = struct.unpack_from("<ee", block)
            s = block[4:16]
            for g in range(8):
                if g < 4:
                    scale, bias = s[g] & 63, s[4+g] & 63
                else:
                    scale = (s[4+g] & 15) | ((s[g-4] >> 6) << 4)
                    bias = (s[4+g] >> 4) | ((s[g] >> 6) << 4)
                offset = 16 + 32*(g//2)
                for q in block[offset:offset+32]:
                    yield d*scale*((q >> (4*(g % 2))) & 15) - minimum*bias
        else:
            d, = struct.unpack_from("<e", block, 208)
            scales = struct.unpack_from("<16b", block, 192)
            for i in range(256):
                half, j = divmod(i, 128)
                lane, col = divmod(j, 32)
                lo = block[half*64 + (lane % 2)*32 + col] >> (4*(lane//2))
                hi = block[128 + half*32 + col] >> (2*lane)
                yield d*scales[i//16]*((lo & 15) + 16*(hi & 3) - 32)


def simulate_q81(hidden, even=False):
    # Hold the CPU SwiGLU result fixed. Model FP32 quotient, integer rounding
    # and half storage independently of the native implementations.
    def cast(fmt, x):
        return struct.unpack(fmt, struct.pack(fmt, x))[0]
    values = []
    for i in range(0, len(hidden), 32):
        block = hidden[i:i+32]
        d = cast("<f", max(map(abs, block))/127)
        stored = cast("<e", d)
        for x in block:
            q = cast("<f", x/d) if d else 0.
            code = round(q) if even else math.copysign(math.floor(abs(q)+0.5), q)
            values.append(stored*max(-127, min(127, code)))
    return values


def errors(a, b):
    require(len(a) == len(b) and all(map(math.isfinite, a)) and all(map(math.isfinite, b)), "bad vector")
    diff = [x-y for x, y in zip(a, b)]
    return [sum(x != 0 for x in diff), max(map(abs, diff)), math.hypot(*diff)/math.hypot(*b)]


def snapshot(folder, arm, layers, routes):
    lines = (folder / "fixed/server.log").read_text(errors="replace").splitlines()
    result = {}
    for layer, expert, expected in [(0, 89, 6938909399816807767), (6, 148, 12895187966561270685)]:
        if arm == "C" and layer == 6:
            continue  # Layer zero already diverged.
        require(layers[layer][:2] == (1, expected), "historical input changed")
        resident = arm == ("C" if layer == 0 else "B")
        rank, = [i for i, x in enumerate(routes[layer]) if x & 255 == expert]
        require(routes[layer][rank] >> 8 == resident, "unexpected expert placement")
        values = {}
        for line in lines:
            if not line.startswith((f"Q4 host {layer} ", f"Q4 observe {layer} ")):
                continue
            _, origin, _, r, *fields = line.split()
            require(int(r) == rank, "wrong rank")
            if origin == "observe":
                index = int(fields.pop(0))
                require((0 <= index < 8) if resident else index == -1, "plan ownership")
            name, data = fields
            require(name not in values and re.fullmatch("[0-9a-f]+", data), "duplicate or malformed row")
            values[name] = bytes.fromhex(data)
        sizes = dict(x=8192, xq=2304, parts=8192)
        sizes.update(dict(hq=576) if resident else dict(act=2176, hidden=2048, packed=584, replay=8192, pool=8192))
        require({k: len(v) for k, v in values.items()} == sizes, "row coverage")
        h = 1469598103934665603
        for x in values["x"]:
            h = ((h ^ x)*1099511628211) & ((1 << 64)-1)
        require(h == expected, "raw payload mismatch")
        if not resident:
            require(values["replay"] == values["pool"] == values["parts"], "CPU replay, pool or handoff differs")
        result[layer] = values
        print("observed", arm, layer, expert, rank, int(resident),
              hashlib.sha256(values["parts"]).hexdigest(), flush=True)
    return result


def project(data, kind, vectors, rows):
    stride = len(data)//rows
    result = [[] for _ in vectors]
    for r in range(rows):
        weight = list(unpack(data[r*stride:(r+1)*stride], kind))
        for x, y in zip(vectors, result):
            y.append(math.fsum(a*b for a, b in zip(x, weight, strict=True)))
    return result


def analyze(snapshots):
    target = Path.home()/".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
    trunk, meta = target/"trunk40.gguf", target/"pack/native_experts.txt"
    require(digest(trunk) == TRUNK and
            digest(meta) == "db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8", "model identity")
    require(snapshots["A"][0] == snapshots["B"][0], "repeated CPU control")
    for layer, expert, down, gpu_arm in [(0, 89, 14, "C"), (6, 148, 12, "B")]:
        cpu, gpu = snapshots["A"][layer], snapshots[gpu_arm][layer]
        require(cpu["x"] == gpu["x"] and cpu["xq"] == gpu["xq"], "input changed")
        x = struct.unpack("<2048f", cpu["x"])
        act = list(unpack(cpu["act"], 8))
        xq = list(unpack(gpu["xq"], 9))
        h = struct.unpack("<512f", cpu["hidden"])
        hc, hg = list(unpack(cpu["packed"], 15)), list(unpack(gpu["hq"], 9))
        yc, yg = (struct.unpack("<2048f", v["parts"]) for v in (cpu, gpu))
        sim = simulate_q81(h)
        l, gu, ty, _, total, gate, up, dn = map(int, meta.read_text().splitlines()[layer+1].split())
        gu_bytes, dn_bytes = 1114112, 860160 if down == 14 else 589824
        require((l, gu, ty, total) == (layer, 8, down, 2*gu_bytes+dn_bytes), "weight layout")
        with trunk.open("rb") as file:
            def plane(base, size):
                file.seek(base+size*expert)
                data = file.read(size)
                require(len(data) == size, "short weight read")
                return data
            gates, ups = [project(plane(p, gu_bytes), 8, (x, act, xq), 512) for p in (gate, up)]
            href, hcpu, hgpu = [[g*u/(1+math.exp(-g)) for g, u in zip(gs, us)] for gs, us in zip(gates, ups)]
            ref, c, g, hp, counter = project(plane(dn, dn_bytes), down, (href, hc, hg, h, sim), 2048)
        print("row errors", layer, {key: errors(a, b) for key, a, b in (
            ("act", act, xq), ("cpuGU", h, hcpu), ("inputEffect", hcpu, hgpu),
            ("sim", sim, hg), ("even", simulate_q81(h, True), hg), ("counter", counter, yg),
            ("cpuQ", hc, h), ("gpuQvsGU", hg, hgpu), ("downInputs", hc, hg),
            ("cpuDot", yc, c), ("gpuDot", yg, g), ("cpuQeffect", c, hp),
            ("diff", yc, yg), ("cpuRef", yc, ref), ("gpuRef", yg, ref),
            ("unexplained", [a-b for a, b in zip(yc, yg)], [a-b for a, b in zip(c, g)]))}, flush=True)
