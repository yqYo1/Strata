"""Test necessary integer/scale conditions for the previous layer-39 PP discrepancy."""

import fcntl
from itertools import pairwise
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from residency import ColdProfile
sys.path.insert(0, str(HERE.parent.parent / "lut_probe"))
import run_mixed as pack
from run_mixed import LOCK, ROOT, ORIGINAL, READY, check, git, stamp

GATE = 2048 * 512 // 2 + 32768 + 1024
SIX = 2 * GATE + 2048 * 512 * 3 // 4 + 32768 + 4096
FOUR = SIX - 2048 * 512 // 4
# First column, production on cc089cffe3 and fixed control on 3128097b67.
PREV = ("3f06ca05", "401ebf89", "400fd0f0")
REPEATED = ("3e4abae0", "bd78855e", "3f834d2b")
X_STEP = "36d62a54"
Y_STEP = ("380f055d", "37170649")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def value(bits):
    return struct.unpack(">f", bytes.fromhex(bits))[0]


def column(expert, part):
    """First output coordinate only, signed integer coefficients before the unit."""
    offset = part * GATE
    down = part == 2
    high = offset + 524288
    tags = high + (262144 if down else 0)
    raw = expert[tags + 32768:tags + 32770]
    unit, = struct.unpack("<e", raw)
    check(unit > 0 and math.isfinite(unit), "invalid FP16 multiplier")
    coeff = []
    for tile in range(16 if down else 64):
        tag = expert[tags + tile * 16]
        gain, bias = tag >> 3, (tag & 7) - 8 * ((tag >> 2) & 1)
        for c in range(32):
            lo = expert[offset + tile * 256 + (c // 8) * 64 + (c % 8) // 2]
            x = (lo >> (4 * (c % 2))) & 15
            if down:
                upper = expert[high + tile * 128 + (c // 16) * 64 + (c % 16) // 4]
                q = (upper >> (2 * (c % 4))) & 3
                x += 16 * (q - 4 * (q // 2))
            coeff.append(gain * (2 * x + (1 - 4 * bias if down else -15 - bias)))
    bound = 127 * sum(map(abs, coeff))
    divisor = math.gcd(*coeff)
    check(0 < bound < 2**31 and divisor > 0, "coefficient envelope")
    return unit, bound, divisor


def preimages(column_info, target, scale):
    """Return the interval passing necessary conditions. It may contain impossible sums."""
    unit, bound, divisor = column_info
    out, step = value(target), value(scale)
    check(math.isfinite(out) and math.isfinite(step) and step > 0, "comparison bits")

    def project(i):
        return f32(f32(f32(i * divisor) * unit) * step)

    # The two binary32 products are exact in binary64 before rounding.
    last = bound // divisor

    def lower(strict):
        lo, hi = -last, last + 1
        while lo < hi:
            i = (lo + hi) // 2
            x = project(i)
            if x < out or (strict and x == out):
                lo = i + 1
            else:
                hi = i
        return lo

    begin, end = lower(False), lower(True)
    check(begin <= end, "invalid inverse")
    check(begin == -last or project(begin - 1) < out, "lower bound")
    check(end > last or project(end) > out, "upper bound")
    if begin == end:
        return ()
    check(project(begin) == project(end - 1) == out, "interval endpoints")
    return (begin * divisor, (end - 1) * divisor, end - begin)


def predicted():
    # Reconstruct the sorted miss list including short bridged islands.
    # This is an accounting control, not proof that a transfer had retired.
    ranks = Path.home() / (
        "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel/terminal/data/qwen4_strp_ranks.bin"
    )
    profile = ColdProfile(ranks)
    plan = profile.plan(2018, 1488784384)
    check((plan["first"], plan["capacity"], plan["sent"]) == (1234, 1489338368, 17852522496), "loan")
    retained = set(profile.ranks[:plan["first"]])
    sent = 0
    owners = {}
    for layer in range(40):
        ids = [i for i in range(256) if (layer, i) not in retained]
        gaps = sorted((a + 1 - b, a + 1) for a, b in pairwise(ids) if a + 1 < b)
        for neg, start in gaps[18:]:
            ids.extend(range(start, start - neg))
        sent += len(ids) * profile.sizes[layer]
        if layer >= 38:
            owners[layer] = sorted(ids)[1]
    check(sent == plan["sent"] and owners[39] == 1, "slot reconstruction")
    return owners


def verify():
    pack.verify()
    files = (HERE.relative_to(ROOT), HERE.with_name("residency.py").relative_to(ROOT),
              "bench/sycl/row_pp/spans.hpp", "include/strata/sycl/qwen4_row_layout.hpp",
              "include/strata/sycl/qwen4_row_prefill.hpp")
    for p in files:
        check((ROOT / p).read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{p}"), str(p))
    for rev in ("cc089cffe37ab9e0a3df8d29c461a8a4e23d9e55", "3128097b677929b30d68386ad84442478d695e73"):
        git(ROOT, "merge-base", "--is-ancestor", rev, sys.argv[1])
        git(ROOT, "diff", "--exit-code", rev, sys.argv[1], "--", "bench/sycl/row_pp/residency.py",
            "bench/sycl/row_pp/spans.hpp",
            "include/strata/sycl/qwen4_row_layout.hpp", "include/strata/sycl/qwen4_row_prefill.hpp")


def main():
    verify()
    base = ORIGINAL / "experts.bin"
    ready = ORIGINAL / "ready.json"
    before = (stamp(ready), stamp(base))
    metadata = ready.read_bytes()
    check(hashlib.sha256(metadata).hexdigest() == READY, "overlay")
    expected = json.loads(metadata)["files"]["experts.bin"]
    check(base.stat().st_size == 256 * (5 * FOUR + 35 * SIX) == 19524485120, "file extent")
    owners = predicted()
    with base.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "model hash")
        f.seek(256 * (5 * FOUR + 33 * SIX))
        for layer in (38, 39):
            tally = [0] * 8
            for expert in range(256):
                record = f.read(SIX)
                check(len(record) == SIX, "short expert")
                match = 0
                chosen = expert == owners[layer]
                if chosen:
                    print("slab 1", layer, expert, hashlib.sha256(record).hexdigest(), flush=True)
                for p in range(3):
                    col = column(record, p)
                    step = X_STEP if p < 2 else Y_STEP[0]
                    interval = preimages(col, PREV[p], step)
                    match |= int(bool(interval)) << p
                    if chosen:
                        print("previous", p, PREV[p], step, col[0].hex(), *col[1:], interval, flush=True)
                        if layer == 39:
                            step = X_STEP if p < 2 else Y_STEP[1]
                            valid = preimages(col, REPEATED[p], step)
                            print("control", p, REPEATED[p], step, valid, flush=True)
                            check(valid, "positive control")
                tally[match] += 1
            print("counts", layer, *tally, flush=True)
        check(not f.read(1), "final layer extent")
    check((stamp(ready), stamp(base)) == before, "stable source")
    verify()


if __name__ == "__main__":
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
