"""Compare Qwen4 full-chunk up projections and channel mixing on the B570."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_tg"))
import draft_projection as recipe
from draft_projection import BUILD, SOURCE, IC, ROOT, LOCK, check, command, env, git, digest

UPSTREAM = {
    "LICENSE": "949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0",
    "engine/sycl/src/prefill/gemm.dp.cpp": "4d89c2c93a00606ae920ff20cfd581daf9b188051529f2c57ff24090be3ae717",
    "engine/sycl/src/prefill/kernels.dp.cpp": "e13337301637b2fe66ae808943dd1cb9a15f253188af5d5d77513d70916f06ec",
    "engine/sycl/src/prefill/prefill.cpp": "d3965986d63e8f42d20a3f979c1fab96f5394441099af84e45d6f8023135dee8",
    "engine/include/strata/prefill/gemm.hpp": "7abc30dff0061355c3d3b6eb49debfc3cb52c153c1e27bbd6b50e893f83c1e78",
    "engine/include/strata/prefill/kernels.hpp": "ca13399112d88cf090c9475f68fd9495922f3048b55b49999b84d98e290aed6d",
}
MATRIX = "cdbd713de5585d0849f38bf5f97418f969af15a19ad35b807bb4c22157771025"
ESIMD = "852e5c939cee4d47f2f239241f32efc1955193dc9d9ce8541958944918343555"


def inputs():
    build, link = recipe.inputs()
    for name in ("upmix.cpp", "upmix.hpp", "upmix_local.hpp", "upmix.py"):
        p = HERE / name
        check(p.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{p.relative_to(ROOT)}"), name)
    for name, expected in UPSTREAM.items():
        check(digest(SOURCE / name) == expected, name)
    headers = Path(IC) / "include/sycl/ext/oneapi/matrix"
    data = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(headers.glob("*.hpp")))
    check(sha256(data.encode()).hexdigest() == MATRIX, "matrix headers")
    headers = Path(IC) / "include/sycl/ext/intel"
    files = ("esimd.hpp", "esimd/math.hpp", "esimd/memory.hpp", "esimd/xmx/dpas.hpp",
             "experimental/grf_size_properties.hpp", "experimental/esimd/math.hpp",
             "experimental/esimd/memory.hpp")
    data = "".join(f"{digest(headers / name)}  {name}\n" for name in files)
    check(sha256(data.encode()).hexdigest() == ESIMD, "ESIMD headers")
    return build, link


def analyze(output):
    lines = iter(output.splitlines())
    exact = [True] * 7

    def compare(fixture, mode, control):
        line = next(lines)
        diagnostics = []
        while line.startswith(("gate ", "mix ")):
            diagnostics.append(line.split()[0])
            line = next(lines)
        kind, f, m, c, ng, ny, nb, nh, dg, dy = line.split()
        check(kind == "check" and (int(f), int(m), int(c)) == (fixture, mode, control), line)
        counts = [int(v) for v in (ng, ny, nb, nh)]
        check(min(counts) >= 0 and counts[0] <= 2048 * 8192 and max(counts[1:]) <= 2048**2, line)
        check(diagnostics == [k for k, n in zip(("gate", "mix"), counts) if n], line)
        check(0 <= float(dg) <= fixture * 1e-4 and 0 <= float(dy) <= 1e-4, line)
        if mode == 0 or control:
            check(not any(counts), "reference repetition or fused epilogue differs")
        exact[mode] &= not any(counts)

    for fixture in (0, 1):
        compare(fixture, 0, 0)
        for m in (1, 3, 5):
            compare(fixture, m, 0)
            compare(fixture, m + 1, 0)
            compare(fixture, m + 1, m)

    tag, n, ns = next(lines).split()
    check(tag == "timer" and int(n) == 8192 and int(ns) > 0, "timer")
    pair = 2 * int(ns) / 8192
    samples = [[] for _ in range(7)]
    for row in range(14):
        for step in range(7):
            label, *values = next(lines).split()
            a, b, mode, batch, wall, user, kernel, voluntary, forced = map(int, values)
            want = (row + step) % 7 if row < 7 else (13 - row + 6 - step) % 7
            check(label == "time" and (a, b, mode, batch) == (row, step, want, 16), "batch order")
            check(min(user, kernel, voluntary, forced) >= 0 and wall > 0, "bad timer")
            samples[mode].append(wall)
    for m in range(7):
        compare(1, m, 0)
    check(next(lines) == "HC PP done" and next(lines, None) is None, "output framing")
    floor = min(map(min, samples))
    print("timing", floor, pair, pair / floor)
    check(floor >= 2_000_000 and pair * 1000 < floor, "ineligible batch")

    for m, sample in enumerate(samples):
        print("median_us", m, median(sample) / 16000, "bits", int(exact[m]))
    for m in range(1, 7):
        eligible = exact[m]
        controls = {4: [0, 3, 2], 5: [0, 3], 6: [0, 5, 4, 2]}
        for other in controls.get(m, [0] if m % 2 else [0, m - 1]):
            gains = [a - b for a, b in zip(samples[other], samples[m], strict=True)]
            wins = sum(x > 0 for x in gains)
            forward, reverse = median(gains[:7]), median(gains[7:])
            print("paired_us", m, other, wins, forward / 16000, reverse / 16000)
            eligible &= exact[other] and wins >= 12 and min(forward, reverse) > 0
        print("advance", m, int(eligible))


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-upmix-") as tmp:
        obj = Path(tmp) / "upmix.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-ffp-contract=off", "-c", HERE / "upmix.cpp", "-o", obj]
        print(command(compile_line, BUILD, environment, 360))
        before = digest(obj)
        check(inputs() == (build, link) and digest(obj) == before, "link inputs")
        args = link.copy()
        args[args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = obj
        args[args.index("strata")] = target
        print(command(args, BUILD, environment, 600))

        def identity():
            check(inputs() == (build, link), "compiler flags")
            return digest(obj), target.stat().st_size, digest(target)

        record = identity()
        print("component", sys.argv[1], record, flush=True)
        check(record[0] == before and identity() == record, "build identity")
        start = int(time.time())
        p = subprocess.run(
            [target],
            cwd=tmp,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=480,
        )
        check(len(p.stdout) < 1 << 20, "output limit")
        out = p.stdout.decode()
        print(out, end="", flush=True)
        check(identity() == record, "post-execution identity")
        journal = command(
            ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], tmp, environment, 20
        )
        check(
            not re.search(
                r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                journal,
                re.I,
            ),
            journal[:500],
        )
        check(p.returncode == 0, "component execution")
        analyze(out)
        print("upmix checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
