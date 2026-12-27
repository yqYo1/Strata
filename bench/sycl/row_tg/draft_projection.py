"""Isolate the serial Q4 DFlash2 projection graphs using the original linked kernels."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from capture import inputs as admit, BUILD, SOURCE
from run import IC, ROOT, LOCK, check, command, env, git, digest

# Exact lines including their line endings in the G25 command database.
COMPILE = "dc1fc2ba96136e7f981ed2fd71154a841b16553ef5e637d6722ee7e2430f5f2d"
LINK = "f3703df1c7c637e96b69f593bde7919ebc1c46dd672a4edb51f130a290cc89a1"
SOURCES = {
    "engine/sycl/src/kernels/cuda/dflash2.dp.cpp": "9f59e598db612bddfddd304e642232cffe2547a133641e15802ef64b65ac022d",
    "engine/include/strata/kernels/dflash2.hpp": "c18c987ff0f04c3accb2ce1c844910b12572c4eebc603046c46472d704e71d65",
    "engine/sycl/src/core/dflash2.cpp": "2d66a37b6727952992fdb2cd996054f083f6279ddbaa4cdec5dfba9cd983d709",
    "engine/sycl/include/strata/core/dflash2.hpp": "1b05dd139986b5eb03060875acde396d9329578b26eb027a47e13f79076c4ee5",
    "engine/sycl/include/strata/sycl_queue.hpp": "49b8593ad0d1d58f2d43d28e0ca390d1fb0e02b01f0c55e0b84b08262fecf154",
}
REPEATS = 16
FLOOR_NS = 2000000


def inputs():
    admit()
    for name in ("draft_projection.cpp", "draft_projection.py", "draft_split.hpp"):
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / name) == expected, name)
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    (df,) = [s for s in lines if s.endswith(b"/dflash2.dp.cpp\n")]
    last = lines[-1]
    check(sha256(df).hexdigest() == COMPILE and sha256(last).hexdigest() == LINK, "projection commands")
    build = shlex.split(df.decode())
    link = shlex.split(last.decode())[2:-2]
    check(
        build[0] == link[0] == IC + "/bin/icpx" and not any("DF2_Q4_AUTO" in x for x in build),
        "Q4 selector",
    )
    return build[: build.index("-MD")], link


def analyze(output):
    lines = iter(output.splitlines())
    tag, n, elapsed = next(lines).split()
    check(tag == "timer" and n == "8192" and int(elapsed) > 0, "clocks")
    pair = 2 * int(elapsed) / 8192
    cases = [(0, 0)]
    for v in (1,):
        cases.extend([(v, 0), (0, v), (v, v)])
    k = len(cases)
    saved = {cfg: [] for cfg in cases}
    floor = 1 << 63
    for advance in (2, 8, 1):
        check(
            next(lines)
            == f"coverage {advance} 37 57 153649152 106168320 {(11 * advance + 367) * 24} {800512 + 4608 * advance}",
            "shapes",
        )
        check(next(lines) == f"equal {advance} {k}", "first parity")
        dirs = [{cfg: [] for cfg in cases} for _ in range(2)]
        for repeat in range(4):
            for rev, samples in enumerate(dirs):
                series = range(k - 1, -1, -1) if rev else range(k)
                for row in series:
                    for col in series:
                        cfg = cases[(row + col) % k]
                        word, *args = next(lines).split()
                        prefix = tuple(map(int, args[:7]))
                        wall, user, system, nv, ni = map(int, args[7:])
                        check(
                            word == "group" and prefix == (advance, repeat, rev, row, col, *cfg),
                            "timed arm order",
                        )
                        check(min(user, system, nv, ni) >= 0 and wall > 0, "negative clock")
                        floor = min(floor, wall)
                        samples[cfg].append(wall)
        for rev, samples in enumerate(dirs):
            for cfg, v in samples.items():
                diff = [a - b for a, b in zip(samples[0, 0], v, strict=True)]
                check(len(diff) == 4 * k, "incomplete rows")
                us = REPEATS * 1000
                delta = median(diff) / us
                saved[cfg].append(delta)
                print("delta", advance, rev, *cfg, median(v) / us, delta, sum(x > 0 for x in diff))
            for cfg in [(1, 0), (0, 1)]:
                ds = [(one - both) / us for one, both in zip(samples[cfg], samples[1, 1], strict=True)]
                print(
                    "combined", advance, rev, *cfg, median(ds), sum(x > 0 for x in ds), int(median(ds) > 0)
                )
        check(next(lines) == f"recheck {advance} {k}", "final parity")
    check(next(lines, None) is None, "unexpected output")
    print("timing", floor, pair, pair / floor)
    check(floor >= FLOOR_NS and pair * 100 < floor, "ineligible batch")
    for cfg, ds in saved.items():
        check(len(ds) == 6, "incomplete comparisons")
        if cfg != (0, 0):
            print("screen", *cfg, *ds, int(min(ds) > 0))


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-draft-") as tmp:
        obj = Path(tmp) / "projection.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-ffp-contract=off", "-c", HERE / "draft_projection.cpp", "-o", obj]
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
        check(p.returncode == 0 and identity() == record, "component execution")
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
        analyze(out)
        print("draft projection checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
