"""Screen compact DPAS head tiles separately from inference speed and quality."""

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
COMPILE = "a0ef212edf174eb45cd625087c902dffe794d3821aad3da51db1c52720d3e69f"
LINK = "f3703df1c7c637e96b69f593bde7919ebc1c46dd672a4edb51f130a290cc89a1"
SOURCES = {
    "engine/sycl/src/kernels/cuda/native_mmvq.dp.cpp": "7acc1c7ff9e648d5c0cb312a62941f9f952afc3b3951cae72ae18b182275cf28",
    "engine/sycl/src/kernels/cuda/weight_permute.dp.cpp": "8a93393cf944242bf8397ea84a1041fa2d61489b02d66aa10e2aaffe87112ec1",
    "engine/sycl/include/b60_mtp_q8_cache.hpp": "8f7acff5465a0bb02a529a2974ea1bc00c060bcaa3d20a0c11f5d2fd2c440e46",
    "engine/sycl/include/strata/kernels/qwen4_decode_head.hpp": "7ecd41a402b7973fa4bd2171f13c8db4d5325da9be33b3e7de1e319e94c9a1d2",
    "engine/sycl/src/core/native_head.cpp": "a3bc2cae31b34562fa95430e951d68bc2446bfe5ae35e3e248e2433346500def",
}
FLOOR_NS = 2000000


def inputs():
    admit()
    for name in ("head_width.cpp", "head_width.py"):
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / name) == expected, name)
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    (df,) = [s for s in lines if s.endswith(b"/native_mmvq.dp.cpp\n")]
    last = lines[-1]
    check(sha256(df).hexdigest() == COMPILE and sha256(last).hexdigest() == LINK, "projection commands")
    build = shlex.split(df.decode())
    link = shlex.split(last.decode())[2:-2]
    check(build[0] == link[0] == IC + "/bin/icpx", "SYCL compiler")
    return build[: build.index("-MD")], link


def analyze(output):
    lines = iter(output.splitlines())
    tag, n, elapsed = next(lines).split()
    check(tag == "timer" and n == "8192" and int(elapsed) > 0, "clocks")
    pair = 2 * int(elapsed) / 8192
    floor = 1 << 63
    for bits in (6, 4):
        check(next(lines) == f"weights {bits} 540344320 {248320 * 64 * (2 + 4 * bits)}", "planes")
        for rows in range(2, 9):
            if (bits, rows) == (6, 2):
                # The unmasked control has a different rounding boundary.
                check(next(lines) == "contracted 47 192 43fe7923 43fe7921", "FMA witnesses")
            check(next(lines) == f"equal {bits} {rows} {248320 * rows} {96 * rows}", "coverage")
            samples = [{i: [] for i in range(3)} for _ in range(2)]
            for rep in range(3):
                for rev, record in enumerate(samples):
                    series = range(2, -1, -1) if rev else range(3)
                    for x in series:
                        for y in series:
                            arm = (x + y) % 3
                            word, *args = next(lines).split()
                            check(
                                word == "batch"
                                and tuple(map(int, args[:7])) == (bits, rows, rep, rev, x, y, arm),
                                "rotation",
                            )
                            wall, user, system, nv, ni = map(int, args[7:])
                            check(min(user, system, nv, ni) >= 0 and wall > 0, "clock fields")
                            floor = min(floor, wall)
                            record[arm].append(wall)
            check(next(lines) == f"final {bits} {rows}", "final validation")
            for rev, record in enumerate(samples):
                for a, b in ((0, 1), (1, 2), (0, 2)):
                    delta = [x - y for x, y in zip(record[a], record[b], strict=True)]
                    check(len(delta) == 9, "paired rotations")
                    print(
                        "cost",
                        bits,
                        rows,
                        rev,
                        a,
                        b,
                        median(record[a]) / 8000,
                        median(delta) / 8000,
                        sum(x > 0 for x in delta),
                    )
    check(next(lines, None) is None, "stdout boundary")
    print("timing", floor, pair, pair / floor)
    check(floor >= FLOOR_NS and pair * 100 < floor, "timers")


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-head-") as tmp:
        obj = Path(tmp) / "head_width.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-ffp-contract=off", "-c", HERE / "head_width.cpp", "-o", obj]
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
        print("head component complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
