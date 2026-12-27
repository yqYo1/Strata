"""Check delayed GDN output and K lookahead on the Qwen4 prefill path."""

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
sys.path.insert(0, str(HERE))
import lag_render as lag
from capture import inputs as admit, BUILD, SOURCE
from run import IC, ROOT, LOCK, check, command, env, git, digest

# Exact lines including their line endings in the G25 command database.
COMPILE = "3e2251cbbc58ad0e1419dcc02a68604050a5a24e29558087644fd0d9f675197a"
LINK = "f3703df1c7c637e96b69f593bde7919ebc1c46dd672a4edb51f130a290cc89a1"
SOURCES = {
    "engine/include/strata/prefill/kernels.hpp": "ca13399112d88cf090c9475f68fd9495922f3048b55b49999b84d98e290aed6d",
    "engine/sycl/include/strata/prefill/qwen4_prefill_gdn.hpp": "e6cb6ba5127d0735a9ccba6fe02c0969368a3754cd4c2796975974dcfe1dac77",
    "engine/sycl/include/strata/kernels/qwen4_prefill_dispatch.hpp": "24ce8ea641603be22a5d00a4803ce9ab984ab9a535866c76f7b152ff6d1d7145",
    "engine/sycl/include/strata/prefill/gdn_xe.hpp": "bc4a707da737934a58427c30489289db18b2eee0f966127d48b7699d9c3a919d",
    "engine/sycl/src/prefill/bmg_gdn_tiles.hpp": "9c72c6032ade11a649657d0405b538b5468544a7b30c5b5cf86ac38df4c5d9f6",
    "engine/sycl/include/strata/sycl_queue.hpp": "49b8593ad0d1d58f2d43d28e0ca390d1fb0e02b01f0c55e0b84b08262fecf154",
    "engine/sycl/src/prefill/kernels.dp.cpp": "e13337301637b2fe66ae808943dd1cb9a15f253188af5d5d77513d70916f06ec",
}


def inputs():
    admit()
    for name in ("prefill_lag_test.inc", "prefill_lag.inc", "lag.py", "lag_render.py"):
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / name) == expected, name)
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    (df,) = [s for s in lines if s.endswith(b"/prefill/kernels.dp.cpp\n")]
    last = lines[-1]
    check(
        sha256(df).hexdigest() == COMPILE and sha256(last).hexdigest() == LINK, "PP kernel build commands"
    )
    build = shlex.split(df.decode())
    link = shlex.split(last.decode())[2:-2]
    check(
        build[0] == link[0] == IC + "/bin/icpx"
        and build[-1] == str(lag.FILE)
        and link.count("libstrata_prefill.a") == 1
        and link.count("libstrata_engine.a") == 2,
        "link inputs",
    )
    fixture = (HERE / "prefill_lag_test.inc").read_text()
    source = (lag.render() + "\n" + fixture).encode()
    return build[: build.index("-MD")], link, source


def analyze(output):
    lines = iter(output.splitlines())
    tag, count, elapsed, largest, total = next(lines).split()
    check(tag == "timer" and count == "8192" and int(elapsed) > 0, "clocks")
    check(int(largest) >= (8192 * 8192 + 256) * 4 and int(total) >= 2 << 30, "allocation limits")
    pair = 2 * int(elapsed) / 8192
    floor = 1 << 63
    for n in (1, 2, 3, 7, 63, 64, 127, 128, 512, 2047, 2048, 2049, 8191, 8192):
        for pad in (0, 64):
            check(next(lines) == f"checked {n} {pad} 8 {40 * n} {4096 * n} {(4096 + pad) * n}", "shape")
            if not pad and n in (128, 512, 2048, 8192):
                repeat = 16384 // n
                for rev in (0, 1):
                    rows = [[] for _ in range(4)]
                    series = range(3, -1, -1) if rev else range(4)
                    for row in series:
                        for col in series:
                            word, *args = next(lines).split()
                            mode = (row + col) % 4
                            check(
                                word == "time"
                                and tuple(map(int, args[:6])) == (n, repeat, rev, row, col, mode),
                                "batch order",
                            )
                            wall, user, system, nv, ni = map(int, args[6:])
                            check(min(user, system, nv, ni) >= 0 and wall > 0, "clock value")
                            floor = min(floor, wall)
                            rows[mode].append(wall)
                    for ref, m in ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3)):
                        diff = [a - b for a, b in zip(rows[ref], rows[m], strict=True)]
                        check(len(diff) == 4, "batch count")
                        print(
                            "delta",
                            n,
                            rev,
                            ref,
                            m,
                            median(rows[m]) / repeat / 1000,
                            median(diff) / repeat / 1000,
                            sum(d > 0 for d in diff),
                        )
            check(next(lines) == f"intact {n} {pad}", "guards")
    check(next(lines, None) is None, "unexpected output")
    print("timing", floor, pair, pair / floor)
    check(floor >= 2000000 and pair * 100 < floor, "ineligible batch")


def trial():
    build, link, source = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-lag-") as tmp:
        obj = Path(tmp) / "prefill_lag.o"
        target = Path(tmp) / "component"
        unit = Path(tmp) / "prefill_lag.dp.cpp"
        unit.write_bytes(source)
        check(unit.read_bytes() == source, "render")
        print("render", len(source), sha256(source).hexdigest(), flush=True)
        compile_line = build + ["-iquote", lag.FILE.parent, "-c", unit, "-o", obj]
        print(command(compile_line, BUILD, environment, 360))
        before = digest(obj)
        check(
            inputs() == (build, link, source) and unit.read_bytes() == source and digest(obj) == before,
            "link inputs",
        )
        args = link.copy()
        args[args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = obj
        args[args.index("strata")] = target
        print(command(args, BUILD, environment, 600))

        def identity():
            check(inputs() == (build, link, source) and unit.read_bytes() == source, "sources and flags")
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
        print("GDN recurrence checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
