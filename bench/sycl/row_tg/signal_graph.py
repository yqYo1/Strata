"""Compare contiguous TG joins under the G25 graph transfer test."""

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
import draft_projection as recipe
from draft_projection import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest

FILES = ("signal_graph.py", "signal_graph.cpp", "tg_lane_join.hpp")
SOURCES = {
    "src/kernels/cuda/elementwise.dp.cpp": "21bd61da72ca062e18da9e6951257df472bf157a9b422d6cc11e24102f51ce29",
    "src/kernels/cuda/verify_kernels.dp.cpp": "95742cfc3cc3e8930010e0210d552d1e64f7328264fe1e129446212e1fc39751",
    "include/strata/core/window_wait.hpp": "be09b4f3b4a9b3af2aea88e25304a50e80deb1400ac7393e35824b06b74c55a1",
    "include/strata/sycl_doorbell.hpp": "06b7a4b3fe3868f88b4c5fa317e3081aa5f19372c64f7c8e79656287fa54fa58",
    "../include/strata/kernels/elementwise.hpp": "907ec5c1e708e11b9d09ccc5bc4ce016165aa2fa4d73840d3f8840019a69fe0d"
}
RULES = {
    "elementwise.dp.cpp": "fca034e770e2d23045eae520648862d74e2b7d74450e6b095cbaf945d747693c",
    "verify_kernels.dp.cpp": "38b1e1e9171ba8246e8a424a88873e1a4dd451c8ac4fd088be7ce721250cae2e",
}


def inputs():
    for name in FILES:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / "engine/sycl" / name) == expected, name)
    compile_args, link = recipe.inputs()
    lines = subprocess.check_output(["/usr/bin/ninja", "-t", "commands", "strata"],
                                    cwd=BUILD, timeout=30).splitlines(keepends=True)
    for name, sha in RULES.items():
        (line,) = [s for s in lines if s.endswith(("/" + name + "\n").encode())]
        args = shlex.split(line.decode())
        check(sha256(line).hexdigest() == sha and args[:args.index("-MD")] == compile_args, name)
    return compile_args, link


def analyze(log, smoke):
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR|fatal", log, re.I), "runtime")
    if smoke:
        check("urCommandBuffer" in log, "missing graph trace")
    lines = iter(re.findall(r"^(?:geometry |timer |proof |shape |run |PASS).*", log, re.M))
    check(next(lines) == "geometry 4 20000", "geometry")
    arms = 4
    if smoke:
        for t in range(2, 9):
            reps, covered = (34, 256) if t == 8 else (5, 3*t + 1)
            expected = f"proof {t} {reps} {covered} {2048*t*reps*4}"
            check(next(lines) == expected, "mask sweep")
            print(expected, flush=True)
    timer, n, cost = next(lines).split()
    check(timer == "timer" and n == "8192" and int(cost) > 0, "timer")
    depth = 2 if smoke else 40
    floor = 1 << 62
    for t in ((2, 8) if smoke else (2, 3, 4, 8)):
        shape = next(lines)
        misses = sum(2 + ((l + token) % 5 < 2) for l in range(depth) for token in range(t))
        check(shape == f"shape {depth} {t} {misses} {depth*t*(8192+32)} {misses*8192}", "shape")
        print(shape, flush=True)

        def sample(pass_id, row, col, mode, repeats):
            line = next(lines)
            key, *nums = line.split()
            case = tuple(map(int, nums[:6]))
            ns, user, kernel, nv, ni = map(int, nums[6:])
            check(key == "run" and case == (t, pass_id, row, col, mode, repeats), "order")
            check(ns > 0 and min(user, kernel, nv, ni) >= 0, "counters")
            print(line, flush=True)
            return ns

        for a in range(arms):
            sample(-1, 0, a, a, 1)
        if smoke:
            continue
        for rev in range(2):
            order = range(arms-1, -1, -1) if rev else range(arms)
            series = [[] for _ in order]
            for row in order:
                for col in order:
                    mode = (row + col) % arms
                    ns = sample(rev, row, col, mode, 64)
                    floor = min(floor, ns)
                    series[mode].append(ns / 64000)
            print("wall_us", t, rev, *(round(median(s), 4) for s in series))
            for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3)):
                ds = [y-x for x, y in zip(series[a], series[b], strict=True)]
                print("cost_us", t, rev, a, b, round(median(ds), 4), sum(d > 0 for d in ds))
    check(next(lines) == "PASS" and next(lines, None) is None, "result")
    if not smoke:
        check(floor >= 10000000 and 200 * int(cost) < 8192 * floor, "timer coverage")
    print("verified", int(smoke), arms, cost, 0 if smoke else floor, len(log), flush=True)
    return arms


def trial():
    build, link = inputs()
    environment = env()
    with tempfile.TemporaryDirectory(prefix="strata-row-signal-") as tmp:
        obj, target = Path(tmp) / "signal.o", Path(tmp) / "component"
        print("build", sys.argv[1], tmp, flush=True)
        command(build + ["-c", HERE / FILES[1], "-o", obj], BUILD, environment, 600)
        before = digest(obj)
        check(inputs() == (build, link) and digest(obj) == before, "link inputs")
        args = link.copy()
        args[args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = obj
        args[args.index("strata")] = target
        command(args, BUILD, environment, 600)

        def receipt():
            check(inputs() == (build, link) and set(Path(tmp).iterdir()) == {obj, target}, "recipe")
            return digest(obj), target.stat().st_size, digest(target)

        record = receipt()
        print("component", sys.argv[1], *record, flush=True)
        arms = None
        for run, smoke in enumerate((True, False, False, False)):
            print("independent", run, flush=True)
            child = environment.copy()
            if smoke:
                child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                             UR_LOG_TRACING="level:info;flush:info;output:stderr")
            else:
                child.pop("UR_ENABLE_LAYERS")
                child.pop("UR_LOG_VALIDATION")
            check(record[0] == before and receipt() == record, "preflight")
            start = int(time.time())
            try:
                p = subprocess.run([target, "trace" if smoke else "plain"], cwd=tmp, env=child, timeout=180,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                check(len(p.stdout) < 32 << 20, "transcript")
                if p.returncode:
                    for line in p.stdout.splitlines():
                        if line.startswith(("proof ", "JOINFAIL ", "JOININPUT ", "TG signal fixture")):
                            print(line, flush=True)
                    print(p.stdout[-2048:], flush=True)
                check(p.returncode == 0, "execution")
            finally:
                journal = command(["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"],
                                  tmp, environment, 20)
                check(not re.search(r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                                    journal, re.I), journal[:500])
                check(receipt() == record, "postflight")
            got = analyze(p.stdout, smoke)
            check(arms is None or got == arms, "support mismatch")
            arms = got
        print("TG mapped rows complete", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
