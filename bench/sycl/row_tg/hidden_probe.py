"""Isolate the serial TG hidden transform between real Unbound DPAS projections."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import three
from three import IC, LOCK, ROOT, check, command, digest, env, packed

MODES = 6
PLANS = 64
ORDER = ("trace", "check", "hidden", "chain", "chain", "hidden", "hidden", "chain")


def assets():
    manifest = packed.ORIGINAL / "ready.json"
    check(digest(manifest) == packed.READY, "row-v1 manifest")
    files = json.loads(manifest.read_bytes())["files"]
    check(set(files) == {"experts.bin", "native_experts.txt", "row-signs.bin"}, "assets")
    held = {manifest: packed.stamp(manifest)}
    for name, expected in files.items():
        path = packed.ORIGINAL / name
        held[path] = packed.stamp(path)
        check(digest(path) == expected and held[path] == packed.stamp(path), name)
    return held


def analyze(out, case, reverse, expected):
    trace = case == "trace"
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR|fatal", out, re.I), "runtime")
    check(not trace or "urCommandBuffer" in out, "recorded execution")
    selected = re.findall(r"^(?:clock |edges |shape |exact |ns |TG hidden ).*", out, re.M)
    lines = iter(selected)
    wall, cpu = (int(x) for x in next(lines).split()[1:])
    check(wall > 0 and cpu > 0, "clocks")
    floor = None
    count = 0
    for l in ((5,) if trace else (0, 5)):
        check(next(lines) == f"edges {l} 42", "invalid tests")
        for t in ((3,) if trace else range(1,9)):
            shapes = ([1] if trace else
                      ([1] if case == "check" else []) + [0] + ([2] if t > 1 else []))
            for shape in shapes:
                marker, *numbers = next(lines).split()
                layer, width, kind, total, *hist = map(int, numbers)
                check(marker == "shape" and (layer, width, kind) == (l, t, shape) and
                      len(hist) == t and total == sum(n*i for i, n in enumerate(hist, 1)) and
                      (all(hist) if shape == 1 else hist == expected[l, t]), "multiplicities")
                full = int(trace or case == "check" or (case == "chain" and shape == 0))
                check(next(lines) == f"exact {l} {t} {shape} {full} {MODES}", "chain and borders")
                if shape != 0 or case == "check":
                    continue
                for row in range(2 * MODES):
                    start = row if row < MODES else 2*MODES-1-row
                    step = -1 if (row >= MODES) ^ reverse else 1
                    for col in range(MODES):
                        arm = (start + step*col) % MODES
                        marker, *fields = next(lines).split()
                        *ids, ns, cost = map(int, fields)
                        check(marker == "ns" and ids == [l, t, full, row, col, arm, PLANS*(4 if full else 64)]
                              and ns >= 1000000 and cost > 0 and 2000*wall < 8192*ns, "timed batch")
                        floor = ns if floor is None else min(floor, ns)
                        count += 1
    check(next(lines) == "TG hidden complete" and not list(lines), "trailing")
    check(count == (0 if case in ("trace","check") else 1152), "sample count")
    print("timers", wall, cpu, floor, count, len(out), flush=True)


def trial():
    three.inputs()
    check(three.PLANS == PLANS, "route schedule")
    wire, windows, expected = three.schedule()
    stamps = assets()
    print("source", sys.argv[1], hashlib.sha256(wire).hexdigest(), windows, flush=True)
    environment = env()
    remaining = 64 << 20

    def validate():
        three.inputs()
        check(all(packed.stamp(p) == s for p,s in stamps.items()), "assets changed")
        check(three.schedule() == (wire, windows, expected), "work changed")

    with tempfile.TemporaryDirectory(prefix="strata-row-hidden-") as tmp:
        target = Path(tmp) / "component"
        host = Path(tmp) / "host.o"
        flags = [IC + "/bin/icpx", "-O3", "-std=c++20", "-march=znver3",
                 "-fp-model=precise", "-ffp-contract=off", "-I", ROOT / "include/strata/sycl"]
        validate()
        print(command(flags + ["-c", HERE / "three_cpu.cpp", "-o", host], tmp, environment, 120))
        obj = digest(host)
        validate()
        check(digest(host) == obj, "AVX2 object")
        log = command(flags + ["-fsycl", "-fsycl-targets=spir64_gen",
                      "-fsycl-device-code-split=per_kernel", "-Xsycl-target-backend=spir64_gen",
                      "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
                      HERE / "hidden_graph.cpp", host, "-o", target], tmp, environment, 600)
        remaining -= len(log.encode())
        for line in log.splitlines():
            if "spill" in line.lower() or "error:" in line.lower():
                print(line[:768])
        print("compiler output", len(log), "spill lines", sum("spill" in l.lower() for l in log.splitlines()))

        def identity():
            validate()
            check(set(Path(tmp).iterdir()) == {host, target}, "products")
            return digest(host), target.stat().st_size, digest(target)

        record = identity()
        print("component", sys.argv[1], *record, flush=True)
        for index,case in enumerate(ORDER):
            reverse = bool(index & 1)
            child = environment.copy()
            if case == "trace":
                child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                             UR_LOG_TRACING="level:info;flush:info;output:stderr")
            elif case != "check":
                del child["UR_ENABLE_LAYERS"], child["UR_LOG_VALIDATION"]
            print("worker", index, case, int(reverse), flush=True)
            check(record[0] == obj and identity() == record, "component inputs")
            start = int(time.time())
            try:
                check(remaining > 0, "log capacity")
                def bound():
                    resource.setrlimit(resource.RLIMIT_FSIZE, (remaining,remaining))
                with tempfile.TemporaryFile(dir=tmp) as log_file:
                    p = subprocess.run([target, packed.ORIGINAL, case, str(int(reverse))],
                                       input=b"" if case == "trace" else wire, env=child, cwd=tmp,
                                       stdout=log_file, stderr=subprocess.STDOUT, timeout=900,
                                       preexec_fn=bound)
                    used = log_file.tell()
                    check(0 < used < remaining, ("log budget",used,remaining))
                    remaining -= used
                    log_file.seek(0)
                    out = log_file.read().decode()
                if p.returncode:
                    print(out[-1800:], flush=True)
                else:
                    print("\n".join(re.findall(r"^(?:clock |edges |shape |exact |ns |TG hidden ).*", out, re.M)),
                          flush=True)
                check(p.returncode == 0, "execution")
                analyze(out, case, reverse, expected)
            finally:
                journal = command(["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"],
                                  tmp, environment, 20)
                check(not re.search(r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                                    journal, re.I), journal[:500])
                check(identity() == record, "postflight")
        check(assets() == stamps, "weight postflight")
        print("hidden comparison passed", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
