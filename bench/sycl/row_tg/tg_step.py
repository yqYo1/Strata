"""Check and measure the read-only serial GDN update on the actual B570 graph backend."""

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
sys.path.insert(0, str(HERE))
import signal_graph as recipe
from signal_graph import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest

FILES = ("tg_step.py","tg_step.cpp","tg_step.hpp",*recipe.FILES)
SYCL = SOURCE / "engine/sycl"
NATIVE = SYCL / "src/kernels/cuda/verify_kernels.dp.cpp"
SUPPORT = {
    "src/kernels/cuda/native_mmvq.dp.cpp": "7acc1c7ff9e648d5c0cb312a62941f9f952afc3b3951cae72ae18b182275cf28",
    "include/strata/kernels/native_mmvq.hpp": "9154875cf3e0550a7cc1b5977942a21fe1017653f59d1e43a5e50addc840d154",
    "include/strata/kernels/q8_1_finite.hpp": "6a3c49cabd87bf2b0b2f163c03986066f13c708c96adc34a83ad0234918e115b",
    "include/strata/kernels/verify_kernels.hpp": "c5cd7d8a2ffcde30d25dfb1641f1001a60688c7d54ca573efd5d101f7e8b8681",
    "../include/strata/kernels/verify_kernels.hpp": "a9b35b527ad72b7c4673fdfa60bd5c72ef422d14c022049716f4474b0449cf04",
    "../include/strata/core/geometries/q4_lite.hpp": "5440bdf36c8e0f5794a222a22c28a9b8bd77705a698910376b6ff32c090e9c0f",
}
GENERATED = "bcc2f83562668f325eb88faaf0aa467ec26a75b4bc92aa9abaf212a6cc38a11a"


def render():
    # From the pinned Niko MIT SYCL tree. Only the barriers are changed.
    text = NATIVE.read_text()
    start = text.index("struct GdnQ81 {")
    end = text.index("\n// S25 (STRATA_GDN_SPLIT=1)",start)
    raw = text[start:end]
    key = "template <bool ALL_OUT, bool Q, bool QK_REG = false>"
    mark = "        item_ct1.barrier();"
    check(raw.count(key) == 1 and raw.count(mark) == 4 and raw.endswith("}\n"), "GDN layout")
    raw = raw.replace(key, "template <int Mask, bool ALL_OUT, bool Q, bool QK_REG>")
    # Red_kv is read before the red_o barrier, red_o before the wsum
    # barrier. Every wsum read precedes the next red_kv barrier.
    # The top barrier only protects the nonregister ping-pong Q/K.
    local = "item_ct1.barrier(sycl::access::fence_space::local_space);"
    barrier = "        if constexpr (Mask & 1) " + local + "\n        else item_ct1.barrier();"
    first, rest = raw.split(mark, 1)
    return (first + "        static_assert(ALL_OUT && QK_REG);\n"
            "        if constexpr (!(Mask & 2)) {\n" + barrier + "\n        }" + rest.replace(mark,barrier))


def inputs():
    for name in FILES:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    args = recipe.inputs()
    for name, expected in SUPPORT.items():
        check(digest(SYCL / name) == expected, name)
    check(sha256(render().encode()).hexdigest() == GENERATED, "recurrence")
    return args


def analyze(log, smoke):
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR|fatal", log, re.I), "runtime")
    if smoke:
        check("urCommandBuffer" in log, "missing graph trace")
    check(log.count("GDN QK register broadcast enabled (GRF256)") == 1, "wrong GDN")
    lines = iter(re.findall(r"^(?:timer |shape |oracle |run |PASS).*", log, re.M))
    timer, n, cost = next(lines).split()
    check(timer == "timer" and n == "8192" and int(cost) > 0, "timer")
    depth = 2 if smoke else 30
    floor = 1 << 62
    for t in ((2, 8) if smoke else range(2,9)):
        shape = next(lines)
        check(shape == f"shape {depth} {t} {depth*524288} {depth*t*4096} {depth*t*1152}", "shape")
        print(shape, flush=True)

        def sample(pass_id, row, col, slot, repeats):
            line = next(lines)
            key, *nums = line.split()
            case = tuple(map(int, nums[:6]))
            ns, user, kernel, nv, ni = map(int, nums[6:])
            check(key == "run" and case == (t, pass_id, row, col, slot-1, repeats), "order")
            check(ns > 0 and min(user, kernel, nv, ni) >= 0, "counters")
            print(line, flush=True)
            return ns

        arms = 9
        for warm in (-2,-1):
            for slot in range(arms):
                sample(warm,0,slot,slot,1)
                if warm == -2 and slot == 0:
                    line = next(lines)
                    label, width, count, err = line.split()
                    check(label == "oracle" and (int(width), int(count)) == (t, depth*t*128)
                          and 0 <= float(err) < 0.01, "independent result")
                    print(line, flush=True)
        if smoke or t in (5,6,7):
            continue
        for rev in range(2):
            order = range(arms-1,-1,-1) if rev else range(arms)
            series = {m: [] for m in range(-1,8)}
            for row in order:
                for col in order:
                    slot = (row+col)%arms
                    ns = sample(rev,row,col,slot,24)
                    floor = min(floor,ns)
                    series[slot-1].append(ns)
            print("wall_us", t, rev, *(round(median(s)/24000,4) for s in series.values()))
            contrasts = [(m,-1) for m in range(8)] + [(m,0) for m in range(1,8)]
            contrasts += [(m,m^bit) for bit in (1,2,4) for m in range(1,8) if m&bit and m>bit]
            for x,y in contrasts:
                ds = [a-b for a,b in zip(series[y],series[x],strict=True)]
                print("saved", t,rev,x,y,round(median(ds)/24000,4),sum(d>0 for d in ds),sum(ds))
    check(next(lines) == "PASS" and next(lines,None) is None, "result")
    if not smoke:
        check(floor >= 2000000 and 200*int(cost) < 8192*floor, "timer coverage")
    print("verified", int(smoke),cost,0 if smoke else floor,len(log),flush=True)


def failure(log, rc):
    report = [s[:420] for s in log.splitlines() if re.search(
        r"^(timer |shape |run |oracle |difference |TG step |PASS)|ZE_RESULT_ERROR|UR_RESULT_ERROR|exception|error:",
        s, re.I)]
    print("exit", rc, "lines", len(report), *report[-15:], sep="\n", flush=True)


def trial():
    build, link = inputs()
    environment = env()
    with tempfile.TemporaryDirectory(prefix="strata-row-step-") as tmp:
        obj, target = Path(tmp) / "step.o", Path(tmp) / "component"
        print("build", sys.argv[1], tmp, flush=True)
        path = Path(tmp) / "tg_step.inc"
        path.write_text(render())
        check(digest(path) == GENERATED, "emission")
        command(build + ["-iquote",tmp,"-c", HERE / FILES[1], "-o", obj], BUILD, environment, 600)
        before = digest(obj)
        check(inputs() == (build, link) and digest(path) == GENERATED and digest(obj) == before, "link inputs")
        args = link.copy()
        args[args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = obj
        args[args.index("strata")] = target
        command(args, BUILD, environment, 600)

        def receipt():
            check(inputs() == (build, link) and digest(path) == GENERATED and
                  set(Path(tmp).iterdir()) == {obj, target, path}, "recipe")
            return digest(obj), target.stat().st_size, digest(target)

        record = receipt()
        print("component", sys.argv[1], *record, flush=True)
        for smoke in (True, False):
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
                p = subprocess.run([target, "trace" if smoke else "plain"], cwd=tmp, env=child, timeout=420,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                check(len(p.stdout) < 32 << 20, "transcript")
                if p.returncode:
                    failure(p.stdout, p.returncode)
                check(p.returncode == 0, "execution")
            finally:
                journal = command(["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"],
                                  tmp, environment, 20)
                check(not re.search(r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                                    journal, re.I), journal[:500])
                check(receipt() == record, "postflight")
            try:
                analyze(p.stdout, smoke)
            except Exception:
                failure(p.stdout, p.returncode)
                raise
        print("TG step component complete", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
