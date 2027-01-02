"""Chronological replay of the serial TG host assignments with the real worker pool."""

from collections import Counter
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
from struct import unpack_from
import shlex
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import signal_graph as basis
from signal_graph import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest
ARMS = (0,1,2,3,6,7)
ORDER = (0,1,5,2,4,3)
PARENTS = {1:(0,), 2:(0,), 3:(0,1,2), 6:(0,2), 7:(0,1,3,6)}

CPU = HERE.parent / "row_int"
OVERLAY = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"
ROUTES = Path("/tmp/strata-row-jobs-zfbvjc5q/routes")
SIGNATURE = "75b2f714497ff3bdda783c46edf22c56d440080d5ffd2b338270a98b58ba0a03"
CONTROL = "91dd1696a8ee5ff68cd1a4db0620906cc65b8ad0"
JOBS = "36ba4ebf5a0ee346a2b7c081c4b305cd63b83145c2a53ab5aed6d5b7ef3c151b"


def render(source):
    def once(old, new):
        nonlocal source
        check(source.count(old) == 1, old)
        source = source.replace(old, new)

    once('#include "engine_host.hpp"', '#include "engine_host.hpp"\n#include "wave_test.hpp"\n'
         '#include <algorithm>\n#include <immintrin.h>')
    once("static bool compare(cpu::ExpertPool&", '#include "wave_range.inc"\n\nstatic bool compare(cpu::ExpertPool&')
    once("    if(mode==4) {", """    if(mode==4 && tg_wave) {
        if(audit) return false;
        tg_dispatch(pool,batch,count,*tg_wave);
    } else if(mode==4) {""")
    return source


def inputs():
    for path in (HERE/"wave_replay.py", HERE/"wave_replay.cpp", HERE/"wave_range.inc",
                 HERE/"wave_test.hpp",
                 CPU/"engine_host.cpp", CPU/"engine_host.hpp", CPU/"overlay_layout.hpp",
                 ROOT/"include/strata/sycl/qwen4_row_layout.hpp",
                 ROOT/"include/strata/sycl/qwen4_row_handoff.hpp",
                 ROOT/"include/strata/sycl/qwen4_row_decode.hpp", ROOT/"docs/QWEN4_ARC.md"):
        check(path.read_bytes() == git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}"), path.name)
    git(ROOT,"merge-base","--is-ancestor",CONTROL,sys.argv[1])
    observer = "bench/sycl/row_pp/host_jobs.py"
    check(git(ROOT, "show", f"{CONTROL}:{observer}") == (ROOT/observer).read_bytes(), "observer")
    check(digest(SOURCE/"engine/sycl/include/strata/core/window_jobs.hpp") == JOBS, "grouping")
    check(ROUTES.is_file() and not ROUTES.is_symlink() and digest(ROUTES) == SIGNATURE, "routes")
    pool = SOURCE/"engine/src/kernels/cpu/pool.cpp"
    check(digest(pool) == "97ebded693486005fc0e0471b9e554189efbfde0c4c286f001f4512b9c4c4a05",
          "pool monotone range claims")
    device, link = basis.inputs()
    # The device comparison has no host compiler inputs of its own. Use
    # the exact pool command and Zen 3 flags from the 4a7c7895e5 replay.
    commands = subprocess.check_output(["/usr/bin/ninja", "-t", "commands", "strata"],
                                       cwd=BUILD, timeout=30).splitlines(keepends=True)
    line, = (s for s in commands if s.endswith(b"/pool.cpp\n"))
    check(sha256(line).hexdigest() == "cc4d67671b232a0fc30f3d086b33c9b608dfda7c9a49d1ec400337908df6dddf",
          "pool compile command")
    args = shlex.split(line.decode())
    cpu = args[:args.index("-MD")]
    check(cpu[0] == device[0] and "-cl-fp32-correctly-rounded-divide-sqrt" in " ".join(link),
          "host compiler and device flags")
    host = [cpu[0], *(x for x in cpu if x.startswith(("-I", "-D"))),
            "-O3", "-std=c++20", "-march=znver3", "-fp-model=precise", "-ffp-contract=off", "-pthread"]
    check(sys.flags.optimize == 0, "renderer assertions")
    text = render((CPU/"engine_host.cpp").read_text())
    return host + ["-iquote",str(CPU),"-iquote",str(HERE)],link,text


def weights():
    ready = OVERLAY/"ready.json"
    check(digest(ready) == READY, "manifest")
    files = json.loads(ready.read_bytes())["files"]
    check(set(files) == {"experts.bin","row-signs.bin","native_experts.txt"}, "weights")
    for name, expected in files.items():
        check(digest(OVERLAY/name) == expected, name)
    check((OVERLAY/"experts.bin").stat().st_size == 19524485120, "extent")


def shapes():
    data = ROUTES.read_bytes()
    check(data[:4] == b"TGJ1" and sha256(data).hexdigest() == SIGNATURE, "workload")
    pos = 4
    cases = {}
    for task in (0, 1):
        for turn in (0, 1):
            a, b, n = unpack_from("<3I", data, pos)
            pos += 12
            check((a,b,n) == (task,turn,(906,1023)[task]), "capture extent")
            steps, entries, jobs, empty = n*40, 0, 0, 0
            counts = {m:[0]*10 for m in ARMS}
            for _ in range(n):
                t = data[pos]
                pos += 1
                check(1 <= t <= 8, "width")
                for _ in range(40):
                    ids = unpack_from(f"<{8*t}H", data, pos)
                    pos += 16*t
                    freq = Counter(e for e in ids if e < 256)
                    c = len(freq)
                    if not c:
                        empty += 1
                        continue
                    entries += freq.total()
                    jobs += c
                    pairs = sum((v+1)//2 for v in freq.values())
                    for mode, visit in counts.items():
                        if c <= 3:
                            visit[c-1] += 1
                            continue
                        work = pairs if mode & 1 else c
                        extra = work-c
                        partial = work%6 if mode & 2 and work > 6 and work%6 in (1,2,3) else 0
                        visit[3] += int(not extra and not partial)
                        visit[4] += int(extra > 0)
                        visit[5] += extra
                        if partial:
                            visit[5+partial] += 1
                            visit[9] += int(bool(mode & 4))
            check(min(counts[7]) > 0, "work coverage")
            cases[task,turn] = (steps,entries,jobs,empty), counts
    check(pos == len(data), "route extent")
    return cases


def analyze(raw, cases, rev):
    check(not re.search(r"failed|fatal|error|cannot pin", raw, re.I), "host diagnostic")
    lines = iter(re.findall(r"^(?:placement |timer |group |proof |host |PASS).*", raw, re.M))
    placement = next(lines)
    tag, count, total = next(lines).split()
    check(placement.startswith("placement ") and tag == "timer" and count == "8192" and
          int(total) > 0, "pinning and clocks")
    print("control", rev, placement, total, flush=True)
    results = {}
    seq = ORDER[::-1] if rev else ORDER
    for key, (shape, counts) in sorted(cases.items()):
        tag, *values = next(lines).split()
        check(tag == "group" and tuple(map(int,values)) == key+shape, "group")
        print("group", rev, *values, flush=True)
        for m in ARMS:
            tag, *values = next(lines).split()
            check(tag == "proof" and list(map(int,values)) == [m,*counts[m]], "proof dispatch")
            print("proof", *values)
        batches = []
        for i in range(len(ARMS)):
            cells = {}
            for j in range(len(ARMS)):
                tag, *fields = next(lines).split()
                row, col, arm, *rest = map(int,fields)
                check(tag == "host" and (row,col,arm) == (i,j,ARMS[(i+seq[j])%len(ARMS)]), "order")
                check(rest[:10] == counts[arm], "timed dispatch")
                ns, user, system, voluntary, preempt, minor, major = rest[22:]
                check(min(rest) >= 0 and user+system > 0 and
                      ns >= 10_000_000 and int(total)*200 < ns*8192 and not major, "timer or fault")
                cells[arm] = ns
                print("host", *fields)
            batches.append(cells)
        results[key] = batches
    check(next(lines) == "PASS" and next(lines,None) is None, "completion")
    return results


def decide(cases, results):
    ok = []
    for arm, parents in PARENTS.items():
        eligible = True
        saved = 0
        for parent in parents:
            for key in sorted(cases):
                a, b = ([s[parent]-s[arm] for s in p[key]] for p in results)
                wins = sum(d > 0 for d in a+b)
                passes = min(median(a),median(b)) > 0 and wins >= 8
                print("delta", *key, arm, parent, round(median(a)), round(median(b)),
                      round(median(a+b)), wins, int(passes))
                eligible &= passes
                if parent == 0:
                    saved += median(a+b)
        if eligible:
            ok.append((-saved,arm))
    print("select", min(ok)[1] if ok else 0, flush=True)


def trial():
    host, link, source = inputs()
    environment = env()
    cases = shapes()
    with tempfile.TemporaryDirectory(prefix="strata-row-wave-") as out:
        tmp = Path(out)
        body, target = tmp/"service.cpp", tmp/"component"
        body.write_text(source)
        files = (body, tmp/"service.o", tmp/"host.o")
        print("build", sys.argv[1], tmp, SIGNATURE, flush=True)
        check(body.read_text() == source, "rendered host")
        command(host+["-c",body,"-o",files[1]],BUILD,environment,300)
        check(inputs() == (host,link,source), "driver inputs")
        command(host+["-c",HERE/"wave_replay.cpp","-o",files[2]],BUILD,environment,300)
        before = tuple(map(digest,files))
        check(inputs() == (host,link,source) and body.read_text() == source and
              before == tuple(map(digest,files)), "link inputs")
        args = link.copy()
        index = args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")
        args[index:index+1] = [*files[1:]]
        args[args.index("strata")] = target
        command(args,BUILD,environment,600)

        def receipt():
            check(inputs() == (host,link,source) and set(tmp.iterdir()) == {*files,target}, "recipe")
            check(body.read_text() == source and before == tuple(map(digest,files)), "render")
            return (*before,target.stat().st_size,digest(target))

        record = receipt()
        print("component", sys.argv[1], *record, flush=True)
        child = environment.copy()
        child.update(STRATA_ROW_OVERLAY=str(OVERLAY),STRATA_ROW_SWEEP="5",STRATA_ROW_POOL="4")
        check("STRATA_ROW_POOL_CHECK" not in child and "STRATA_NUMA_SPLIT" not in child, "pool mode")
        results = []
        for rev in (0,1):
            weights()
            check(int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1]) >= 48 << 20,
                  "available RAM")
            check(receipt() == record, "preflight")
            start = int(time.time())
            print("process", rev, start, flush=True)
            try:
                progress = os.dup(sys.stdout.fileno())
                try:
                    p = subprocess.run([target,ROUTES,str(rev),str(progress)],cwd=tmp,env=child,
                                       pass_fds=(progress,), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT,text=True,timeout=9300)
                except subprocess.TimeoutExpired as exc:
                    print("wave timeout", (exc.stdout or b"")[:1 << 20].decode(errors="replace"), flush=True)
                    raise
                finally:
                    os.close(progress)
                check(len(p.stdout) <= 1 << 20, "output")
                try:
                    check(p.returncode == 0, ("execution", p.returncode))
                    results.append(analyze(p.stdout,cases,rev))
                except BaseException:
                    print("interrupted replay", p.stdout, flush=True)
                    raise
            finally:
                check(receipt() == record, "postflight")
                weights()
        decide(cases, results)
        print("wave replay complete", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
