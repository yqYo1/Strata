"""Replay the actual split-column TG assignments without changing model or placement."""

from collections import Counter
import fcntl
from hashlib import sha256
import json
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
from split_dispatch import render

CPU = HERE.parent / "row_int"
OVERLAY = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"
ROUTES = Path("/tmp/strata-row-jobs-zfbvjc5q/routes")
SIGNATURE = "75b2f714497ff3bdda783c46edf22c56d440080d5ffd2b338270a98b58ba0a03"
CONTROL = "91dd1696a8ee5ff68cd1a4db0620906cc65b8ad0"
JOBS = "36ba4ebf5a0ee346a2b7c081c4b305cd63b83145c2a53ab5aed6d5b7ef3c151b"


def inputs():
    for path in (HERE/"split_replay.py", HERE/"split_replay.cpp", HERE/"split_projection.hpp",
                 HERE/"split_dispatch.py", HERE.parent/"row_cpu/decode_down.hpp",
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
            summary = {count: Counter() for count in (1,2,3)}
            full = Counter()
            waves = Counter()
            split_rows = Counter()
            for _ in range(n):
                t = data[pos]
                pos += 1
                check(1 <= t <= 8, "width")
                for layer in range(40):
                    ids = unpack_from(f"<{8*t}H", data, pos)
                    pos += 16*t
                    freq = Counter(e for e in ids if e < 256)
                    if len(freq) >= 4:
                        count = len(freq)
                        passes = [(m+1)//2 for m in freq.values()]
                        key = (count if count < 13 else 13)
                        full[key] += 1
                        waves.update({(key, "extra"): sum(passes)-count,
                                      (key, "more"): int(max(passes)>1),
                                      (key, "sum"): sum(passes)})
                        split_rows[sum(passes)%6] += int(sum(passes)>6)
                    if len(freq) in summary:
                        summary[len(freq)].update(
                            steps=1, entries=freq.total(), six=(layer>=5),
                            repeats=(freq.total()>len(freq)),
                            single=sum(x%2 for x in freq.values()),
                            double=sum(x//2 for x in freq.values()),
                            span=sum((x+1)//2 for x in freq.values())*(1677312 if layer<5 else 1939456))
            for key in sorted(full):
                print("whole", task, turn, key, full[key],
                      *(waves[key,field] for field in ("extra","more","sum")), flush=True)
            print("tails", task, turn, *(split_rows[i] for i in range(6)), flush=True)
            for count, record in summary.items():
                key = (task, turn, count)
                cases[key] = tuple(record[k] for k in ("steps","entries","six","repeats"))
                print("shape", *key, *cases[key], record["single"], record["double"], record["span"], flush=True)
    check(pos == len(data), "route extent")
    return cases


def analyze(raw, cases, rev):
    check(not re.search(r"failed|fatal|error|cannot pin", raw, re.I), "host diagnostic")
    lines = iter(re.findall(r"^(?:placement |integer |timer |group |host |PASS).*", raw, re.M))
    placement = next(lines)
    check(placement.startswith("placement ") and next(lines) == "integer 40", "pinning and edges")
    tag, count, total = next(lines).split()
    check(tag == "timer" and count == "8192" and int(total) > 0, "clocks")
    print("control", rev, placement, total, flush=True)
    results = {}
    seq = [0, 1, 7, 2, 6, 3, 5, 4]
    if rev:
        seq.reverse()
    for task in (0,1):
        for turn in (0,1):
            for c in ((3,2,1) if rev else (1,2,3)):
                key = task, turn, c
                tag, *values = next(lines).split()
                check(tag == "group" and tuple(map(int,values)) == key + cases[key], "coverage")
                print("group", rev, *values, flush=True)
                batches = []
                for i in range(8):
                    cells = {}
                    for j in range(8):
                        tag, *fields = next(lines).split()
                        row, col, arm, *other = map(int, fields)
                        check(tag == "host" and (row,col,arm) == (i,j,(i+seq[j])%8), "order")
                        ns, user, system, voluntary, preempt, minor, major = other[6:]
                        check(min(other) >= 0 and user+system > 0 and
                              ns >= 10_000_000 and int(total)*200 < ns*8192 and not major, "timer or fault")
                        cells[arm] = ns
                        print("host", *fields)
                    batches.append(cells)
                results[key] = batches
    check(next(lines) == "PASS" and next(lines,None) is None, "completion")
    return results


def decide(cases, results):
    # Preserve the paired row as the comparison unit. A change has to beat
    # control and each immediate parent, separately on all four turns.
    for c in (1,2,3):
        ok = []
        for arm in range(1,8):
            eligible = True
            saved = 0
            parents = {0} | {arm ^ mask for mask in (1,2,4) if arm & mask}
            for parent in sorted(parents):
                for key in sorted(k for k in cases if k[2] == c):
                    a, b = ([s[parent]-s[arm] for s in p[key]] for p in results)
                    wins = sum(d > 0 for d in a+b)
                    passes = min(median(a),median(b)) > 0 and wins >= 10
                    print("delta", *key, arm, parent, round(median(a)), round(median(b)),
                          round(median(a+b)), wins, int(passes))
                    eligible &= passes
                    if parent == 0:
                        saved += median(a+b)
            if eligible:
                ok.append((-saved,arm))
        print("select", c, min(ok)[1] if ok else 0, flush=True)


def trial():
    host, link, source = inputs()
    environment = env()
    cases = shapes()
    with tempfile.TemporaryDirectory(prefix="strata-row-split-") as out:
        tmp = Path(out)
        body, target = tmp/"service.cpp", tmp/"component"
        body.write_text(source)
        files = (body, tmp/"service.o", tmp/"host.o")
        print("build", sys.argv[1], tmp, SIGNATURE, flush=True)
        check(body.read_text() == source, "rendered host")
        command(host+["-c",body,"-o",files[1]],BUILD,environment,300)
        check(inputs() == (host,link,source), "driver inputs")
        command(host+["-c",HERE/"split_replay.cpp","-o",files[2]],BUILD,environment,300)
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
        results = []
        for rev in (0,1):
            weights()
            check(int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1]) >= 48 << 20,
                  "available RAM")
            check(receipt() == record, "preflight")
            start = int(time.time())
            print("process", rev, start, flush=True)
            try:
                p = subprocess.run([target,ROUTES,str(rev)],cwd=tmp,env=child,
                                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=4800)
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
        print("split replay complete", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
