"""Measure TG host service changes over the observed physical CPU assignments."""

from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from struct import unpack_from
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import signal_graph as basis
from signal_graph import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest
from tg_consumer import render

CPU = HERE.parent / "row_int"
OVERLAY = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"
ROUTES = Path("/tmp/strata-row-assign-qkepe8jv/routes")
SIGNATURE = "4003f07bb6538392015102c71998fde375fc1fb199ce8c178e9b5a73568125d8"
CONTROL = "30c62c6a6e0ad25ba37cb03c6da187ed7cacbffe"
JOBS = "36ba4ebf5a0ee346a2b7c081c4b305cd63b83145c2a53ab5aed6d5b7ef3c151b"
THRESHOLD = {4: 315900, 8: 23135}
ORDER = (0, 1, 0, 1, 1, 0, 1, 0, 0, 1)


def inputs():
    for path in (HERE/"host_replay.py", HERE/"host_replay.cpp", HERE/"tg_receive.inc",
                 HERE/"tg_consumer.py", ROOT/"docs/QWEN4_ARC.md"):
        check(path.read_bytes() == git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}"), path.name)
    git(ROOT,"merge-base","--is-ancestor",CONTROL,sys.argv[1])
    observer = "bench/sycl/row_pp/host_routes.py"
    check(git(ROOT, "show", f"{CONTROL}:{observer}") == (ROOT/observer).read_bytes(), "observer")
    check(digest(SOURCE/"engine/sycl/include/strata/core/window_jobs.hpp") == JOBS, "grouping")
    check(ROUTES.is_file() and not ROUTES.is_symlink() and digest(ROUTES) == SIGNATURE, "routes")
    _, host, link = basis.inputs()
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
    check(data[:4] == b"A8R1" and sha256(data).hexdigest() == SIGNATURE, "workload")
    pos = 4
    cases = []
    for task in (0, 1):
        for turn in (0, 1):
            for t in (4, 8):
                a, b, c, n = unpack_from("<4I", data, pos)
                pos += 16
                check((a,b,c) == (task,turn,t) and 1 <= n <= 1200, "headers")
                empty = split = entries = jobs = passes = requests = 0
                for row in range(n*40):
                    ids = unpack_from(f"<{8*t}H", data, pos)
                    pos += 16*t
                    freq = Counter(e for e in ids if e < 256)
                    entries += freq.total()
                    jobs += len(freq)
                    empty += not freq
                    split += 0 < len(freq) <= 3
                    requests += freq.total() * (6//len(freq) if 0 < len(freq) <= 3 else 1)
                    passes += sum((count+1)//2 for count in freq.values())
                cases.append((task,turn,t,n,empty,split,jobs,entries))
                print("shape", *cases[-1], passes, requests, flush=True)
    check(pos == len(data), "route extent")
    return cases


def analyze(raw, cases, rev):
    check(not re.search(r"failed|fatal|error|cannot pin", raw, re.I), "host diagnostic")
    lines = iter(re.findall(r"^(?:placement |negative |timer |group |host |PASS).*", raw, re.M))
    placement = next(lines)
    check(placement.startswith("placement ") and next(lines) == "negative 2 6", "pinning and status")
    tag, count, total = next(lines).split()
    check(tag == "timer" and count == "8192" and int(total) > 0, "clocks")
    print(placement, total, flush=True)
    results = {}
    for case in cases:
        tag, *values = next(lines).split()
        check(tag == "group" and tuple(map(int,values)) == case, "coverage")
        task, turn, width, n = case[:4]
        key = (task, turn, width)
        print("group", rev, *case)
        pairs = []
        for i, mode in enumerate(ORDER):
            tag, *fields = next(lines).split()
            index, arm, windows, ns, user, system, voluntary, preempt, minor, major = map(int, fields)
            check(tag == "host" and (index,arm,windows) == (i-2,mode^rev,n*((16+n-1)//n)), "order")
            check(min(user,system,voluntary,preempt,minor,major) >= 0 and user+system > 0 and
                  ns >= 10_000_000 and int(total)*200 < ns*8192 and not major, "timer or fault")
            print("host", *fields)
            if index >= 0:
                if not index % 2:
                    pairs.append({})
                pairs[-1][arm] = ns/windows
        deltas = [p[0]-p[1] for p in pairs]
        results[key] = deltas
        print("difference", rev, *key, *(round(x) for x in deltas), flush=True)
    check(next(lines) == "PASS" and next(lines,None) is None, "completion")
    return results


def trial():
    host, link, source = inputs()
    environment = env()
    cases = shapes()
    with tempfile.TemporaryDirectory(prefix="strata-row-host-") as out:
        tmp = Path(out)
        body, target = tmp/"service.cpp", tmp/"component"
        body.write_text(source)
        files = (body, tmp/"service.o", tmp/"host.o")
        print("build", sys.argv[1], tmp, SIGNATURE, flush=True)
        command(host+["-c",body,"-o",files[1]],BUILD,environment,300)
        command(host+["-c",HERE/"host_replay.cpp","-o",files[2]],BUILD,environment,300)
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
                                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
                check(len(p.stdout) <= 1 << 20, "output")
                if p.returncode:
                    print(p.stdout[-1600:], flush=True)
                check(p.returncode == 0, "execution")
                results.append(analyze(p.stdout,cases,rev))
            finally:
                check(receipt() == record, "postflight")
                weights()
        for t in (4,8):
            eligible = True
            for key in sorted(results[0]):
                if key[2] != t:
                    continue
                a, b = (r[key] for r in results)
                wins = sum(d > 0 for d in a+b)
                ok = min(median(a),median(b)) > 0 and median(a+b) > THRESHOLD[t] and wins >= 6
                print("case", *key, round(median(a)), round(median(b)), round(median(a+b)), wins, int(ok))
                eligible &= ok
            print("candidate",t,int(eligible),flush=True)
        print("host replay complete", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
