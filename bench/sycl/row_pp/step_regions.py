"""Locate serial TG wait and CPU service by verifier width on two HTTP turns."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import step_proof as step
import rebuild_proof as history
from rebuild_proof import LOCK, ROOT, check, git, proof
from bytes_time import pp_link, public, row_long, service, suite

ORDER = (("summary", (0, 1)), ("ja", (1, 0)), ("ja", (0, 1)), ("summary", (1, 0)))
TAGS = (b"strata decode timing: ", b"Q4 decode exchange slots=", b"strata serve: KV streaming: ")


def guard():
    step.guard()
    name = str(HERE.relative_to(ROOT))
    check(HERE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + name), name)


def work():
    return step.work()


class Attributed(history.Replay):
    protocol = sys.modules[__name__]

    def __init__(self, observe, task, audit, ref):
        super().__init__(0, task, audit, ref)
        self.observe = observe

    def verify(self):
        guard()
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check("--prompt-cache" in args and str(args[args.index("--prompt-cache") + 1]) == "2",
              "prompt cache policy")
        check("STRATA_VERIFY_PROFILE" not in child and not self.proof, "no eager verification")
        check(args[0] == step.work()/"strata" and not any(k.startswith(
              (step.OPTION, "STRATA_ROW_TG_REGIONS", "STRATA_POOL_SPIN_US", "STRATA_ROW_EMPTY",
               "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED")) for k in child), "fitted inactive")
        if self.observe:
            child["STRATA_ROW_TG_REGIONS"]="1"
        child.update(STRATA_DECODE_TIMING="1", STRATA_QWEN4_DECODE_EXCHANGE="1")


def snapshot(pid):
    began = time.monotonic_ns()
    entries = {}
    for thread in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            name = (thread / "comm").read_text().strip()
        except FileNotFoundError:
            continue
        if thread.name == str(pid):
            name = "request"
        elif not name.startswith("strata-pool-"):
            continue
        check(name not in entries, "repeated pool name")
        run, delay, count = map(int, (thread / "schedstat").read_text().split())
        fields = (thread / "stat").read_text().rsplit(")", 1)[1].split()
        entries[name] = (thread.name, int(fields[19]), run, delay, count, int(fields[36]))
    check(set(entries) == {"request", *(f"strata-pool-{i}" for i in range(5))}, "pool threads")
    counters = suite.load_counters(pid)
    end = time.monotonic_ns()
    return end, end - began, entries, counters


def report(marks):
    check([m[0] for m in marks] == ["start", "first", "done"], "client observations")
    # The prompt through first output includes some TG. Avoid assigning its
    # run-queue time to PP. The first-to-done estimate misses that first TG.
    for (_, a), (tag, b) in zip(marks, marks[1:]):
        elapsed = b[0] - a[0]
        cost = a[1] + b[1]
        print("bounds", tag, elapsed, cost, flush=True)
        check(elapsed > 0 and (tag != "done" or 1000 * cost < elapsed), "sampling overhead")
        suite.pressure(a[3], b[3])
        parts = []
        for name in sorted(a[2]):
            x, y = a[2][name], b[2][name]
            check(x[:2] == y[:2], "thread continuity")
            run, delay, count = (y[i] - x[i] for i in range(2, 5))
            check(min(run, delay, count) >= 0, "scheduler regression")
            parts.append(f"{run}/{delay}/{count}/{x[5]}/{y[5]}")
        print("request-pool", tag, *parts, flush=True)


def regions(data, mode, timing_rows, task):
    # The caller supplies two complete request records. Never combine
    # the pipeline's SUM counters with these subintervals.
    rx = re.compile(rb"^ROWREG(END)? (.+)$", re.M)
    found = list(rx.finditer(data))
    check(not re.search(rb"^ROW(?:TGSTEP|BASESTEP|STEPFAULT|STEPCHECK)",data,re.M),
          "inactive TG graph options")
    check(data.count(b"ROWREG") == len(found) and bool(found) == bool(mode),
          "observer mode")
    if not mode:
        return
    index = series = 0
    aggregate = {}
    count = {}
    for item in found:
        row = item[2].split()
        check(all(x.isdigit() for x in row), "host clock fields")
        if not item[1]:
            check(len(row)==10 and series<2, "host record width")
            t, repeat, idx, n, wall, cpu, peak, slow, tail, active = map(int,row)
            check(t in step.WIDTHS and repeat in (0,1) and 0<=idx<=205 and
                  n>0 and (repeat or n==1) and peak<=wall and peak*n>=wall and
                  0<=slow<=n and slow*1000000<=tail<=wall and active<=cpu and
                  ((slow and peak>=1000000 and peak<=tail) or
                   (not slow and peak<1000000 and tail==active==0)), "region extent")
            position = (t-1)*2+repeat
            if idx == 0 and repeat==0 and index==position*206-206:
                check(index>0 and (t-1,0) in count and (t-1,1) not in count,
                      "missing first visit")
                index+=206
            check(index==position*206+idx, "region order")
            index+=1
            check(count.setdefault((t,repeat),n)==n, "nonuniform region count")
            aggregate[t,repeat,idx]=(wall,cpu,peak,slow,tail,active)
            continue
        check(len(row)==2 and index in (15*206,16*206) and series<2 and
              all((t,0) in count for t in step.WIDTHS), "region terminator")
        w, cost = map(int,row)
        check(w==proof.base.BASE[task][0] and w==sum(count.values()) and cost>0, "window total")
        def stats(tt, rr, ii):
            x=[aggregate[t,r,k] for t in tt for r in rr if (t,r) in count for k in ii]
            return tuple(max(f) if j==2 else sum(f) for j,f in enumerate(zip(*x)))
        def label(l):
            if l<2: return ("first","ple")[l]
            return ("postqsa","gdn","gdn","qsa")[l%4]
        def pack(v):
            return "/".join(map(str,v))
        all_t = range(1,9)
        all_r = (0,1)
        for t,r in count:
            check(stats([t],[r],range(205))[:2]==aggregate[t,r,205][:2],"disjoint sum")
        v = stats(all_t,all_r,[205])
        verify, reach, host = timing_rows[series]
        us = w*1000000
        bins = [list(range(3+k,203,5)) for k in range(5)]
        ratios = (v[0]/us-verify, stats(all_t,all_r,bins[1])[0]/us-reach,
                  stats(all_t,all_r,bins[2]+bins[3]+bins[4])[0]/us-host)
        print("meter", task, series, w, cost, pack(v), *(round(d,6) for d in ratios), flush=True)
        check(206*cost*w*100<8192*v[0], "observer clock cost >1%")
        check(max(map(abs,ratios))<.10,"clock and rounding residual")
        for j,indices in enumerate([[0],[1],[2],*bins,[203],[204]]):
            print("phase",series,j,pack(stats(all_t,all_r,indices)),flush=True)
        for j in ("first","ple","gdn","qsa","postqsa"):
            layers=[l for l in range(40) if label(l)==j]
            print("bucket",series,j,len(layers),*(pack(stats(all_t,all_r,[b[l] for l in layers]))
                  for b in bins[1:]),flush=True)
        for t in all_t:
            for r in all_r:
                if (t,r) not in count:
                    continue
                print("shape",series,t,r,count[t,r],*(pack(stats([t],[r],xx))
                      for xx in ([205],[0],bins[1],bins[3],[203])),flush=True)
        for l in range(40):
            print("layer",series,l,pack(stats(all_t,all_r,[bins[1][l]])),
                  pack(stats(all_t,all_r,[bins[3][l]])),flush=True)
        index=0
        count.clear()
        aggregate.clear()
        series+=1
    check(index==0 and series==2,"both meters")


def timing(data, rows, task, mode):
    gauges=[]
    series = [re.findall(b"^" + tag + rb".+$", data, re.M) for tag in TAGS]
    check(all(len(s) == len(rows) for s in series) and b"OVERFLOW" not in data, "timing coverage")
    for i, (row, t, e, k) in enumerate(zip(rows, *series, strict=True)):
        print("diagnostic", task, i, flush=True)
        # kv is a cumulative snapshot. Never add turn 1 to turn 2.
        row_long.decode_report(b"\n".join((t, e, k)) + b"\n", row, check)
        w = int(t[len(TAGS[0]):].split()[0])
        verify, reach, host, cpu, stage = map(float, re.search(
            rb"verify ([\d.]+) \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) "
            rb"\[plan [\d.]+ actq [\d.]+ jobs [\d.]+ CPU ([\d.]+)\] \+ stage ([\d.]+)\)", t
        ).groups())
        check(w == proof.base.BASE[task][0] and reach > 0 and 0 < cpu <= host and stage >= 0
              and verify + .0201 >= reach + host + stage, "verify regions")
        print("remainder", verify - reach - host - stage, flush=True)
        gauges.append((verify,reach,host))
    regions(data,mode,gauges,task)


def trial(_, ids, overlay, *, task, mode, seen):
    check(overlay == public.live.packed.ORIGINAL and mode in (0,1), "serial workload")
    policy = Attributed(mode, task, False, {})

    def request(proc, key, pid, model):
        rows = []
        for _ in range(2):
            marks = []
            time.sleep(2.2)
            try:
                row = row_long.measure(
                    public.api, public.http.route, check, proc, key, pid, model, task, qk=True,
                    boundary=lambda label, stamp: marks.append((label, snapshot(pid))),
                    on_error=lambda e: policy.report_error(e, key),
                    fingerprints=seen, model_id=(task, len(rows)), prior=[r["id"] for r in rows],
                )
            except Exception:
                policy.failed_request(key)
                raise
            report(marks)
            rows.append(row)
        return rows

    def review(data, profile, rows):
        # A prompt summary may precede the final streaming counters. Keep
        # the earlier server frames and append only the missing worker tail.
        until = time.monotonic() + 10
        while len(re.findall(rb"^strata serve: KV streaming: [^\n]+\n", data, re.M)) < 2:
            check(time.monotonic() < until and policy.log.stat().st_size < public.CAP,
                  "missing KV snapshot")
            time.sleep(.02)
            log = policy.log.read_bytes()
            first = data.find(TAGS[0])
            split = log.find(TAGS[0])
            check(0 <= split <= first and log.startswith(data[first - split:]), "worker append")
            data = data[:first - split] + log
            check(len(data) < public.CAP, "combined log limit")
        check(not re.search(
            rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
            rb"stall report|watchdog abort|^FATAL |^ERR |^Q4 routes |^strata decode GPU stages|"
            rb"^ROW(?:BYTEDIFF |VEDGE |CAPTURE |EDGE |SLAB|PRODUCT |TOKENS )|^strata prefill: GDN_HASH ",
            data, re.I | re.M), "service status")
        plans, sweeps = public.prefill(data, profile, 32765)
        check(len(plans) == 2 and plans[0][:4] == (1, 32765, 32765, 2048)
              and plans[1] == (0,) * 7 and [n for _, n, _, _ in sweeps] == [32765], "PP routes")
        policy.evidence(data)
        service(data, rows, task, mode, audit=True)
        timing(data, rows, task, mode)

    public.drive(pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def reader_self_test():
    import contextlib
    import io
    # T1 and T8 have no second appearance. All entries are 10 us,
    # including idle bins for this synthetic conservation test.
    windows=proof.base.BASE["summary"][0]
    raw=[]
    for t in range(1,9):
        for repeat in range(1 if t in (1,8) else 2):
            n=1+(windows-14 if (t,repeat)==(3,1) else 0)
            for i in range(206):
                dt=10000 if i<205 else 2050000
                raw.append(f"ROWREG {t} {repeat} {i} {n} {n*dt} {n*dt//2} {dt} " +
                           ("0 0 0" if i<205 else f"{n} {n*dt} {n*dt//2}"))
    raw.append(f"ROWREGEND {windows} 160000")
    report=("\n".join(raw)+"\n").encode()
    gauges=[(2.05,.4,1.2)]*2
    with contextlib.redirect_stdout(io.StringIO()):
        regions(b"",0,gauges,"summary")
        regions(report*2,1,gauges,"summary")
        for bad in (report,report*3,report.replace(b"1 0 4 1 ",b"1 0 3 1 ",1)+report,
                    report.replace(b"10000 5000",b"10000 5001",1)+report,
                    report.replace(b"160000",b"500000000")+report,
                    report+report.replace(b"ROWREGEND",b"ROWREGFAIL")):
            try:
                regions(bad,1,gauges,"summary")
            except RuntimeError:
                continue
            raise RuntimeError("invalid TG region record accepted")


def main():
    reader_self_test()
    guard()
    step.guard(full=True)
    setting = Path("/proc/sys/kernel/sched_schedstats")
    print("schedstats", setting.read_text().strip() if setting.is_file() else "unknown", flush=True)

    def compare(run):
        seen = {}
        for j, (task, mode) in enumerate(((k, m) for k, order in ORDER for m in order), 1):
            print("factor", 1, j, task, mode, flush=True)
            t0 = time.monotonic()
            run(public.live.packed.ORIGINAL, test=trial, task=task, mode=mode, seen=seen)
            print("finished", 1, j, task, mode, time.monotonic()-t0, flush=True)
        check(len(seen) == 4, "two tasks, two turns")

    public.live.main(compare)
    step.guard(full=True)
    guard()
    print("TG regional attribution complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG regional attribution")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(8100)
        main()
        signal.alarm(0)
