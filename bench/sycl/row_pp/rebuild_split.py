"""TG attribution on two cache-on HTTP turns after independent PP history choices."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import rebuild_proof as history
from rebuild_proof import LOCK, ROOT, check, git, proof
from bytes_time import pp_link, public, row_long, service, suite

ORDER = (("summary", (0, 4)), ("ja", (4, 0)), ("ja", (0, 4)), ("summary", (4, 0)))
TAGS = (b"strata decode timing: ", b"Q4 decode exchange slots=", b"strata serve: KV streaming: ")


def guard():
    name = str(HERE.relative_to(ROOT))
    check(HERE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + name), name)


class Attributed(history.Replay):
    def verify(self):
        guard()
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check("--prompt-cache" in args and str(args[args.index("--prompt-cache") + 1]) == "2",
              "prompt cache policy")
        check("STRATA_VERIFY_PROFILE" not in child and not self.proof, "no eager verification")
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


def timing(data, rows, task):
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


def trial(_, ids, overlay, *, task, mode, seen):
    check(overlay == public.live.packed.ORIGINAL and mode in (0, 4), "serial workload")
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
        timing(data, rows, task)

    public.drive(pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def main():
    guard()
    history.guard(full=True)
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
    history.guard(full=True)
    guard()
    print("PP history attribution complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("history attribution")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(8100)
        main()
        signal.alarm(0)
