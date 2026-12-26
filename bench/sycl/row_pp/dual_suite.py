"""Run all three cache-on Unbound workloads using one serial server policy."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import tomllib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_http as public
import row_long
import row_coding
from run import LOCK, ROOT, check, git

WORKLOADS = ("summary", "ja", "coding")
BUDGET_SECONDS = 54000
POLICIES = {
    "a": (public.live.packed.ORIGINAL, 8192),
    "b": (public.live.packed.ORIGINAL, 16384),
    "c": (public.live.packed.MIXED, 16384),
    "d": (public.live.packed.MIXED, 8192),
}


def verify_clients():
    # drive() verifies the engine, generated worker and service before
    # and after every trial. The clients add a separate workload contract.
    clients = ("row_coding.py", "row_long.py", "terminal_idle.py", "terminal_tasks.json")
    for module in (Path(__file__).resolve(), *(HERE.parent / name for name in clients)):
        check(module.read_bytes() == git(ROOT, "show", sys.argv[1]+":"+str(module.relative_to(ROOT))), module)
    return row_coding.tasks("session", check)


def load_counters(pid):
    # Take two snapshots outside client timing. The engine's process counters
    # separate PP, refill, handoff and TG. System deltas include other clients.
    cpus = {}
    for line in Path("/proc/stat").read_text().splitlines():
        key, *values = line.split()
        if key.startswith("cpu") and key != "cpu":
            cpus[key] = tuple(map(int, values[:8]))  # guest ticks are already included
    text = (Path("/proc")/str(pid)/"stat").read_text().rsplit(")", 1)[1].split()
    return cpus, int(text[11])+int(text[12]), int(text[19])


def pressure(before, after):
    a, user, start = before
    b, used, end = after
    check(a.keys() == b.keys() and start == end and used >= user, "worker or CPU set changed")
    total = busy = 0
    per_cpu = {}
    for key, base in a.items():
        delta = [x-y for x, y in zip(b[key], base)]
        t = sum(delta)
        active = t-delta[3]-delta[4]
        total += t
        busy += active
        per_cpu[key] = (active, t)
    print("scheduler ticks Hz", os.sysconf("SC_CLK_TCK"), "engine", used-user,
          "other estimate", busy-(used-user), "system", busy, total, per_cpu, flush=True)


def trial(_, ids, overlay, *, work, task, identity, width, fingerprints):
    coding = task == "coding"
    verify_clients()

    def request(proc, key, pid, model):
        before = load_counters(pid)
        if coding:
            result = row_coding.run("session", public.api, check, proc, pid, key, model, identity)
        else:
            result = row_long.measure(public.api, public.http.route, check, proc, key, pid, model,
                                      task, qk=overlay == public.live.packed.ORIGINAL,
                                      fingerprints=fingerprints, model_id=overlay.name)
        pressure(before, load_counters(pid))
        return result

    def review(data, profile, result):
        check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                            rb"stall report|watchdog abort|^FATAL |^ERR ", data, re.I|re.M), "engine fault")
        plans, sweeps = public.prefill(data, profile, width)
        print("native plans", plans, flush=True)
        if coding:
            rows, trials = result
            check([t["task"] for t in trials] == list(row_coding.TASKS), "session order")
            row_coding.report(data, rows, trials, check, reserve=0)
            passes = [p for r in rows for p in r["passes"]]
            check(len(plans) == len(passes), "session PP coverage")
            for plan, p in zip(plans, passes):
                check(plan[1] <= p["read"], "layer reads exceed native suffix")
            for r in rows:
                print("coding request", json.dumps(r, separators=(",", ":")), flush=True)
            clock_ns = sum(p["cpu"]["read_ns"][0] for p in passes)
            duration_us = [sum(p["cpu"][phase][0] for p in passes) for phase in ("pp", "tg")]
            check(0 < clock_ns < 10*min(duration_us), "coding observer overhead")
        else:
            row_long.reconcile(data, result, check, reserve=0)
            check(min(result["prompt_ms"], result["decode_ms"]) >= 1000, "short phase")
            # Both HTTP prompts leave three rows for the verifier after
            # the assistant-turn checkpoint and before the first TG input.
            lengths = [min(width, 32765-start) for start in range(0, 32765, width)]
            check(len(plans) == 1 and plans[0][:4] == (1, 32765, width, 2048)
                  and [n for _, n, _, _ in sweeps] == lengths, "cold long PP")
            print("rate", task, result["prompt_read"]*1000/result["prompt_ms"],
                  result["engine_generated"]*1000/result["decode_ms"],
                  result["drafts_accepted"], result["drafts_offered"], flush=True)

    public.drive(work, overlay, width, request, review, coding=coding)
    verify_clients()


def main():
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)
    order = ("a1", "b1", "c1", "d1", "d2", "c2", "b2", "a2")
    fingerprints = {}
    public.verify(work)
    paths = verify_clients()
    check([p.name for p in paths] == ["cancel-async-tasks", "log-summary-date-ranges", "regex-log"],
          "three coding tasks")
    names = {arm: sys.argv[1][:12]+"-cap-"+arm for arm in order}
    # These are admission estimates, not reductions in the task timeouts.
    # Use the same three timeout fields and per-task allowance as row_coding.
    coding_budget = 0
    for path in paths:
        cfg = tomllib.loads((path/"task.toml").read_text())
        coding_budget += (cfg["environment"]["build_timeout_sec"] +
                          cfg["agent"]["timeout_sec"] + cfg["verifier"]["timeout_sec"] + 1200)
    for name in names.values():
        for path in paths:
            job = f"row-{name}-session-{path.name}"
            check(not (Path("jobs")/job).exists() and not Path(job+".log").exists(), "trial exists")

    def suite(run):
        for arm in order:
            overlay, width = POLICIES[arm[0]]
            for task in WORKLOADS:
                allowance = 300 + (coding_budget if task == "coding" else 1800)
                remaining = signal.getitimer(signal.ITIMER_REAL)[0]
                check(remaining > allowance, ("incomplete suite, watchdog", arm, task, remaining))
                started = time.monotonic()
                print("suite start", names[arm], overlay.name, width, task, flush=True)
                run(overlay, test=trial, work=work, task=task, identity=names[arm],
                    width=width, fingerprints=fingerprints)
                print("suite complete", names[arm], task, "with setup", time.monotonic()-started,
                      flush=True)
        check(len(fingerprints) == 4, "long output coverage")

    public.live.main(suite)


if __name__ == "__main__":
    def expired(*_):
        raise TimeoutError("three-workload trial")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(BUDGET_SECONDS)
        main()
        signal.alarm(0)
