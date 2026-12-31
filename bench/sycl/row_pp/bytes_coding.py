"""Exercise a verified PP scratch worker on an ordinary three-task Harbor session."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bytes_time import LOCK, ROOT, Stage, check, git, pp_link, proof, public, suite


def validate(mask):
    path = Path(__file__).resolve()
    check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
          "Pi controller")
    check(mask in (0, 7), "coding policy")
    public.verify(pp_link.CAPACITY)
    Stage(mask).verify()
    return suite.verify_clients()


def coverage(data, sweeps, mask):
    """Reconcile every layer with its physical sweep, including short end chunks."""
    calls = public.live.numbers(data, rb"^ROWBYTES (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(len(calls) == data.count(b"ROWBYTES "), "byte records")
    cursor = eligible = active = total = 0
    for _, rows, _, _ in sweeps:
        check(rows > 0 and cursor < len(calls), "missing sweep")
        start = calls[cursor][4]
        for layer in range(3, 40, 4):
            for i in range(0, rows, 2048):
                n = min(2048, rows - i)
                hit = n >= 2044 and start + i + n <= 32768
                want = (mask, mask if hit else 0, 0, layer, start + i, n)
                check(calls[cursor:cursor+1] == [want], ("dispatch", cursor, want))
                cursor += 1
                total += n
                if hit:
                    eligible += n
                    active += n if mask else 0
    check(cursor == len(calls), "surplus byte records")
    print("coding PP", mask, cursor, total, eligible, active, flush=True)
    return total, eligible, active


def review(data, profile, rows, trials, mask, width, inspect):
    check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                        rb"stall report|watchdog abort|^FATAL |^ERR |^ROWBYTE(?:DIFF|OK) |"
                        rb"^Q4 routes |^strata decode timing:|^ROWEDGE |^ROWSLAB", data, re.M | re.I),
          "worker fault or diagnostic path")
    check([t["task"] for t in trials] == list(suite.row_coding.TASKS), "three tasks")
    suite.row_coding.report(data, rows, trials, check, reserve=0)
    plans, sweeps = public.prefill(data, profile, width)
    passes = [p for r in rows for p in r["passes"]]
    check(len(plans) == len(passes) and all(plan[1] <= p["read"] for plan, p in zip(plans, passes)),
          "coding PP accounting")
    for row in rows:
        print("coding request", json.dumps(row, separators=(",", ":")), flush=True)
    clock_ns = sum(p["cpu"]["read_ns"][0] for p in passes)
    duration_us = [sum(p["cpu"][phase][0] for p in passes) for phase in ("pp", "tg")]
    check(0 < clock_ns < 10*min(duration_us), "observer cost")
    coverage(data, sweeps, mask)
    if inspect:
        inspect(data, passes)


def session(overlay, identity, *, policy, stage, environment, mask, width=16384, inspect=None):
    # dual_http is part of the pinned build recipe. Leave its legacy
    # two-switch experiment intact. Use its ordinary coding configuration
    # with the separately authenticated executable and the tested policy.
    check(overlay == public.live.packed.ORIGINAL, "row-v1")
    profile = public.ColdProfile(public.live.PROFILE, mixed=False)
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    check(available >= 62*1024**2, "RAM")
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="strata-row-http-") as d, tempfile.TemporaryFile() as log:
        tmp = Path(d)
        cmd, child, cfg = public.serve_options(stage, overlay, tmp, key, 16384, coding=True)
        # Require the exact same execution policy as the two long texts.
        args = [pp_link.CAPACITY/"strata", "--serve", *cfg["args"]]
        before = child.copy()
        policy.configure(args, child)
        check([str(args[0]), *args[2:]] == [cfg["exe"], *cfg["args"]]
              and child == {**before, **environment}
              and cfg["max_tokens"] == 0 and cfg["reasoning_budget_tokens"] == 262144
              and cfg["answer_budget_tokens"] == 131072, "coding settings")
        worker = Path(cfg["log"])
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", public.api.PORT))
        limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (public.CAP, limit[1]))
        try:
            proc = subprocess.Popen(cmd, cwd=tmp/"terminal", env=child, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        try:
            pid = public.http.admission(proc, key, child, cfg)
            check(worker.stat().st_size < public.CAP, "boot log limit")
            public.boot(worker.read_bytes(), profile)
            start = suite.load_counters(pid)
            rows, trials = suite.row_coding.run("session", public.api, check, proc, pid, key,
                                                cfg["model_name"], identity)
            suite.pressure(start, suite.load_counters(pid))
            check(proc.poll() is None and log.tell()+worker.stat().st_size < public.CAP, "worker health")
            review(public.collect(proc, log, worker), profile, rows, trials, mask, width, inspect)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(30)


def trial(_, ids, overlay, *, mask, identity):
    validate(mask)
    session(overlay, identity, policy=Stage(mask), stage=proof.work(),
            environment={"STRATA_ROW_PP_E2M1": str(mask)}, mask=mask)
    validate(mask)


def compose():
    # Harbor probes the package manager in the unmodified task image.
    # Provider status text mixed into stdout corrupts that probe.
    home = suite.row_coding.harbor.HOME
    check(Path.cwd() == home and home.stat().st_mode & 0o077 == 0, "private working directory")
    pins = {
        "compose.conf": "46a9437c0293e9735ed26701115af5b76cab6773108ff7473d0d324180ad4623",
        "pc/bin/podman-compose": "59c2ef5bd7787275b71abf60758d6e7adad677d37ccba138ef12a700f172f3ee",
        "pc/lib/python3.12/site-packages/podman_compose.py":
            "10df1662477a673dc803c03e89c1bc1fba6c8c091e716fb6c7dd09c0081e1255",
    }
    for name, expected in pins.items():
        check(hashlib.sha256((home/name).read_bytes()).hexdigest() == expected, name)
    os.environ["CONTAINERS_CONF_OVERRIDE"] = str(home/"compose.conf")
    version = subprocess.run(["podman", "compose", "version"], capture_output=True, check=True, timeout=30)
    check(not version.stderr and version.stdout.splitlines() ==
          [b"podman version 4.9.3", b"podman-compose version 1.6.0"], "quiet compose provider")


def compare(paths, label, order, trial):
    compose()
    names = [f"{sys.argv[1][:12]}-{label}-{i}-{m}" for i, m in enumerate(order, 1)]
    allowance = 300
    check([p.name for p in paths] == ["cancel-async-tasks", "log-summary-date-ranges", "regex-log"],
          "session order")
    for path in paths:
        cfg = tomllib.loads((path/"task.toml").read_text())
        allowance += (cfg["environment"]["build_timeout_sec"] +
                      cfg["agent"]["timeout_sec"] + cfg["verifier"]["timeout_sec"] + 1200)
        for name in names:
            job = f"row-{name}-session-{path.name}"
            check(not (Path("jobs")/job).exists() and not Path(job+".log").exists(), "existing trial")

    def compare_sessions(run):
        for name, mode in zip(names, order, strict=True):
            check(signal.getitimer(signal.ITIMER_REAL)[0] > allowance, "whole session allowance")
            compose()
            print("coding start", name, flush=True)
            start = time.monotonic()
            run(public.live.packed.ORIGINAL, test=trial, mask=mode, identity=name)
            compose()
            print("coding complete", name, time.monotonic()-start, flush=True)
    public.live.main(compare_sessions)


def main():
    compare(validate(0), "bytes", (0, 7, 7, 0), trial)


if __name__ == "__main__":
    def expired(*_):
        raise TimeoutError("coding session")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(45000)
        main()
        signal.alarm(0)
