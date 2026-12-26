"""Accounting for a single cache-preserving Harbor/Pi session on row-v1."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time
import tomllib

import terminal_idle as harbor

FIELDS = ("id prompt_tokens prompt_read reused output_tokens engine_generated "
          "prompt_ms decode_ms drafts_accepted drafts_offered first_engine_token_s finish").split()


def collect(snap, rows, check):
    total = snap["totals"]["requests"]
    history = snap["requests"][::-1]
    start = total - len(history)
    check(0 <= start <= len(rows) <= total, "missing API history")
    overlap = len(rows) - start
    for i, item in enumerate(history):
        if i < overlap:
            check(item["id"] == rows[start+i]["id"], "history discontinuity")
            continue
        row = {k: item[k] for k in FIELDS}
        check(row["prompt_tokens"] == row["reused"] + row["prompt_read"] and
              (rows or not row["reused"]), "input accounting")
        rows.append(row)
    check(len({r["id"] for r in rows}) == total, "duplicate request")


def instrument(code, check):
    # Private Pi endpoint only. Record Pi's estimate before requesting
    # the same server-computed total as the two other benchmark clients.
    for anchor, marker in [
        ("def _openai(self, req):",
         'print("ROWCAP", req.get("max_completion_tokens"), req.get("max_tokens"), flush=True)'),
        ("last = request_stats(segments)",
         'print("ROWPASSES", len(segments), flush=True)'),
    ]:
        lines = code.splitlines(True)
        indexes = [i for i, line in enumerate(lines) if line.strip().startswith(anchor)]
        check(len(indexes) == 1, anchor)
        i, = indexes
        indent = lines[i].split(anchor)[0]
        if anchor.startswith("def "):
            indent += "    "
            marker += "\n" + indent + "req = dict(req, max_completion_tokens=0, max_tokens=0)"
        lines.insert(i+1, indent + marker + "\n")
        code = "".join(lines)
    return code


def reconcile(data, rows, check, *, reserve=8):
    check(reserve in (0, 8), "worker reserve")
    def records(name):
        return re.findall(rb"^" + name + rb" (.+)$", data, re.M)

    caps, limits, counts, commands = map(records, (b"ROWCAP", b"ROWLIMIT", b"ROWPASSES", b"ROWGEN"))
    native = records(b"strata serve: prompt")
    clocks = records(b"ROWPROCESS")
    check(len(caps) == len(limits) == len(counts) == len(rows) > 0, "request count")
    check(sum(map(int, counts)) == len(commands) == len(native) == len(clocks)//5
          and len(clocks) % 5 == 0, "native count")
    cursor = 0
    for row, cap, limit, count in zip(rows, caps, limits, counts):
        n = row["prompt_tokens"]
        room = 1048576 - reserve - n
        wire = [None if s == b"None" else int(s) for s in cap.split()]
        print("coding budgets", wire, limit, count, flush=True)
        check(len(wire) == 2 and all(v is None or v == 0 or v >= min(room, 262144+131072) for v in wire)
              and list(map(int, limit.split())) == [n, 1, room, 262144, 131072],
              "client or server output cap")
        check(int(count) > 0 and commands[cursor] == f"GEN {room} {n}".encode(), "initial GEN")
        passes = []
        for j in range(int(count)):
            cmd, maximum, prompt = commands[cursor].split()
            m = re.match(rb"(\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in (\d+) ms .*?, "
                         rb"(\d+) generated in (\d+) ms .*?, drafts accepted (\d+) of (\d+),", native[cursor])
            check(m and cmd == b"GEN", "native pass")
            size, reused, read, fresh, pp, generated, tg, hits, offers = map(int, m.groups(b"0"))
            check(size == int(prompt) == reused + (fresh or read) and read <= size-reused
                  and generated <= int(maximum) and hits <= offers, "native counters")
            if not j:
                check((size, reused, read) == (n, row["reused"], row["prompt_read"]), "first input")
            cpu = {}
            for k, phase in enumerate(("pp", "refill", "gap", "tg", "read_ns")):
                name, *values = clocks[5*cursor+k].split()
                check(name.decode() == phase and len(values) == (1 if k == 4 else 5)
                      and all(v.isdigit() for v in values), "process counters")
                cpu[phase] = list(map(int, values))
            delta = max(abs((cpu["pp"][0]+cpu["refill"][0])/1000-pp),
                        abs(cpu["tg"][0]/1000-tg))
            check(delta <= (10 if reserve == 0 else 1), "phase clocks")
            if delta > 1:
                print("coding clock difference ms", cursor, delta, flush=True)
            passes.append(dict(size=size, read=read, generated=generated, hits=hits, offers=offers,
                               pp=pp, tg=tg, cpu=cpu))
            cursor += 1
        for metric, field in (("engine_generated", "generated"), ("drafts_accepted", "hits"),
                              ("drafts_offered", "offers"), ("prompt_ms", "pp"), ("decode_ms", "tg")):
            error = abs(row[metric] - sum(p[field] for p in passes))
            check(error <= (len(passes) if metric.endswith("_ms") else 0), metric)
        row["passes"] = passes


TASKS = ("cancel-async-tasks", "log-summary-date-ranges", "regex-log")


def tail_session(data, rows, mode, check):
    reports = re.findall(rb"^ROWTAIL (.+)$", data, re.M)
    passes = [p for row in rows for p in row["passes"]]
    check(len(reports) == len(passes) > 0, "one tail record per GEN")
    for i, (report, p) in enumerate(zip(reports, passes)):
        arm, windows, active, size, hits, end, fill, clear = map(int, report.split())
        check(str(arm) == mode and arm in (0, 1) and end == 130048, "coding tail mode")
        delta = windows - (p["generated"] - p["hits"])
        check(windows >= 0 and (delta == 0 or (delta == 1 and p["hits"] > 0)), "coding tail windows")
        if not arm or windows <= 16:
            check(not any((active, size, hits, fill, clear)), "unexpected tail upload")
        elif p["size"] + p["generated"] + 8 <= end:
            check(active == windows - 16, "missing coding tail windows")
        if active:
            check(0 < active <= windows - 16 and 600*1677312 <= size <= 600*1939456
                  and hits >= 0 and fill > 0 and clear > 0, "coding tail release")
        else:
            check(not any((size, hits, fill, clear)), "unused tail transfer")
        print("coding tail", i, p["size"], p["generated"], p["tg"], report, flush=True)


def tasks(mode, check):
    check(mode in ("pilot", "session"), "coding plan")
    check(harbor.HOME.stat().st_mode & 0o077 == 0, "private Harbor directory")
    launcher = harbor.HOME/"venv/bin/harbor"
    check(launcher.stat().st_size == 322 and hashlib.sha256(launcher.read_bytes()).hexdigest() ==
          "4e8169fd1374929bfea76ea87d65d9058c845c9a6701472d9589a9f57da020a4", "Harbor launcher")
    manifest = json.loads((harbor.HERE/"terminal_tasks.json").read_text())
    selected = TASKS[:1] if mode == "pilot" else TASKS
    paths = [harbor.HOME/"tb/terminal-bench"/name for name in selected]
    for task in paths:
        harbor.verify_task(task, manifest[task.name])
    return paths


def run(mode, api, check, proc, pid, key, model, identity):
    rows, trials = [], []
    paths = tasks(mode, check)
    check(api.PORT == 18084 and not Path("api.sock").exists(), "relay configuration")
    with harbor.relay(["socat", "UNIX-LISTEN:api.sock,fork", "TCP4:127.0.0.1:18084"]), \
         harbor.relay(["podman", "unshare", "--rootless-netns", "socat",
                       "TCP4-LISTEN:18085,bind=10.0.2.100,reuseaddr,fork", "UNIX-CONNECT:api.sock"]):
        harbor.check_auth()
        for task in paths:
            first = len(rows)
            job = f"row-{identity}-{mode}-{task.name}"
            check(not (harbor.HOME/"jobs"/job).exists(), "existing Harbor job")
            cfg = tomllib.loads((task/"task.toml").read_text())
            seconds = sum(cfg[s][k] for s, k in (("environment", "build_timeout_sec"),
                          ("agent", "timeout_sec"), ("verifier", "timeout_sec"))) + 1200
            end = time.monotonic() + seconds
            cmd = harbor.command(task, job)
            cmd[0] = harbor.HOME/"venv/bin/harbor"
            check("openai/"+model in cmd, "Pi model mismatch")
            with Path(job+".log").open("xb") as log:
                h = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, env=dict(os.environ, OPENAI_API_KEY=key))
                try:
                    while h.poll() is None:
                        collect(api.metrics(key), rows, check)
                        check(proc.poll() is None and time.monotonic() < end and log.tell() < 64<<20,
                              "Harbor bounds")
                        time.sleep(3)
                finally:
                    if h.poll() is None:
                        h.wait(timeout=max(1,end-time.monotonic()))
            snap = api.metrics(key)
            collect(snap, rows, check)
            result, = (harbor.HOME/"jobs"/job).glob("*/result.json")
            info = json.loads(result.read_text())
            trajectory = result.parent/"agent/trajectory.json"
            calls = None
            if trajectory.is_file():
                check(trajectory.stat().st_size < 64<<20, "trajectory size")
                steps = json.loads(trajectory.read_text())["steps"]
                calls = sum(len(step.get("tool_calls") or []) for step in steps)
            error = (info.get("exception_info") or {}).get("exception_type")
            reward = (info.get("verifier_result") or {}).get("rewards")
            trial = dict(task=task.name, first=first, end=len(rows), reward=reward, exception=error, calls=calls,
                         seconds=(dt.datetime.fromisoformat(info["finished_at"])-
                                  dt.datetime.fromisoformat(info["started_at"])).total_seconds())
            print("trial", trial, flush=True)
            check(info.get("agent_execution") is not None, "Harbor setup failed before agent execution")
            check(h.returncode == 0 and snap["live"]["state"] == "idle" and
                  list(api.cpu_seconds(proc)) == [pid] and len(rows) > first, "worker continuity")
            check(info["task_name"] == task.name and error in (None, "AgentTimeoutError")
                  and reward is not None, "infrastructure failure")
            for k in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms",
                      "drafts_accepted", "drafts_offered"):
                check(abs(snap["totals"][k]-sum(r[k] for r in rows)) < 0.01, k)
            trials.append(trial)
    return rows, trials


def report(data, rows, trials, check, *, reserve=8):
    reconcile(data, rows, check, reserve=reserve)
    check(any(r["reused"] for r in rows), "no prompt reuse")
    outcomes = []
    for trial in trials:
        value = trial["reward"].get("reward")
        check(value in (0, 1), "Terminal-Bench reward")
        outcomes.append((trial["task"], value, trial["exception"]))
    print("coding outcomes", outcomes, "solved",
          sum(value == 1 and error is None for _, value, error in outcomes), len(trials), flush=True)
    for trial in trials + [dict(task="combined", first=0, end=len(rows))]:
        group = rows[trial["first"]:trial["end"]]
        passes = [p for r in group for p in r["passes"]]
        totals = {k: sum(r[k] for r in group) for k in
                  ("prompt_tokens", "reused", "prompt_read", "engine_generated", "output_tokens",
                   "prompt_ms", "decode_ms", "drafts_accepted", "drafts_offered")}
        totals["native_read"] = sum(p["read"] for p in passes)
        totals["cpu_us"] = {k: sum(sum(p["cpu"][k][1:3]) for p in passes)
                            for k in ("pp", "refill", "gap", "tg")}
        # Cache hits change the length distribution. Keep the number of
        # passes and their actual CPU/wall cost by newly read suffix length.
        for lower, upper in ((0,64),(65,511),(512,1024),(1025,2048),(2049,1048576)):
            band = [p for p in passes if lower <= p["read"] <= upper]
            if band:
                def micros(start, stop):
                    return sum(sum(p["cpu"][k][start:stop]) for p in band for k in ("pp","refill"))
                print("suffix",trial["task"],lower,upper,len(band),sum(p["read"] for p in band),
                      micros(0,1),micros(1,3),flush=True)
        print("coding", trial["task"], len(group), len(passes), json.dumps(totals), flush=True)
