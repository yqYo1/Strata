"""Unbound short ordinary prefill and independent decode control. See docs/QWEN4_ARC.md."""
import argparse
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from compare import PROFILE, benchmark_path, check_inputs, inspect, placement_profile
from screen import PYTHON, SYCL, digest, git, require, run


BODIES = (
    "d2e22cc417788bd637775ec2085ef0d7a24d186d4756c6417c9256e2a0d763e9",
    "b77aeb1890f3fbcaa633c40a0e9865790281860ae42c55ca49532cea80428496",
    "17501044add037fac1bedc0503161506725643744da50cc5e809fab24b32c77f",
    "d2e22cc417788bd637775ec2085ef0d7a24d186d4756c6417c9256e2a0d763e9",
    "c35fb634f9571e7490c0798e368611e6fa856ea5d928201665f695718dbbbb6f",
)
FRESH = (581, 1739, 3105, 581)
TOKENS = 1026


def numbers(pattern, text):
    return [tuple(map(int, fields)) for fields in re.findall(pattern, text)]


def placement(log, rows):
    plans = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                       r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", log)
    require(len(plans) == 5, plans)
    for i, (plan, row) in enumerate(zip(plans, rows)):
        n = row["read_tokens"] - 1
        geometry = ("ordinary", "0", str(n)) if i < 4 else ("layer", str(n), "2048")
        require(plan[:6] == ("1", "0", str(n), *geometry), plan)
        require(0 < int(plan[6]) <= 2244 - 128 and int(plan[7]) > 0 and plan[8] == plan[6], plan)
    require(plans[0] == plans[3], "repeated request layout")
    return plans


def short_prefill(log, mode, trace):
    totals = numbers(r"short prefill totals: mode=(\d+) layers=(\d+) experts=(\d+) rows=(\d+) "
                     r"weights=(\d+) d2h=(\d+) h2d=(\d+)", log)
    require(len(totals) == (4 if mode else 0), ("route", totals))
    for flag, layers, count, n, size, d2h, h2d in totals:
        require(flag == mode and layers == 40 and 0 < count <= 40 * 256 and count <= n <= 8 * count and
                count * 1769472 <= size <= count * 3342336 and
                d2h == n * 2048 * (6 if mode == 2 else 2 if mode >= 3 else 0) and
                h2d == n * 2048 * (4 if mode >= 3 else 0), ("invalid counts", totals))
    detail = r"short prefill: mode=(\d+) layer=(\d+) experts=(\d+) rows=(\d+) total=(\d+) bytes=(\d+)"
    checks = re.findall(r"short prefill check: rows=(\d+) l2=([\deE+.-]+) peak=([\deE+.-]+)", log)
    events = numbers(detail, log)
    require([int(x[0]) for x in checks] == ([x[3] for x in events] if mode == 2 else []), "checked rows")
    require(all(0 <= float(x[1]) <= .002 and 0 <= float(x[2]) <= .006 for x in checks), "parity")
    calls = re.findall(r"short prefill calls: uploads=(\d+) deferred=(\d+) "
                       r"input_submit_ms=([\d.]+) input_wait_ms=([\d.]+) join_ms=([\d.]+) "
                       r"upload_submit_ms=([\d.]+) upload_wait_ms=([\d.]+) drain_ms=([\d.]+)\b", log)
    require(len(calls) == log.count("short prefill calls:"), "incomplete phase timing")
    if trace and mode:
        require(len(calls) == 4, "phase count")
        segments = log.split("strata short prefill totals:")
        require(len(segments) == 5 and not numbers(detail, segments[-1]), "control routed to CPU")
        for tokens, segment, total, call in zip(FRESH, segments, totals, calls):
            layer = numbers(detail, segment)
            order = [x[1] for x in layer]
            require(order and order == sorted(set(order)) and 0 <= min(order) <= max(order) < 40, order)
            require(all(1 <= count <= 256 and count <= n <= 8 * count and
                        count * 1769472 <= size <= count * 3342336
                        for _, _, count, n, _, size in layer), "layer group sizes")
            require(all(x[0] == mode and x[4] == (tokens - 1) * 8 for x in layer), "batch rows")
            require(tuple(sum(x[i] for x in layer) for i in (2, 3, 5)) == total[2:5], "batch totals")
            require(int(call[0]) == (len(layer) if mode >= 3 else 0) and
                    int(call[1]) == (len(layer) if mode == 4 else 0) and
                    all(math.isfinite(float(v)) and float(v) >= 0 for v in call[2:]), call)
            used = (mode >= 2, mode >= 2, mode >= 2, mode >= 3, mode == 3, mode == 4)
            require(tuple(float(v) > 0 for v in call[2:]) == used, ("unexpected phase", call))
    else:
        require(not events and not calls and not checks, "unexpected observer")
    return [x[1:5] for x in totals], [x[1:] for x in events]


def windows(log, rows, trace):
    data = numbers(r"qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
                   r"accepted=(\d+) committed=(\d+)", log)
    if not trace:
        require(not data, "unexpected window observer")
        return []
    cursor = 0
    result = []
    for row in rows:
        produced = offered = accepted = 0
        start = cursor
        while produced < TOKENS:
            require(cursor < len(data), "missing window")
            p, generated, width, keep, commit = data[cursor]
            require(generated == produced and p == row["read_tokens"] - 1 + produced and
                    1 <= width <= min(8, TOKENS - produced) and 0 <= keep < width and
                    commit == keep + 1, data[cursor])
            produced += commit
            offered += width - 1
            accepted += keep
            cursor += 1
        require((accepted, offered) == (row["drafts_accepted"], row["drafts_offered"]), "draft counters")
        result.append(data[start:cursor])
    require(cursor == len(data), "extra windows")
    return result


def worker(root, revision, label, mode, trace):
    check_inputs("fixed")
    profile = placement_profile()
    folder = root / label
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", "fixed", folder,
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--profile", "calibrated",
           "--fast-prefill", "--layer-major", "--spec", "8", "--expert-cache", "1420",
           "--suffix-draft", "0", "--runs", "1", "--dflash2", "--draft-selector", "bf16", "--draft-conf", "0.6",
           "--fixed-short", "trace" if trace else "clean"]
    output = run(root, revision, label, cmd, 1200,
                 lambda pid: inspect(pid, "B", 40960, trace, profile, short=(mode, folder / "continuation.ids")),
                 PATH=benchmark_path(), PYTHONDONTWRITEBYTECODE="1", STRATA_COPY_ENGINE="0", STRATA_ESIMD_LV="2",
                 STRATA_DF2_RING_LOG="1", STRATA_QWEN4_LM_MAX_W="40960", STRATA_QWEN4_PREFILL_REPORT="1",
                 STRATA_QWEN4_DECODE_BUDGET="3", STRATA_Q4_PREFILL_CPU=str(mode))
    log = (folder / "server.log").read_text(errors="replace")
    for marker in ("5 pool workers on logical processors 1,2,3,4,5, the host thread on 0",
                   "expert cache 2244 slots", "prompt attention on the nvfp4 DPAS",
                   f"profile {profile}: 10240 ranked pairs", "pre-filled 2244 of 2244 slots from the profile",
                   "slot 0 verified", "Qwen4 serial decode budget 3"):
        require(marker in log, marker)
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", log)
    require(digest(profile) == PROFILE and len(free) == 1 and int(free[0]) >= 512, "placement admission")
    for marker in ("FATAL ", "backend failed", "SYCL exception", "the ring starts over", "OVERFLOW",
                   "asynchronous exception", "Exception caught", "prompt chunk 4096 ->",
                   "strata prefill timing:", "strata decode timing:", "short prefill parity"):
        require(marker not in log, marker)
    rows = [json.loads(s) for s in output.splitlines() if s.startswith('{"ok":')]
    require(tuple(x["request_sha256"] for x in rows) == BODIES, "wire bodies")
    require(tuple(x["read_tokens"] for x in rows[:4]) == FRESH and
            4097 < rows[4]["read_tokens"] <= 8192, "read counts")
    for x in rows:
        require(x["ok"] and x["finish_reason"] == "length" and x["generated_tokens"] == TOKENS and
                x["reused_tokens"] == 0 and x["read_tokens"] == x["prompt_tokens"] and
                0 < x["drafts_accepted"] <= x["drafts_offered"] and
                all(math.isfinite(x[k]) and x[k] > 0 for k in ("prompt_ms", "decode_ms", "ttft_s", "total_s")), x)
    hits = numbers(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", log)
    require(len(hits) == 5 and all(0 <= h <= n and n > 0 for h, n in hits), hits)
    layout = placement(log, rows)
    work = short_prefill(log, mode, trace)
    serial = windows(log, rows, trace)
    decode = [(x["drafts_accepted"], x["drafts_offered"], *pair) for x, pair in zip(rows, hits)]
    print(label, "free MiB", free[0], "slots", [x[6] for x in layout], "decode", decode, flush=True)
    return layout, work, serial, decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=("trace", "clean"))
    trace = parser.parse_args().run == "trace"
    revision = git("rev-parse", "HEAD")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-short-"))
    print(root, flush=True)
    common, signatures = None, {}
    for i, order in enumerate(("01234",) if trace else ("0134", "1403", "4310", "3041")):
        for arm in order:
            mode = int(arm)
            layout, work, serial, decode = worker(root, revision, f"{i}-{arm}", mode, trace)
            control = (layout, serial[-1:], decode[-1])
            if common is None:
                common = control
            require(common == control, "control or placement changed")
            # GPU-only and CPU arithmetic may diverge. An upload scheduling
            # change must preserve every decision in the same arithmetic group.
            checks = {"decode": (serial, decode)}
            if mode:
                checks["work"] = work
            for metric, value in checks.items():
                key = (metric, mode >= 3)
                require(signatures.setdefault(key, value) == value, (key, "changed workload"))
    print("all dispatch and workload checks passed", flush=True)


if __name__ == "__main__":
    main()
