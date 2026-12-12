"""Compare prefill-only CPU work with reordered and original Qwen4 GPU work."""
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

repo = Path(__file__).resolve().parents[2]
state = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-tiny-cpu"
exe = state / "build/strata"
expected = [
    (581, "d2e22cc417788bd637775ec2085ef0d7a24d186d4756c6417c9256e2a0d763e9"),
    (1739, "b77aeb1890f3fbcaa633c40a0e9865790281860ae42c55ca49532cea80428496"),
    (3105, "17501044add037fac1bedc0503161506725643744da50cc5e809fab24b32c77f"),
]
expected.append(expected[0])


def git(*args):
    return subprocess.check_output(["git", *args], cwd=repo).strip()


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def check_native_env(owner, mode):
    for f in Path("/proc").glob("[0-9]*/comm"):
        try:
            if f.read_text().strip() != "strata" or (f.parent / "exe").readlink() != exe:
                continue
            pid = int(f.parent.name)
            while pid > 1 and pid != owner:
                pid = int(Path(f"/proc/{pid}/status").read_text().split("PPid:")[1].split()[0])
            if pid != owner:
                continue
            env = (f.parent / "environ").read_bytes().split(b"\0")
            layers = [v for v in env if v.startswith(b"UR_ENABLE_LAYERS=")]
            require(layers == [b"UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION"], layers)
            for setting in (f"STRATA_Q4_PREFILL_CPU={mode}".encode(), b"STRATA_ESIMD_LV=2", b"STRATA_SYCL_PREFILL_SAME_QUEUE=1",
                            b"STRATA_PREFILL_MMQ=0", b"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1",
                            b"NEOReadDebugKeys=1", b"EnableDirectSubmission=0", b"STRATA_COPY_ENGINE=0",
                            b"STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0"):
                require(setting in env, setting)
            return True
        except OSError:
            continue
    return False


def run(i, mode, trace=False):
    require(git("rev-parse", "HEAD") == revision, "changed revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "tools/sycl"], cwd=repo, check=True)
    require((state / "build-recipe").read_bytes().strip() ==
            git("rev-parse", "HEAD:tools/sycl/qwen4_arc.sh"), "recipe mismatch")
    require((state / "build-source").read_text().strip() == "3c18849d1ec6a9d737c05a691b0f339f502da6e5", "source")
    record = json.loads(git("show", "HEAD:tools/sycl/qwen4_cpu_screen.json"))
    subprocess.run(["git", "diff", "--exit-code", record["build"], "HEAD", "--", "tools/sycl",
                    ":(exclude)tools/sycl/qwen4_cpu_screen.json"], cwd=repo, check=True)
    require((state / "src-diff.sha256").read_text().strip() == record["source_diff"], "source diff mismatch")
    require(exe.stat().st_size == record["size"] and
            hashlib.sha256(exe.read_bytes()).hexdigest() == record["sha256"], "executable mismatch")
    name = f"{i}-fixed-{mode}"
    out = root / name
    cmd = [sys.executable, "-B", "tools/sycl/qwen4_arc_bench.py", "fixed", str(out),
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--mtp", "--fast-prefill",
           "--runs", "1", "--spec-min-p", "0.5", "--fixed-short", "trace" if trace else "clean"]
    env = dict(os.environ, STRATA_ESIMD_LV="2", STRATA_Q4_PREFILL_CPU=str(mode),
               STRATA_QSA_SCREEN_FIXED_CACHE="1", STRATA_COPY_ENGINE="0")
    start = int(time.time())
    deadline = time.monotonic() + 1200
    seen = False
    receipt = root / (name + ".jsonl")
    with receipt.open("x") as output:
        proc = subprocess.Popen(cmd, stdout=output, env=env, cwd=repo, start_new_session=True)
        try:
            while proc.poll() is None:
                if not seen and check_native_env(proc.pid, mode):
                    seen = True
                    print("native checked", name, flush=True)
                require(time.monotonic() < deadline and sum(f.stat().st_size for f in root.rglob("*")
                                                            if f.is_file()) < 67108864, "budget")
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
    require(proc.returncode == 0 and seen, (name, proc.returncode, seen))
    log = (out / "server.log").read_text()
    for marker in ("--expert-cache 1420 ", "--spec-min-p 0.5 ", "--suffix-draft 0",
                   "prompt attention on the nvfp4 DPAS"):
        require(marker in log, marker)
    for marker in ("backend failed", "strata prefill timing:", "strata decode timing:", "short prefill parity"):
        require(marker not in log, marker)
    faults = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                     text=True).lower()
    for marker in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
        require(marker not in faults, marker)
    rows = [json.loads(line) for line in receipt.read_text().splitlines() if line.startswith('{"ok":')]
    require([(x["read_tokens"], x["request_sha256"]) for x in rows] == expected, "input mismatch")
    require(all(x["prompt_ms"] > 0 and x["decode_ms"] > 0 and x["ttft_s"] > 0 for x in rows), "timings")
    require(all(x["ok"] and x["generated_tokens"] == 1026 and not x["reused_tokens"] for x in rows), rows)
    require("5 pool workers on logical processors 1,2,3,4,5, the host thread on 0" in log, "host placement")
    require("expert cache 2244 slots" in log, "cache")
    if mode != 3:
        require([(x["drafts_accepted"], x["drafts_offered"]) for x in rows] ==
                [(888, 911), (886, 907), (888, 907), (888, 907)], "draft mismatch")
    else:
        require(all(x["drafts_accepted"] / x["drafts_offered"] >= 0.93 for x in rows), "draft drop")
    totals = [tuple(map(int, m)) for m in re.findall(
        r"short prefill totals: mode=(\d+) layers=(\d+) experts=(\d+) rows=(\d+) weights=(\d+) d2h=(\d+) h2d=(\d+)", log)]
    require(len(totals) == (4 if mode else 0), ("route", totals))
    for flag, depth, count, n, size, d2h, h2d in totals:
        require(flag == mode and depth == 40 and 0 < count <= 40 * 256 and count <= n <= 8 * count and
                count * 1769472 <= size <= count * 3342336 and
                d2h == n * 2048 * (6 if mode == 2 else 2 if mode == 3 else 0) and
                h2d == n * 2048 * (4 if mode == 3 else 0), ("invalid counts", totals))
    require(("strata trace: lent " in log) == trace, "trace")
    if trace:
        lent = re.findall(r"strata trace: lent (\d+) slots for (\d+) tokens", log)
        back = re.findall(r"strata trace: refilled (\d+) slots", log)
        require([x for x,y in lent] == back == ["178", "310", "510", "178"], ("refill", lent, back))
        details = [tuple(map(int, m)) for m in re.findall(
            r"short prefill: mode=(\d+) layer=(\d+) experts=(\d+) rows=(\d+) total=(\d+) bytes=(\d+)", log)]
        require(sum(1 for m in details if m[0] == mode) == len(details), "mode")
        batches = log.split("strata short prefill totals:")[:-1]
        require(len(batches) == 4, "summary count")
        for t, b, total in zip((580, 1738, 3104, 580), batches, totals):
            events = [tuple(map(int, m)) for m in re.findall(
                r"short prefill: mode=(\d+) layer=(\d+) experts=(\d+) rows=(\d+) total=(\d+) bytes=(\d+)", b)]
            order = [x[1] for x in events]
            require(order == sorted(set(order)) and min(order) >= 0 and max(order) < 40, "layer order")
            require(all(x[0] == mode and x[4] == t * 8 for x in events), "batch rows")
            require(tuple(sum(x[i] for x in events) for i in (2, 3, 5)) == total[2:5], "batch totals")
        checks = re.findall(r"short prefill check: rows=(\d+) l2=([\deE+.-]+) peak=([\deE+.-]+)", log)
        require([int(x[0]) for x in checks] == ([x[3] for x in details] if mode == 2 else []), "checked rows")
        require(all(float(x[1]) <= 0.002 and float(x[2]) <= 0.006 for x in checks), "parity")
    pp = sum(x["prompt_ms"] for x in rows[1:])
    tg = sum(x["decode_ms"] for x in rows)
    print("closed", name, pp, tg, flush=True)
    return pp, tg


revision = git("rev-parse", "HEAD")
root = Path(tempfile.mkdtemp(prefix="strata-q4-tiny-cpu-model-"))
print(root, flush=True)
run("a", 2, trace=True)
run("b", 3, trace=True)
trials = []
for order in ((0, 1, 3), (3, 1, 0), (1, 0, 3), (3, 0, 1)):
    row = {flag: run(f"{3 * len(trials) + i:02d}", flag) for i, flag in enumerate(order)}
    trials.append(row)
    if len(trials) >= 2 and all(r[3][0] > 1.10 * min(r[0][0], r[1][0]) for r in trials):
        print("CPU slower than faster GPU by over 10% each time")
        break
    if len(trials) == 3 and any(sum(r[3][0] >= r[ref][0] for r in trials) >= 2 for ref in (0, 1)):
        print("CPU cannot reach three wins over each GPU arm")
        break
