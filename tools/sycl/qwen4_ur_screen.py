"""Temporary B fixed-continuation comparison of UR observers."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

repo = Path(__file__).resolve().parents[2]
state = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt"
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
            require(layers == ([] if mode else [b"UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION"]), layers)
            for setting in (b"STRATA_ESIMD_LV=2", b"STRATA_SYCL_PREFILL_SAME_QUEUE=1",
                            b"STRATA_PREFILL_MMQ=0", b"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1",
                            b"NEOReadDebugKeys=1", b"EnableDirectSubmission=0", b"STRATA_COPY_ENGINE=0",
                            b"STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0"):
                require(setting in env, setting)
            return True
        except OSError:
            continue
    return False


def run(i, mode):
    require(git("rev-parse", "HEAD") == revision, "changed revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "tools/sycl"], cwd=repo, check=True)
    require((state / "build-recipe").read_text().strip() == "55f7979173382f4b4f92d97fd8df73225d664392",
            "recipe mismatch")
    require((state / "src-diff.sha256").read_text().strip() ==
            "407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc", "source mismatch")
    require(exe.stat().st_size == 163011080 and hashlib.sha256(exe.read_bytes()).hexdigest() ==
            "84278e3273d13193ac6b75082d93b0878824350d5107dada4d36e2c07bb53970", "executable mismatch")
    name = f"{i}-fixed-{mode}"
    out = root / name
    cmd = [sys.executable, "-B", "tools/sycl/qwen4_arc_bench.py", "fixed", str(out),
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--mtp", "--fast-prefill",
           "--runs", "1", "--spec-min-p", "0.5", "--fixed-short", "clean"]
    env = dict(os.environ, STRATA_ESIMD_LV="2", STRATA_SCREEN_UR_OFF=str(mode),
               STRATA_QSA_SCREEN_FIXED_CACHE="1", STRATA_COPY_ENGINE="0")
    start = int(time.time())
    deadline = time.monotonic() + 900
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
    for marker in ("backend failed", "strata prefill timing:", "strata decode timing:", "strata trace: lent "):
        require(marker not in log, marker)
    faults = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                     text=True).lower()
    for marker in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
        require(marker not in faults, marker)
    rows = [json.loads(line) for line in receipt.read_text().splitlines() if line.startswith('{"ok":')]
    require([(x["read_tokens"], x["request_sha256"]) for x in rows] == expected, "input mismatch")
    require(all(x["prompt_ms"] > 0 and x["decode_ms"] > 0 and x["ttft_s"] > 0 for x in rows), "timings")
    require([(x["drafts_accepted"], x["drafts_offered"]) for x in rows] ==
            [(888, 911), (886, 907), (888, 907), (888, 907)], "draft mismatch")
    pp = sum(x["prompt_ms"] for x in rows[1:])
    tg = sum(x["decode_ms"] for x in rows)
    print("closed", name, pp, tg, flush=True)
    return pp, tg


revision = git("rev-parse", "HEAD")
root = Path(tempfile.mkdtemp(prefix="strata-q4-ur-layer-"))
print(root, flush=True)
pairs = []
for a, b in ((0, 1), (1, 0), (1, 0), (0, 1)):
    results = {mode: run(2 * len(pairs) + idx, mode) for idx, mode in enumerate((a, b))}
    pairs.append(results)
    if len(pairs) == 3 and all(sum(pair[1][k] >= pair[0][k] for pair in pairs) >= 2 for k in (0, 1)):
        print("cannot reach three wins on either phase", flush=True)
        break
