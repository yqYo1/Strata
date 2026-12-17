"""Serialized Qwen4/Arc DFlash2 component and service gates. Logs are temporary."""
from pathlib import Path
import argparse
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[3]
SYCL = REPO / "tools/sycl"
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel"
SHELL = SYCL / "qwen4_arc.sh"
sys.path.insert(0, str(SYCL))
from qwen4_dflash2_check import PYTHON, admit, digest, git, require  # noqa: E402


def processes():
    for f in Path("/proc").glob("[0-9]*/comm"):
        try:
            if f.read_text().strip() in ("strata", "q4_context_gate", "q4_tail_probe", "q4_dflash2_pari"):
                yield f.parent
        except OSError:
            continue


def live_native(parent, selector, mode=None):
    for p in processes():
        try:
            if (p / "exe").readlink() != STATE / "build/strata":
                continue
            pid = int(p.name)
            while pid > 1 and pid != parent:
                pid = int(Path(f"/proc/{pid}/status").read_text().split("PPid:")[1].split()[0])
            if pid != parent:
                continue
            env = (p / "environ").read_bytes().split(b"\0")
            for item in (b"UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION", b"STRATA_ESIMD_LV=2",
                         b"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1", b"EnableDirectSubmission=0",
                         b"NEOReadDebugKeys=1", b"STRATA_SYCL_PREFILL_SAME_QUEUE=1", b"STRATA_COPY_ENGINE=0",
                         b"STRATA_PREFILL_MMQ=0", b"STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0",
                         b"SYCL_CACHE_PERSISTENT=0", b"ZES_ENABLE_SYSMAN=0", b"STRATA_DF2_RING_LOG=1",
                         b"STRATA_DF2_RING_STATS=1", b"STRATA_DF2_TIMING=1"):
                require(item in env, item)
            if mode is not None:
                require(f"STRATA_QWEN4_DF2_PREFILL={mode}".encode() in env, "prompt panel settings")
            args = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
            for name, value in (("--draft", "dflash2"), ("--draft-conf", "0.6"), ("--spec", "8"),
                                ("--draft-cap", "8"), ("--draft-tap", "block-input"), ("--kv", "nvfp4"),
                                ("--draft-fallback", "none"), ("--suffix-draft", "0"), ("--ple-io", "ram"),
                                ("--prefill", "4096"), ("--max-context", "65536")):
                require(args.count(name) == 1 and args[args.index(name) + 1] == value, name)
            from qwen4_dflash2 import PACKS
            require("--mtp" not in args and "--mtp-draft-vocab" not in args and
                    Path(args[args.index("--draft-model") + 1]).name == PACKS[selector][0], "native drafter")
            return True
        except OSError:
            continue
    return False


def budget(root, session_limit):
    logs = data = 0
    for f in root.rglob("*"):
        try:
            info = f.stat()
        except FileNotFoundError:
            # strata_bench publishes the journal via os.replace. The next
            # scan and the final post-exit check count the published file.
            if f.name == "journal-state.tmp" and f.with_name("journal-state.json").is_file():
                continue
            raise
        if not stat.S_ISREG(info.st_mode):
            continue
        if f.parent == root / "session" and f.name != "session.json":
            data += info.st_size
        else:
            logs += info.st_size
    require(logs < 64 << 20 and data <= session_limit, ("output budget", logs, data))


def check_driver(kernel):
    # A CCS engine reset may be the only fault reported on worker exit.
    kernel = kernel.lower()
    for failure in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
        require(failure not in kernel, failure)
    for line in kernel.splitlines():
        if "xe 0000:05:00.0:" in line:
            fault = re.search(r"\b(?:engine|gt\d*|tile\d*|device|guc) reset\b|\bwedged\b|\*error\*", line)
            if fault:
                raise RuntimeError("Arc driver event: " + fault[0])


def check_journal(start):
    kernel = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                     text=True, timeout=20)
    check_driver(kernel)


def run(root, revision, label, cmd, seconds, selector=None, *, session_limit=1 << 30, **settings):
    require(git("rev-parse", "HEAD") == revision, "revision changed")
    require(not list(processes()), "another model process")
    git("diff", "--exit-code", "HEAD", "--", "bench/sycl/q4_dflash2", "tools/sycl")
    if label != "build":
        admit(STATE)
    switches = ("STRATA_", "SYCL_", "UR_", "ZE_", "ZES_", "NEO", "EnableDirectSubmission")
    inherited = [k for k in os.environ if k.startswith(switches)]
    require(not inherited, ("uncontrolled runtime setting", inherited))
    env = dict(os.environ, **settings)
    start = int(time.time())
    path = root / (label + ".log")
    print("begin", label, flush=True)
    deadline = time.monotonic() + seconds
    seen = False
    with path.open("x") as log:
        p = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            while p.poll() is None:
                if selector and not seen:
                    seen = selector(p.pid) if callable(selector) else live_native(p.pid, selector)
                require(time.monotonic() < deadline, "deadline")
                budget(root, session_limit)
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=10)
            if label not in ("build", "prepare"):
                check_journal(start)
    budget(root, session_limit)
    require(not list(processes()), "native process remains")
    require(git("rev-parse", "HEAD") == revision, "changed source")
    require(p.returncode == 0 and (not selector or seen), (label, p.returncode, seen))
    print("closed", label, flush=True)
    return path.read_text(errors="replace")


def mask_trace(root, revision):
    mask = run(root, revision, "mask", [SHELL, "check-draft", "mask"], 180)
    require(mask.count("balanced prefill PASS 9 chunks") == 1, "prefill window boundaries")
    require("prefill taps PASS" in mask and "decode attention PASS masks=28" in mask and
            mask.count("mask pos=") == 28, "mask trace")
    require(mask.count("decode mixed PASS runs=53 masks=256") == 1, "mixed decode trace")
    # 53 mixed decode launches, 25 tap copies, 56 causal attention calls plus four controls, two kernels per call.
    launches = [line for line in mask.splitlines() if "<--- urEnqueueKernelLaunch" in line]
    require(len(launches) >= 198 and all("UR_RESULT_SUCCESS" in line for line in launches),
            ("kernel submission trace", len(launches)))
    for text in ("UR_RESULT_ERROR", "parity failed", "SYCL exception"):
        require(text not in mask, text)
    print("verified mask submissions", len(launches), flush=True)


def components(root, revision):
    def test(name, timeout):
        return run(root, revision, name, [SHELL, "check-draft", name], timeout)

    mask_trace(root, revision)
    test("prepare", 2700)
    outputs = []
    for kind in ("bf16", "q4"):
        log = test(kind, 450)
        for marker in ("head type=8 soa=1 rows=248320", "repacked_bytes=540344320",
                       f"decode graph PASS selector={kind} payloads=8 widths=7 vocab=248320",
                       "ring PASS rewind=59 swapped=2035 cold=2035"):
            require(marker in log, marker)
        data = [line.split()[1:] for line in log.splitlines() if line.startswith("selector input=")]
        require(len(data) == 14 and all(len(row) == 8 for row in data), "selector observations")
        outputs.append(data)
    count = agreement = 0
    drift = 0.
    for a, b in zip(*outputs):
        require(a[0] == b[0], "changed selector input")
        for x, y in zip(a[1:], b[1:]):
            left, p = x.split("/")
            right, q = y.split("/")
            if float(p) > 0:
                count += 1
                agreement += left == right
                drift = max(drift, abs(float(p) - float(q)))
    require(count == 77, "active selector decisions")
    print("selector agreement", agreement, count, "max confidence delta", drift, flush=True)


def service(root, revision, case, kind, mode=None, *, qsa_mask=None):
    from compare import benchmark_path
    label = f"{kind}-{case}"
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py",
           "chunk" if case in ("ordinary", "layer") else case, root / label, "--model", "unbound",
           "--fast-prefill", "--kv", "nvfp4", "--engram", "ram", "--dflash2", "--draft-selector", kind,
           "--draft-conf", "0.6", "--spec", "8", "--runs", "1"]
    cmd.append("--no-layer-major" if case == "ordinary" else "--layer-major")
    extra = {} if mode is None else {"STRATA_QWEN4_DF2_PREFILL": str(mode)}
    if qsa_mask is not None:
        require(case == "layer" and kind == "q4" and mode is None and qsa_mask in (1, 2, 3, 4, 5),
                "short QSA audit scope")
        extra.update(STRATA_QWEN4_PREFILL_QSA=str(qsa_mask), STRATA_QWEN4_QSA_REPORT="1",
                     STRATA_QWEN4_QSA_CHECK="1")
    log = run(root, revision, label, cmd, 1200, lambda pid: live_native(pid, kind, mode),
              PATH=benchmark_path(), STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0",
              STRATA_DF2_RING_LOG="1", STRATA_DF2_RING_STATS="1", STRATA_DF2_TIMING="1", **extra)
    server = (root / label / "server.log").read_text(errors="replace")
    if mode is not None:
        require(re.findall(r"Qwen4 DFlash2 prompt mode (\d+)", server) == [str(mode)], "panel dispatch")
    rows = [json.loads(s) for s in log.splitlines() if s.startswith('{"ok":')]
    require(len(rows) == (3 if case == "save" else 1), "request count")
    require(all(r["drafts_offered"] > 0 and r["drafts_accepted"] > 0 and r["ok"] and not r["truncated"]
                for r in rows), "draft verification")
    for msg in ("(res_put)", "backend failed", "FATAL ", "the ring starts over", "SYCL exception", "mtp: draft layer loaded",
                "UR_RESULT_ERROR", "Exception caught", "device lost", "draft queue failed"):
        require(msg not in server, msg)
    stats = re.findall(r"dflash2 ring: request (\d+) resume (\d+) of (\d+): .*?rebuilt (\d+) rows \(missing (\d+)\)", server)
    require(len(stats) == len(rows), ("ring request count", stats))
    for (_, resume, total, _, _), r in zip(stats, rows):
        require(int(resume) == r["reused_tokens"] and int(total) == r["prompt_tokens"], "resume count")
    if case in ("ordinary", "layer"):
        require(("strata trace: qwen4 layer-major: n=" in server) == (case == "layer"), "prefill route")
        require("prompt attention on the nvfp4 DPAS" in server, "target KV route")
        updates = re.findall(r"DFlash2: prompt context update, (\d+) rows at (\d+),", server)
        require(updates and int(updates[0][1]) == rows[0]["prompt_tokens"] - 2047, "tap start")
        end = int(updates[0][1])
        for n, pos in updates:
            require(int(pos) == end and int(n) > 0, "tap gap")
            end += int(n)
        require(end == rows[0]["prompt_tokens"] - 1, "tap end")
    else:
        require("strata serve: session restored " in server, "RESTORE not observed")
        if case == "save":
            require("strata serve: session saved " in server and int(stats[-1][4]) == 0 and
                    int(stats[-1][3]) > 0 and "swapped in" in server, "warm lineage")
        else:
            require(int(stats[-1][4]) > 0 and not int(stats[-1][3]), "cold lineage")
    print(label, stats, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "qualify", "handoff", "mask"))
    action = parser.parse_args().action
    revision = git("rev-parse", "HEAD")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require(git("hash-object", __file__) == git("rev-parse", "HEAD:bench/sycl/q4_dflash2/screen.py"), "screen")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-dflash2-" + action + "-"))
    print(root, flush=True)
    if action == "build":
        require(not STATE.exists(), "generation exists")
        run(root, revision, "build", [SHELL, "build"], 3900)
        return
    if action == "mask":
        mask_trace(root, revision)
        return
    if action == "handoff":
        evidence = []
        for mode in (0, 127):
            folder = root / str(mode)
            folder.mkdir(mode=0o700)
            evidence.append(check_service(folder, revision, mode))
        require(evidence[0] == evidence[1], "changed service or restore traffic")
        print("Qwen4 panel service handoff PASS")
        return
    components(root, revision)
    check_service(root, revision, None)


def check_service(root, revision, mode):
    workload = set()
    rows = []
    for kind in ("bf16", "q4"):
        ordinary = service(root, revision, "ordinary", kind, mode)
        layer = service(root, revision, "layer", kind, mode)
        rows.extend(ordinary + layer)
        require(ordinary[0]["prompt_tokens"] == layer[0]["prompt_tokens"] == 4889, "chunk input")
        workload.update(r["request_sha256"] for r in (ordinary[0], layer[0]))
        require(len(workload) == 1 and None not in workload, "unmatched tap workload")
    warm = service(root, revision, "save", "q4", mode)
    cold = service(root, revision, "restore", "q4", mode)
    require(warm[-1]["reused_tokens"] == cold[-1]["reused_tokens"], "different restored target prefix")
    print("Qwen4 draft service checks passed", flush=True)
    return [[row[key] for key in ("request_sha256", "prompt_tokens", "reused_tokens", "read_tokens")]
            for row in rows + warm + cold]


if __name__ == "__main__":
    main()
