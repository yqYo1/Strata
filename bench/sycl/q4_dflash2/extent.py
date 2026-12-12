"""Exercise the final physical Qwen4 cells via a test-only native worker."""
from pathlib import Path
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run

# One process per extent, including the file replay and normal generation.
LIMITS = {8192: 1200, 32768: 1500, 262144: 5400, 1048576: 21600}
MAX_SNAPSHOT = 14 << 30


def corpus(count):
    # Only ordinary vocabulary IDs. No tokenizer or model-specific stop tokens.
    import hashlib
    state = 1729
    tokens = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & 0xffffffff
        tokens.append(str(300 + ((state >> 12) & 4095)))
    print("tokens", count, hashlib.sha256(",".join(tokens).encode()).hexdigest(), flush=True)
    return tokens


def verify_worker(proc, size, streamed):
    p = Path("/proc") / str(proc.pid)
    require((p / "exe").readlink() == STATE / "build/q4_context_gate", "unexpected native fixture")
    args = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
    require("--serve" in args and "--mtp" not in args and "--kv-grow" not in args, "worker mode")
    for flag, value in (("--draft", "dflash2"), ("--draft-tap", "block-input"), ("--spec", "8"),
                        ("--draft-cap", "8"), ("--draft-conf", "0.6"), ("--draft-fallback", "none"),
                        ("--kv", "nvfp4"), ("--ple-io", "ram"), ("--max-context", str(size)),
                        ("--suffix-draft", "0"), ("--prompt-cache", "2"), ("--conversation-cache-mib", "0"),
                        ("--prefill", "2048" if streamed else "4096")):
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, flag)
    if streamed:
        require(args.count("--kv-resident") == 1 and args[args.index("--kv-resident") + 1] == "20480",
                "KV budget")
    env = set((p / "environ").read_bytes().split(b"\0"))
    for item in (b"UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION", b"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1",
                 b"EnableDirectSubmission=0", b"NEOReadDebugKeys=1", b"STRATA_SYCL_PREFILL_SAME_QUEUE=1",
                 b"STRATA_COPY_ENGINE=0", b"STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0", b"STRATA_ESIMD_LV=2",
                 b"STRATA_QWEN4_LAYER_MAJOR=1", b"STRATA_STATE_HASH=1", b"STRATA_DF2_RING_LOG=1",
                 b"STRATA_PREFILL_MMQ=0", b"SYCL_CACHE_PERSISTENT=0", b"ZES_ENABLE_SYSMAN=0"):
        require(item in env, item)
    if size > 262144:
        require(b"STRATA_ROPE_TABLE=1" in env, "1M RoPE table")


def exercise(proc, native, size, root):
    streamed = size in (32768, 1048576)

    def read_until(label):
        tokens, resume, reused = [], [], []
        for _ in range(65536):
            raw = proc.stdout.readline(8193)
            require(raw and len(raw) <= 8192 and raw.endswith("\n"), "short or oversized native line")
            line = raw.strip().split()
            if not line:
                continue
            if line[0] == label:
                print(" ".join(line), flush=True)
                return line, tokens, resume, reused
            require(line[0] not in ("ERR", "SERR", "DONE", "FILLED", "SAVED", "RESTORED"), line)
            if line[0] == "T":
                tokens.append(int(line[1]))
            if line[0] == "RESUME":
                resume.append(int(line[1]))
            if line[0] == "REUSED":
                reused.append(int(line[1]))
        raise RuntimeError("native protocol budget")

    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def snapshot_fields(expected):
        records = re.findall(r"strata serve: STATE_HASH L=(\d+) (.*)", native.read_text(errors="replace"))
        require(records and int(records[-1][0]) == expected, "state extent")
        record = dict(item.split("=") for item in records[-1][1].split())
        # Unused page tails and the pooled spare row are outside the committed prefix.
        return tuple(record[k] for k in ("gdn", "ple", "tail", "pooled", "kv", "ple_prev"))

    ready, *_ = read_until("READY")
    require(int(ready[1]) == size, "configured context")
    verify_worker(proc, size, streamed)
    boot = native.read_text(errors="replace")
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", boot)
    require(free and int(free[-1]) >= (320 if size > 262144 else 512), "VRAM margin")
    require("DFlash2 drafter on" in boot and "selector codebooks: Q4_0 rows" in boot and
            "248320-token draft head" in boot and "PLE table locked in RAM" in boot, "startup")
    streams = re.findall(r"KV streaming: (\d+) of (\d+) cells per QSA layer in VRAM", boot)
    require(streams == ([("20480", str(size))] if streamed else []), ("KV placement", streams))
    ids = corpus(size)
    cut = size - 17

    def generate(n, count, reused):
        send(f"GEN {count} " + ",".join(ids[:n]))
        reply, tokens, resume, reuse = read_until("DONE")
        require(reply[5] in ("length", "stop") and 1 <= int(reply[1]) == len(tokens) <= count and
                all(0 <= token < 248320 for token in tokens) and int(reply[2]) == n and
                int(reply[8]) == reused and int(reply[14]) == n - reused and
                resume == reuse == [reused], "normal generation")
        return tokens, int(reply[7])

    # Ordinary requests still reserve eight positions. Refusal alone never passes the test.
    send("GEN 1 " + ",".join(ids))
    refused, tokens, _, _ = read_until("ERR")
    require(not tokens and "exceeds the context" in " ".join(refused), "normal admission")
    first, _ = generate(cut, 1, 0)
    snapshot_fields(cut)
    ids[cut] = str(first[0])
    path = root / "session/tail.bin"
    send(f"SAVE {path}")
    saved, *_ = read_until("SAVED")
    require(int(saved[1]) == cut and 0 < path.stat().st_size == int(saved[2]) <= MAX_SNAPSHOT, "session file")
    sha = digest(path)
    print("saved sha256", sha, flush=True)

    def restore():
        require(path.stat().st_size == int(saved[2]) and digest(path) == sha, "snapshot changed")
        send(f"RESTORE {path}")
        restored, *_ = read_until("RESTORED")
        require(restored[1:3] == saved[1:3], "session state")

    def tail():
        old, result = cut, []
        for count in (size - 8, size - 1, size):
            send("FILL " + ",".join(ids[:count]))
            reply, tokens, resume, reuse = read_until("FILLED")
            require(not tokens and resume == reuse == [old] and
                    list(map(int, reply[1:])) == [count, old, count - old], "physical fill")
            result.append(snapshot_fields(count))
            old = count
        print("state fingerprints", result, flush=True)
        return result

    live = tail()
    restore()
    require(tail() == live, "changed GDN, PLE, index or KV state after replay")
    restore()
    result, offered = generate(cut + 1, 8, cut)
    require(len(result) >= 2 and offered > 0, "missing draft window at boundary")
    proc.stdin.close()
    require(proc.wait(timeout=90) == 0, "worker exit")
    log = native.read_text(errors="replace")
    require("prompt attention on the nvfp4 DPAS" in log, "KV dispatch")
    require(log.count("strata serve: STATE_HASH L=") == 8 and
            log.count("strata serve: session restored ") == 2, "incomplete state evidence")
    for error in ("OVERFLOW", "the ring starts over", "SYCL exception", "device lost", "FATAL ", "backend failed"):
        require(error not in log, error)
    if streamed:
        counts = re.findall(r"KV streaming: [\d.]+% of (\d+) block reads hit VRAM", log)
        require(counts and sum(map(int, counts)) > 0, "host KV counters")
    print("physical extent PASS", size, "VRAM MiB", free[-1], flush=True)


def worker(size, root):
    admit(STATE)
    streamed = size in (32768, 1048576)
    args = [SHELL, "serve", "--model", "unbound", "--kv", "nvfp4", "--context", str(size),
            "--engram", "ram", "--prefill-chunk", "2048" if streamed else "4096",
            "--profile", "calibrated", "--layer-major", "--suffix-draft", "0",
            "--dflash2", "--draft-selector", "q4", "--draft-conf", "0.6", "--spec", "8", "--check-context"]
    if streamed:
        args.extend(["--kv-resident", "20480"])
    native = root / "native.log"
    (root / "session").mkdir(mode=0o700)
    with native.open("x") as log:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            exercise(proc, native, size, root)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("extent", type=int, choices=tuple(LIMITS))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require(git("hash-object", __file__) == git("rev-parse", "HEAD:bench/sycl/q4_dflash2/extent.py"), "fixture")
    if opt.worker:
        return worker(opt.extent, opt.worker)
    revision = git("rev-parse", "HEAD")
    require(shutil.disk_usage(STATE.parent).free > 24 << 30, "disk budget")
    root = Path(tempfile.mkdtemp(prefix=f"q4-context-{opt.extent}-", dir=STATE.parent))
    print(root, flush=True)
    log = run(root, revision, "context", [sys.executable, "-B", __file__, str(opt.extent), "--worker", root],
              LIMITS[opt.extent], session_limit=MAX_SNAPSHOT, STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0")
    require(f"physical extent PASS {opt.extent} " in log, "extent evidence")
    print(log, end="")


if __name__ == "__main__":
    main()
