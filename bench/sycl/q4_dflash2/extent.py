"""Exercise the final physical Qwen4 cells via a test-only native worker."""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run
from qwen4_tail_probe import EXE, verify_probe
from compare import PROFILE, benchmark_path, placement_profile

# Limits cover both serialized processes at each extent.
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
    require((p / "exe").readlink() == EXE, "unexpected native fixture")
    args = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
    require("--serve" in args and "--mtp" not in args and "--kv-grow" not in args, "worker mode")
    for flag, value in (("--draft", "dflash2"), ("--draft-tap", "block-input"), ("--spec", "8"),
                        ("--adapt-every", "0"), ("--draft-cap", "8"), ("--draft-conf", "0.6"), ("--draft-fallback", "none"),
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
                 b"STRATA_QWEN4_LAYER_MAJOR=1", b"STRATA_STATE_HASH=1", b"STRATA_STATE_HASH_GDN=1",
                 b"STRATA_DF2_RING_LOG=1",
                 b"STRATA_PREFILL_MMQ=0", b"SYCL_CACHE_PERSISTENT=0", b"ZES_ENABLE_SYSMAN=0"):
        require(item in env, item)
    if size > 262144:
        require(b"STRATA_ROPE_TABLE=1" in env, "1M RoPE table")


def exercise(proc, native, size, root, prior, mode, profile):
    # Evidence shared across process arms. Exclude run-specific fields such
    # as elapsed times, dead KV bytes and the addresses of staging buffers.
    evidence = dict(states=[], windows=[], responses=[])
    cold = prior is not None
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

    seen = verifies = requests = 0
    cut = size - 17
    prev = (0, 0, 0)

    def snapshot_fields(expected, *, restored=False):
        nonlocal seen, prev
        log = native.read_text(errors="replace")
        records = re.findall(r"strata serve: STATE_HASH L=(\d+) (.*)", log)
        extents = re.findall(r"Q4 extent (.*)", log)
        seen += 1
        require(len(records) == len(extents) == seen and int(records[-1][0]) == expected, "state extent")
        record = dict(item.split("=") for item in records[-1][1].split())
        info = dict(item.split("=") for item in extents[-1].split())
        print("state", records[-1], extents[-1], flush=True)
        require(int(info["L"]) == expected and int(info["restore"]) == restored and
                int(info["map"]) == streamed and int(info["slots"]) == (5120 if streamed else size // 4),
                "state placement")
        counters = tuple(int(info[k]) for k in ("calls", "look", "miss"))
        require(int(info["bytes"]) == 2304 * counters[2] and counters[2] <= counters[1], "streamed bytes")
        if streamed and not restored:
            require(counters[0] > prev[0] and counters[1] > prev[1] and counters[2] >= prev[2], "map progress")
            if prev == (0, 0, 0):
                require(counters[2] > 0, "no misses after reset")
        else:
            require(counters == (0, 0, 0), "unexpected counters")
        prev = counters
        if not restored:
            recent = expected - cut
            require(int(info["recent"]) == recent and int(info["valid"]) == (recent if cold else 2047),
                    ("incomplete or stale draft history", info))
        # Include only live logical rows. A new worker can reconstruct just the post-restore suffix.
        target = tuple(record[k] for k in ("gdn", "ple", "tail", "pooled", "kv", "ple_prev")) + (info["ids"],)
        gdn = re.findall(r"STATE_HASH_GDN (.*)", log)
        require(len(gdn) == seen and len(gdn[-1].split()) == 30 and
                all(re.fullmatch("[a-f0-9]{4}", cell) for cell in gdn[-1].split()), "layer fingerprints")
        evidence["states"].append((target, gdn[-1].strip(), info["valid"], info["recent"],
                                   info["suffix"], info["ring"], counters))
        return target, info["suffix"], info["ring"]

    def windows(n, resume, offered):
        nonlocal verifies, requests
        log = native.read_text(errors="replace")
        steps = re.findall(r"Q4 verify pos=(\d+) width=(\d+) commit=(\d+) df2=(\d+)", log)
        stats = re.findall(r"dflash2 ring: request (\d+) resume (\d+) of (\d+): .*?rebuilt (\d+) rows "
                           r"\(missing (\d+)\)", log)
        requests += 1
        require(len(stats) == requests, "draft request count")
        number, start, end, rebuilt, missing = map(int, stats[-1])
        require((number, start, end) == (requests, resume, n), "draft resume")
        require(missing == (cut - (n - 2047) if cold else 0) and not rebuilt, "unexpected draft lineage")
        rows = [tuple(map(int, row)) for row in steps[verifies:]]
        verifies += len(rows)
        evidence["windows"].append((stats[-1], rows))
        print("lineage", stats[-1], "windows", rows, flush=True)
        cursor = n - 1
        require(rows and rows[0][:3] == (cursor, 1, 1), "first row")
        for pos, width, committed, df2 in rows:
            require(pos == cursor and 1 <= committed <= width <= 8 and pos + width <= size, "window extent")
            require(width == 1 or df2, "non-DFlash2 offer")
            cursor += committed
        require(sum(row[1] - 1 for row in rows) == offered, "offer mismatch")
        if offered:
            require(any(p >= size - 16 and width > 1 for p, width, _, _ in rows), "no tail offers")
        return cursor

    ready, *_ = read_until("READY")
    require(int(ready[1]) == size, "configured context")
    verify_worker(proc, size, streamed)
    process = Path("/proc") / str(proc.pid)
    argv = (process / "cmdline").read_bytes().decode().strip("\0").split("\0")
    env = set((process / "environ").read_bytes().split(b"\0"))
    require(argv.count("--expert-profile") == 1 and argv[argv.index("--expert-profile") + 1] == str(profile)
            and "--expert-profile-save" not in argv, "placement")
    require(b"STRATA_DF2_TIMING=1" in env and
            f"STRATA_QWEN4_DF2_PREFILL={mode}".encode() in env, "panel configuration")
    boot = native.read_text(errors="replace")
    slots = re.findall(r"expert cache (\d+) slots", boot)
    require(len(set(slots)) == 1 and "slot 0 verified" in boot and
            f"profile {profile}: 10240 ranked pairs" in boot and
            f"pre-filled {slots[0]} of {slots[0]} slots from the profile" in boot, "profile")
    require(re.findall(r"Qwen4 DFlash2 prompt mode (\d+)", boot) == [str(mode)], "panel dispatch")
    evidence["slots"] = slots[0]
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", boot)
    require(free and int(free[-1]) >= (320 if size > 262144 else 512), "VRAM margin")
    require("DFlash2 drafter on" in boot and "selector codebooks: Q4_0 rows" in boot and
            "248320-token draft head" in boot and "PLE table locked in RAM" in boot, "startup")
    streams = re.findall(r"KV streaming: (\d+) of (\d+) cells per QSA layer in VRAM", boot)
    require(streams == ([("20480", str(size))] if streamed else []), ("KV placement", streams))
    ids = corpus(size)

    def generate(n, count, reused):
        send(f"GEN {count} " + ",".join(ids[:n]))
        reply, tokens, resume, reuse = read_until("DONE")
        require(reply[5] in ("length", "stop") and 1 <= int(reply[1]) == len(tokens) <= count and
                all(0 <= token < 248320 for token in tokens) and int(reply[2]) == n and
                int(reply[8]) == reused and int(reply[14]) == n - reused and
                resume == reuse == [reused], "normal generation")
        evidence["responses"].append((tokens, reply[5:9], reply[14]))
        return tokens, int(reply[7])

    # Ordinary requests still reserve eight positions. Refusal alone never passes the test.
    send("GEN 1 " + ",".join(ids))
    refused, tokens, _, _ = read_until("ERR")
    require(not tokens and "exceeds the context" in " ".join(refused), "normal admission")
    path = root / "session/tail.bin"
    if not cold:
        first, offered = generate(cut, 1, 0)
        require(offered == 0 and windows(cut, 0, offered) == cut, "single prediction")
        prefix = snapshot_fields(cut)[0]
        callbacks = re.findall(r"DFlash2: prompt context update, (\d+) rows at (\d+), ([\d.]+) ms",
                               native.read_text(errors="replace"))
        cursor = cut - 2047
        for rows, start, elapsed in callbacks:
            require(int(start) == cursor and 0 < int(rows) <= 2048 and float(elapsed) > 0, "callback")
            cursor += int(rows)
        require(cursor == cut - 1, "prompt tap coverage")
        print("prompt updates", callbacks, flush=True)
        evidence["callbacks"] = [cb[:2] for cb in callbacks]
        send(f"SAVE {path}")
        saved, *_ = read_until("SAVED")
        require(int(saved[1]) == cut and 0 < path.stat().st_size == int(saved[2]) <= MAX_SNAPSHOT, "session file")
        sha = digest(path)
        print("saved sha256", sha, flush=True)
    else:
        first, saved, sha, prefix, live, warm_hits = prior
    ids[cut] = str(first[0])

    def restore():
        require(path.stat().st_size == int(saved[2]) and digest(path) == sha, "snapshot changed")
        send(f"RESTORE {path}")
        restored, *_ = read_until("RESTORED")
        require(restored[1:3] == saved[1:3], "session state")
        require(snapshot_fields(cut, restored=True)[0] == prefix, "restored prefix differs before replay")

    def tail():
        old, result = cut, []
        for count in range(size - 8, size + 1):
            send("FILL " + ",".join(ids[:count]))
            reply, tokens, resume, reuse = read_until("FILLED")
            require(not tokens and resume == reuse == [old] and
                    list(map(int, reply[1:])) == [count, old, count - old], "physical fill")
            require(windows(count, old, 0) == count, "commit position")
            state = snapshot_fields(count)
            result.append(state)
            old = count
        return result

    if cold:
        restore()
        replay = tail()
        require([item[:2] for item in replay] == [item[:2] for item in live], "cold state or new taps changed")
    else:
        live = tail()
        restore()
        require(tail() == live, "changed state or draft history after warm replay")
        restore()
        result, offered = generate(cut + 1, 8, cut)
        require(len(result) >= 2 and offered > 0, "missing draft window at boundary")
        committed = windows(cut + 1, cut, offered)
        require(cut + len(result) <= committed <= size, "generation extent")
        snapshot_fields(committed)
    proc.stdin.close()
    require(proc.wait(timeout=90) == 0, "worker exit")
    log = native.read_text(errors="replace")
    hits = re.findall(r"decode expert cache hit rate: .*?\((\d+) hits / (\d+) lookups\)", log)
    require(len(hits) == (9 if cold else 20), ("decode windows", hits))
    if cold:
        require(hits == warm_hits, ("cold placement", hits, warm_hits))
    else:
        warm_hits = hits[1:10]
        require(hits[10:19] == warm_hits, ("warm placement", hits))
    require(all(total == "320" for _, total in warm_hits), "single-window expert lookups")
    print("cache hits", warm_hits, flush=True)
    if not cold:
        require("prompt attention on the nvfp4 DPAS" in log, "KV dispatch")
    require(log.count("strata serve: STATE_HASH L=") == seen == (10 if cold else 22) and
            log.count("strata serve: session restored ") == (1 if cold else 2), "incomplete state evidence")
    for error in ("OVERFLOW", "the ring starts over", "SYCL exception", "device lost", "FATAL ", "backend failed",
                  "UR_RESULT_ERROR", "Q4 map failure", "Exception caught", "draft queue failed"):
        require(error not in log, error)
    require(digest(profile) == PROFILE, "expert profile changed")
    evidence["placement"] = hits
    print("comparison", json.dumps(evidence, separators=(",", ":")), flush=True)
    print("physical extent PASS", size, "cold" if cold else "warm", "VRAM MiB", free[-1], flush=True)
    return first, saved, sha, prefix, live, warm_hits


def worker(size, root, prior, mode):
    admit(STATE)
    profile = placement_profile()
    verify_probe()
    available = int(re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())[1])
    print("available RAM KiB", available, flush=True)
    require(available >= (62 if size == 1048576 else 48) << 20, "RAM budget")
    streamed = size in (32768, 1048576)
    args = [SHELL, "serve", "--model", "unbound", "--kv", "nvfp4", "--context", str(size),
            "--engram", "ram", "--prefill-chunk", "2048" if streamed else "4096",
            "--profile", "calibrated", "--layer-major", "--suffix-draft", "0",
            "--dflash2", "--draft-selector", "q4", "--draft-conf", "0.6", "--spec", "8", "--check-context"]
    if streamed:
        args.extend(["--kv-resident", "20480"])
    native = root / ("native.log" if prior is None else "cold.log")
    with native.open("x") as log:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            return exercise(proc, native, size, root, prior, mode, profile)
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
    parser.add_argument("--panels", action="store_true", help="pair the winning prompt panel with controls")
    parser.add_argument("--mode", type=int, choices=(0, 1, 127), help=argparse.SUPPRESS)
    opt = parser.parse_args()
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require(git("hash-object", __file__) == git("rev-parse", "HEAD:bench/sycl/q4_dflash2/extent.py"), "fixture")
    if opt.worker:
        (opt.worker / "session").mkdir(mode=0o700)
        require(opt.mode is not None and not opt.panels, "worker configuration")
        prior = worker(opt.extent, opt.worker, None, opt.mode)
        worker(opt.extent, opt.worker, prior, opt.mode)
        return
    revision = git("rev-parse", "HEAD")
    require(opt.mode is None, "worker-only option")
    # Two diagnostic controls on the first shape. Larger shapes compare
    # only the complete prompt implementation with the unmodified callback.
    order = ((0, 1, 127) if opt.extent == 8192 else (0, 127)) if opt.panels else (0,)
    reference = None
    for mode in order:
        require(shutil.disk_usage(STATE.parent).free > 24 << 30, "disk budget")
        root = Path(tempfile.mkdtemp(prefix=f"q4-context-{opt.extent}-{mode}-", dir=STATE.parent))
        print(root, flush=True)
        log = run(root, revision, "context", [sys.executable, "-B", __file__, str(opt.extent),
                  "--worker", root, "--mode", str(mode)], LIMITS[opt.extent],
                  session_limit=MAX_SNAPSHOT, PATH=benchmark_path(), STRATA_ESIMD_LV="2",
                  STRATA_COPY_ENGINE="0", STRATA_DF2_TIMING="1", STRATA_QWEN4_DF2_PREFILL=str(mode))
        require(log.count(f"physical extent PASS {opt.extent} ") == 2, "extent evidence")
        arms = [json.loads(line[11:]) for line in log.splitlines() if line.startswith("comparison ")]
        require(len(arms) == 2 and arms[0]["slots"] == arms[1]["slots"], "paired evidence")
        if reference is None:
            reference = arms
        for process, (actual, expected) in enumerate(zip(arms, reference, strict=True)):
            for key in actual.keys() | expected.keys():
                require(actual[key] == expected[key], ("panel handoff", mode, process, key))
        print(log, end="")
    print("physical comparison PASS", opt.extent, order)


if __name__ == "__main__":
    main()
