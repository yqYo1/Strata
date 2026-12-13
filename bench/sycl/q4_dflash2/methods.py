"""Classify the fixed Qwen4 methods dossier independently of the standard workloads."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys
import tempfile

from compare import PROFILE, benchmark_path, check_inputs, inspect, measured, placement_profile
from qwen4_arc_bench import dossier
from screen import PYTHON, SYCL, digest, git, require, run

# Fill from a separate 'count' run and commit before any generation.
PINS = ()


def verify_windows(log, row):
    # Warm-up precedes this request. Verify every head, draft, commit and
    # remaining token budget. The matched terminal EOS also counts as a draft.
    cells = row["read_tokens"]
    tuples = [tuple(map(int, fields)) for fields in re.findall(
        r"qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) accepted=(\d+) committed=(\d+)", log)]
    starts = [i for i, (pos, gen, *_) in enumerate(tuples) if (pos, gen) == (cells - 1, 0)]
    require(len(starts) == 1, "target request boundary")
    windows = tuples[starts[0]:]
    steps = offered = accepted = 0
    for index, (pos, generated, width, keep, committed) in enumerate(windows):
        last = index + 1 == len(windows)
        require((pos, generated) == (cells - 1 + steps, steps) and 1 <= width <= min(8, 24576 - steps) and
                0 <= keep < width and (committed == keep + 1 or (last and 0 < committed == keep)),
                ("serial window", index))
        steps += committed
        offered += width - 1
        accepted += keep
    require((steps, offered, accepted) ==
            (row["generated_tokens"], row["drafts_offered"], row["drafts_accepted"]), "serial accounting")
    return Counter((w, k, c) for _, _, w, k, c in windows)


def process(root, rev, index):
    count = index is None
    label = "count" if count else str(index)
    folder = root / label
    profile = placement_profile()
    check_inputs("prose")
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", "prose", folder, "--dossier", label,
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--profile", "calibrated",
           "--fast-prefill", "--layer-major", "--spec", "8", "--expert-cache", "1420", "--suffix-draft", "0",
           "--runs", "1", "--dflash2", "--draft-selector", "bf16", "--draft-conf", "0.6",
           "--long-generation-max-tokens", "24576"]
    if not count:
        sha, tokens = PINS[index]
        require(sha == hashlib.sha256(dossier(index)[2]).hexdigest() and 32768 <= tokens <= 40960, "pinned input")
        cmd += ["--dossier-hash", sha, "--dossier-count", str(tokens)]
    log = run(root, rev, label, cmd, 600 if count else 1500,
              lambda pid: inspect(pid, "B", 40960, not count, profile, dossier=True),
              PATH=benchmark_path(), PYTHONDONTWRITEBYTECODE="1", STRATA_COPY_ENGINE="0", STRATA_ESIMD_LV="2",
              STRATA_DF2_RING_LOG="1", STRATA_QWEN4_LM_MAX_W="40960", STRATA_QWEN4_PREFILL_REPORT="1",
              STRATA_QWEN4_DECODE_BUDGET="3")
    server = (folder / "server.log").read_text(errors="replace")
    for marker in ("FATAL ", "SYCL exception", "backend failed", "the ring starts over", "OVERFLOW",
                   "prompt chunk 4096 ->", "asynchronous exception"):
        require(marker not in server, marker)
    for marker in ("expert cache 2244 slots", f"profile {profile}: 10240 ranked pairs",
                   "pre-filled 2244 of 2244 slots from the profile", "slot 0 verified", "Qwen4 serial decode budget 3"):
        require(marker in server, marker)
    require(digest(profile) == PROFILE, "changed ranking")
    if count:
        require("Q4 prefill calls=" not in server and " tokens = " not in server, "inference during counts")
        items = re.findall(r"^counted (\w+) (\d+) ([a-f0-9]{64}) (\d+)$", log, re.M)
        require(len(items) == 3, "count responses")
        for i, (tag, seed, sha, text) in enumerate(items):
            name, expected, body = dossier(i)
            require(name == tag and int(seed) == expected and hashlib.sha256(body).hexdigest() == sha,
                    "wire identity")
            print(tag, seed, sha, text, flush=True)
            require(32768 <= int(text) <= 40960, "dossier count out of range")
        return None
    row, = measured(folder, "prose", 1, pinned=PINS[index])
    require(row["input_case"] == "methods-v1-33k" and row["drafts_offered"] >= 256 and
            row["count_preflight_body_sha256"] == row["request_sha256"] == sha and
            row["counted_input_tokens"] == tokens and row["generated_tokens"] < 24576, "dossier eligibility")
    routes = re.findall(rf"Q4 prefill calls=1 begin=0 count={tokens - 1} route=layer width={tokens - 1} "
                        r"chunk=2048 slots=(\d+) capacity=(\d+) refilled=(\d+)", server)
    require("prompt attention on the nvfp4 DPAS" in server and len(routes) == 1 and
            routes[0][0] == routes[0][2] and min(map(int, routes[0])) > 0, routes)
    hist = verify_windows(server, row)
    print(label, "width, accepted, committed", sorted(hist.items()), flush=True)
    return row["drafts_accepted"] / row["drafts_offered"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("count", "sample"))
    count = parser.parse_args().action == "count"
    rev = git("rev-parse", "HEAD")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require(count or len(PINS) == 3, "missing committed count receipt")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-methods-"))
    print(root, flush=True)
    if count:
        process(root, rev, None)
        return
    for i in range(3):
        rate = process(root, rev, i)
        print("agreement", i, rate, flush=True)
        if rate > 0.40:
            print("weak classification miss", flush=True)
            return
    print("weak classification passed", flush=True)


if __name__ == "__main__":
    main()
