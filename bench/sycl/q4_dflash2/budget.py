"""Inspect serial decode commit boundaries, then exercise a real continuation."""
from pathlib import Path
import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from screen import PYTHON, STATE, SHELL, admit, digest, git, require, run
from extent import corpus
from qwen4_tail_probe import EXE, PROGRAM, verify_probe
from qwen4_dflash2 import PACKS

# Freeze the original prompt independently of the server's GEN reserve.
CORPUS = 8192
CUT = CORPUS - 17
RESERVE = 8
# Initial next token, eight emitted tokens and up to four on replay.
CONTEXT = CUT + 1 + 8 + 4 + RESERVE
PROFILE = "0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628"
MODES = {"length": (0, 1, 3, 7), "stop": (0, 2, 3, 7), "lookup": (3, 7)}


def variants(opt):
    if opt.draft == "mtp":
        # Bit 16 belongs only to this controller. Repeat 11/15 with the
        # test-only reference in a fresh process. The native policy stays fixed.
        base = {"length": (0, 1, 3), "stop": (0, 2, 3), "lookup": ()}[opt.case]
        return base + (11, 27, 31, 15)
    return MODES[opt.case]


def fingerprint(ids):
    h = 1469598103934665603
    for b in struct.pack(f"<{len(ids)}i", *ids):
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return f"{h:016x}"


def inspect(proc, boot, draft, case, mode):
    p = Path("/proc") / str(proc.pid)
    require((p / "exe").readlink() == EXE, "wrong observer")
    args = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
    profile = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree" / PROGRAM.parents[3].name / "terminal/data/qwen4_strp_ranks.bin"
    require(profile.stat().st_size == 81944 and digest(profile) == PROFILE, "expert profile")
    expected = {"--spec": "8", "--adapt-every": "0", "--kv": "nvfp4", "--ple-io": "ram",
                "--max-context": str(CONTEXT), "--suffix-draft": str(int(case == "lookup")),
                "--prompt-cache": "2", "--conversation-cache-mib": "0", "--prefill": "4096",
                "--expert-profile": str(profile)}
    require("--serve" in args and "--kv-grow" not in args and "--kv-resident" not in args and
            "--expert-profile-save" not in args, "native mode")
    if draft == "q4":
        expected.update({"--draft": "dflash2", "--draft-tap": "block-input",
                         "--draft-fallback": "none", "--draft-cap": "8", "--draft-conf": "0.6"})
        require("--mtp" not in args and args.count("--draft-model") == 1 and
                Path(args[args.index("--draft-model") + 1]).name == PACKS["q4"][0] and
                "DFlash2 drafter on" in boot and "selector codebooks: Q4_0 rows" in boot,
                "Q4 DFlash2")
    else:
        expected.update({"--mtp-q4": "proj", "--mtp-hnorm": "stream", "--spec-min-p": "0.0"})
        require("--mtp" in args and "--draft" not in args and "--mtp-draft-vocab" not in args,
                "MTP full head")
    for flag, value in expected.items():
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, (flag, value))
    env = set((p / "environ").read_bytes().split(b"\0"))
    for item in ("UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION", "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1",
                 "EnableDirectSubmission=0", "NEOReadDebugKeys=1", "STRATA_SYCL_PREFILL_SAME_QUEUE=1",
                 "STRATA_COPY_ENGINE=0", "STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0", "STRATA_ESIMD_LV=2",
                 "STRATA_QWEN4_LAYER_MAJOR=1", "STRATA_STATE_HASH=1", "STRATA_STATE_HASH_GDN=1",
                 "STRATA_DF2_RING_LOG=1", "STRATA_PREFILL_MMQ=0", "SYCL_CACHE_PERSISTENT=0",
                 "ZES_ENABLE_SYSMAN=0", f"STRATA_QWEN4_DECODE_BUDGET={mode & 15}"):
        require(item.encode() in env, item)
    require((b"STRATA_Q4_FORCE_MATCHED_STOP=1" in env) == (case == "stop"), "EOS trigger")
    require((b"STRATA_Q4_MTP_REFERENCE=1" in env) == bool(mode & 16), "MTP reference")
    require((b"STRATA_MTP_PREFILL_SYNC=1" in env) == (draft == "mtp"), "MTP sync")
    require((f"Qwen4 serial decode budget {mode & 15}" in boot) == bool(mode), "native policy")
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", boot)
    require(free and int(free[-1]) >= 512 and "PLE table locked in RAM" in boot, "memory margin")
    slots = re.findall(r"expert cache (\d+) slots", boot)
    require(slots and all(x == slots[0] for x in slots), "expert slots")
    require(f"pre-filled {slots[0]} of {slots[0]} slots from the profile" in boot and
            "slot 0 verified" in boot, "initial expert mapping")
    print("slots", slots[0], flush=True)
    print("VRAM MiB", free[-1], "draft", draft, "mode", mode, "case", case, flush=True)


def exercise(proc, native, root, draft, case, mode):
    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def read(label):
        details = {"T": [], "LP": [], "RESUME": [], "REUSED": []}
        for _ in range(1024):
            line = proc.stdout.readline(8193)
            require(line and len(line) <= 8192 and line.endswith("\n"), "native output")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == label:
                return parts, details
            require(parts[0] not in ("ERR", "SERR", "DONE", "SAVED", "RESTORED"), parts)
            if parts[0] in details:
                details[parts[0]].append(parts[1:])
        raise ValueError("protocol line budget")

    ready, _ = read("READY")
    require(int(ready[1]) == CONTEXT, "context")
    inspect(proc, native.read_text(errors="replace"), draft, case, mode)
    seen = windows = 0
    endings = []
    is_df2 = draft == "q4"
    prompt = list(map(int, corpus(CORPUS)[:CUT]))
    if case == "lookup":
        prompt[-2048:] = [1000 + i % 11 for i in range(2048)]

    def observe(ids, restoring, skip_ids=False):
        nonlocal seen
        log = native.read_text(errors="replace")
        hashes = re.findall(r"STATE_HASH L=(\d+) (.*)", log)
        layers = re.findall(r"STATE_HASH_GDN (.*)", log)
        stats = re.findall(r"Q4 extent (.*)", log)
        seen += 1
        require(len(stats) == len(hashes) == len(layers) == seen, "observation count")
        info = dict(item.split("=") for item in stats[-1].split())
        fields = dict(item.split("=") for item in hashes[-1][1].split())
        observed = int(hashes[-1][0])
        require(int(info["restore"]) == restoring and int(info["L"]) == observed and
                int(info["map"]) == 0 and int(info["slots"]) == CONTEXT // 4, "state placement")
        if not skip_ids:
            require(observed == len(ids) and info["ids"] == fingerprint(ids), "committed prefix differs")
        require(len(layers[-1].split()) == 30 and all(re.fullmatch("[0-9a-f]{4}", s)
                                                    for s in layers[-1].split()), "GDN layers")
        if not restoring:
            require(int(info["valid"]) == (2047 if is_df2 else 0), "draft ring coverage")
        target = [fields[k] for k in ("gdn", "ple", "tail", "pooled", "kv", "ple_prev", "mtp")]
        return [observed, info["ids"], *target, layers[-1].strip()], info["ring"]

    def generate(ids, limit, reused, forced=False):
        nonlocal windows
        require(0 < limit <= CONTEXT - RESERVE - len(ids), ("GEN admission", len(ids), limit))
        send(f"GEN {limit} logprobs=1 " + ",".join(map(str, ids)))
        reply, details = read("DONE")
        tokens = [int(v[0]) for v in details["T"]]
        lp = details["LP"]
        emitted = 2 if forced else limit
        require(len(tokens) == emitted == int(reply[1]) and len(lp) == emitted and
                all(0 <= t < 248320 for t in tokens) and int(reply[2]) == len(ids) and
                all(len(row) == 2 and math.isfinite(float(row[0])) and
                    math.isfinite(float(row[1].split(":")[1])) for row in lp), ("tokens or LP", reply, lp))
        require(reply[5] == ("stop" if tokens[-1] in (248044, 248046) else "length") and
                (not forced or tokens[-1] == 248044),
                ("termination", reply, tokens))
        require(int(reply[8]) == reused and int(reply[14]) == len(ids) - reused and
                details["RESUME"] == details["REUSED"] == [[str(reused)]], ("reuse", reply))
        log = native.read_text(errors="replace")
        steps = re.findall(r"Q4 verify pos=(\d+) width=(\d+) commit=(\d+) df2=(\d+)", log)
        rows = re.findall(r"Q4 budget matches=(\d+) accepted=(\d+) left=(\d+) skip=(\d+) forced=(\d+) "
                          r"lookup=(\d+) chain=(\d+)", log)
        require(len(steps) == len(rows) > windows, "missing windows")
        pos = len(ids) - 1
        left = limit
        accepted = offered = skipped = lookup_count = stops = 0
        widths = []
        for i in range(windows, len(steps)):
            at, width, committed, neural = map(int, steps[i])
            matched, kept, remaining, skip, stop, lookup, chain = map(int, rows[i])
            require(pos == at and remaining == left and 1 <= committed <= width <= 8 and
                    pos + width <= CONTEXT and 0 <= matched < width and not chain, "window bounds")
            require(neural == int(is_df2 and not lookup) and (case == "lookup" or not lookup), "draft source")
            if i == windows:
                require(width == 1, "first prediction")
            if mode & 1:
                require(width <= remaining, "verified past output budget")
            if stop:
                require(forced and matched >= 1 and i == windows + 1, "matched EOS")
            trim = stop and mode & 2
            require(committed == (1 if trim else matched + 1) and kept == (1 if trim else matched),
                    "accepted prefix")
            before = left
            left -= 1 if stop else min(committed, left)
            if mode & 8 and (stop or left == 0 or skip):
                endings.append((pos, committed, int(bool(mode & 16)), tokens[limit - before + committed - 1]))
            pos += committed
            require(skip == int(bool(mode & 4) and left == 1), "skip policy")
            accepted += kept
            offered += width - 1
            skipped += skip
            stops += stop
            lookup_count += lookup
            widths.append((width, committed))
        windows = len(steps)
        ends = re.findall(r"Q4 MTP end pos=(\d+) rows=(\d+) reference=(\d+) next=(\d+)", log)
        require([tuple(map(int, x)) for x in ends] == endings, ("MTP end cells", ends, endings))
        require(stops == int(forced) and int(reply[6]) == accepted and int(reply[7]) == offered,
                "draft accounting")
        expected = ids + tokens[:-1]
        extra = pos - len(expected)
        legacy = (not (mode & 2) if forced else not (mode & 1)) and extra > 0
        state, ring = observe(expected, False, legacy)
        require(pos == state[0] and (legacy or not extra), "unexplained extent")
        record = dict(limit=limit, tokens=tokens, lp=lp, accepted=accepted, offered=offered,
                      windows=widths, skip=skipped, lookup=lookup_count, excess=extra, target=state, ring=ring)
        print("output", json.dumps(record), flush=True)
        return record

    def save(tag, state):
        path = root / "session" / (tag + ".bin")
        send(f"SAVE {path}")
        saved, _ = read("SAVED")
        require(int(saved[1]) == state[0] and path.stat().st_size == int(saved[2]) < 256 << 20, "snapshot")
        sha = digest(path)
        print("snapshot", tag, saved[1:3], sha, flush=True)
        return path, sha, saved, state

    def restore(snapshot):
        path, sha, saved, state = snapshot
        require(digest(path) == sha, "snapshot changed")
        send(f"RESTORE {path}")
        restored, _ = read("RESTORED")
        require(restored[1:3] == saved[1:3], "restore size")
        actual, _ = observe([], True, True)
        require(actual == state, "state changed on restore")

    initial = generate(prompt, 1, 0)
    prefix = save("prefix", initial["target"])
    seed = prompt + initial["tokens"]
    limits = range(1, 9) if case == "length" else (8,)
    samples = []
    for limit in limits:
        restore(prefix)
        samples.append(generate(seed, limit, CUT, case == "stop"))
    result = samples[-1]
    resumed = []
    if result["excess"] == 0:
        final = save("generated", result["target"])
        follow = seed + result["tokens"]
        restore(final)
        one = generate(follow, 1, len(follow) - 1)
        restore(final)
        two = generate(follow, 1, len(follow) - 1)
        require(one == two, "continued replay")
        resumed.append(one)
        if mode & 8:
            # Exercise an actual draft after a restore, with no forced stop.
            restore(final)
            one = generate(follow, 4, len(follow) - 1)
            restore(final)
            two = generate(follow, 4, len(follow) - 1)
            require(one == two and one["offered"] > 0, "MTP continuation not exercised")
            resumed.append(one)
    proc.stdin.close()
    require(proc.wait(timeout=90) == 0, "worker exit")
    log = native.read_text(errors="replace")
    for error in ("OVERFLOW", "the ring starts over", "SYCL exception", "device lost", "FATAL ",
                  "backend failed", "UR_RESULT_ERROR", "Q4 map failure"):
        require(error not in log, error)
    require("prompt attention on the nvfp4 DPAS" in log, "target dispatch")
    if case == "length":
        require(sum(x["offered"] for x in samples) > 0, "no drafted windows")
        if mode & 4:
            require(sum(x["skip"] for x in samples) > 0, "missing final-only transition")
    if case == "stop" and not mode:
        require(result["excess"] > 0, "legacy EOS issue not reproduced")
    print("resumed", json.dumps(resumed), flush=True)
    print("results", json.dumps(samples), flush=True)


def worker(opt):
    verify_probe()
    require(int(re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())[1]) >= 48 << 20, "RAM")
    (opt.worker / "session").mkdir(mode=0o700)
    args = [SHELL, "serve", "--model", "unbound", "--kv", "nvfp4", "--context", str(CONTEXT),
            "--engram", "ram", "--prefill-chunk", "4096", "--spec", "8", "--check-context",
            "--profile", "calibrated", "--layer-major", "--suffix-draft", str(int(opt.case == "lookup"))]
    if opt.draft == "q4":
        args.extend(["--dflash2", "--draft-selector", "q4", "--draft-conf", "0.6"])
    else:
        args.extend(["--mtp", "--spec-min-p", "0"])
    native = opt.worker / "native.log"
    with native.open("x") as out:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out, text=True)
        try:
            exercise(proc, native, opt.worker, opt.draft, opt.case, opt.mode)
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
    parser.add_argument("draft", choices=("q4", "mtp"))
    parser.add_argument("case", choices=MODES)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", type=int, help=argparse.SUPPRESS)
    opt = parser.parse_args()
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    if opt.worker:
        require(opt.mode in variants(opt), "worker mode")
        worker(opt)
        return
    require(shutil.disk_usage(STATE.parent).free > 4 << 30, "disk")
    results = {}
    resumes = {}
    slots = set()
    for mode in variants(opt):
        root = Path(tempfile.mkdtemp(prefix=f"q4-budget-{opt.draft}-{opt.case}-{mode}-", dir=STATE.parent))
        print(root, flush=True)
        settings = dict(STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0", STRATA_QWEN4_DECODE_BUDGET=str(mode & 15))
        if opt.draft == "mtp":
            settings.update(STRATA_MTP_PREFILL_SYNC="1")
        if mode & 16:
            settings.update(STRATA_Q4_MTP_REFERENCE="1")
        if opt.case == "stop":
            settings.update(STRATA_Q4_FORCE_MATCHED_STOP="1")
        log = run(root, revision, "boundary", [sys.executable, "-B", __file__, opt.draft, opt.case,
                  "--mode", str(mode), "--worker", root], 1200, session_limit=512 << 20, **settings)
        slots.add(int(re.search(r"^slots (\d+)$", log, re.MULTILINE)[1]))
        require(len(slots) == 1, "placement changed")
        records = [json.loads(line[8:]) for line in log.splitlines() if line.startswith("results ")]
        require(len(records) == 1, "missing results")
        results[mode] = records[0]
        replay = [json.loads(line[8:]) for line in log.splitlines() if line.startswith("resumed ")]
        require(len(replay) == 1 and (not mode & 8 or len(replay[0]) == 2), "missing replay")
        resumes[mode] = replay[0]
        for row in results[mode]:
            print(mode, row["limit"], row["tokens"], row["windows"], row["excess"], row["skip"], row["lookup"])
    def without_draft_kv(rows):
        # An unrefreshed cell in the old arms can retain arbitrary draft K/V.
        return [{**r, "target": r["target"][:-2] + r["target"][-1:]} for r in rows]

    if opt.case == "length":
        if opt.draft == "q4":
            require(results[0][-1]["excess"] > 0, "legacy length issue not reproduced")
        require(without_draft_kv(results[1]) == without_draft_kv(results[3]), "EOS changed generation")
    if opt.case == "stop":
        require(without_draft_kv(results[2]) == without_draft_kv(results[3]), "cap changed matched EOS")
    reference = 11 if opt.draft == "mtp" else 3
    skip = reference | 4
    if reference == 3:
        require(resumes[3] == resumes[7], "DFlash2 continuation changed")
    if reference == 11:
        for mode in (11, 15):
            require(results[mode] == results[mode | 16] and resumes[mode] == resumes[mode | 16],
                    ("MTP prefill reference", mode))
        require([{**row, "skip": 0} for row in resumes[15]] == resumes[11], "MTP draft after restore")
    if reference == 11 and 3 in results:
        require(without_draft_kv(results[3]) == without_draft_kv(results[11]),
                "MTP context update changed target")
    for mode in results:
        require([x["tokens"] for x in results[mode]] == [x["tokens"] for x in results[reference]],
                "changed tokens")
    require([{**row, "skip": 0} for row in results[skip]] == results[reference],
            "final draft skip changed state")
    print("budget PASS", opt.draft, opt.case, "lookup wins", sum(x["lookup"] for x in results[skip]))


if __name__ == "__main__":
    main()
