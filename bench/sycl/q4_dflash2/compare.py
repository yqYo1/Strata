"""Matched Unbound measurements for Qwen4 on Arc. See docs/QWEN4_ARC.md."""
from pathlib import Path
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile

from screen import PYTHON, STATE, SYCL, REPO, digest, git, processes, require, run

sys.path.insert(0, str(REPO / "tools"))
from qwen4_tail_probe import PROGRAM
from qwen4_dflash2 import PACKS  # noqa: E402
from qwen4_arc_bench import check_inputs  # noqa: E402
from strata_bench import verify_request_journal  # noqa: E402

PHASE = {"code": "long-generation/regular-code", "prose": "long-generation/varied-prose",
         "agent": "agent", "prefill": "prefill-only"}
ORDERS = ("MBQ", "QMB", "BQM")
GUARDS = {"A": {}, "L": {"STRATA_ADAPT_LAG": "2"}, "N": {"STRATA_ADAPT_NOWAIT": "1"}}
GENERATIONS = {"code": ("89d5b557bde3", 33184), "prose": ("8bb90f4d8673", 33254)}
CODE = "99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf"


PROFILE = "0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628"


GHQ = Path("/nix/store/50400mgjc4wdzl6y4m95i2jckwhw4j3z-ghq-1.12.0/bin/ghq")
GHQ_SHA256 = "c4c22fbffbe2ef37a520e777bd7acfd2ba6ca71f4b401b5b170a047354d627a6"


def benchmark_path():
    # The launcher resolves its Niko checkout with ghq before oneAPI
    # resets PATH. Keep bench.sh on the exact interpreter of this driver.
    exe = GHQ.resolve(strict=True)
    require(exe.stat().st_size == 11537080 and digest(exe) == GHQ_SHA256, "ghq")
    return f"{Path(sys.executable).parent}:/usr/bin:/bin:{exe.parent}"


def placement_profile():
    benchmark_path()
    upstream = subprocess.check_output([GHQ.resolve(), "list", "-p", "--exact", "github.com/Niko1221/Strata"],
                                       text=True).splitlines()
    require(len(upstream) == 1, upstream)
    profile = Path(upstream[0]) / ".worktree" / PROGRAM.parents[3].name / "terminal/data/qwen4_strp_ranks.bin"
    require(profile.stat().st_size == 81944 and digest(profile) == PROFILE, profile)
    return profile


PRESSURE = "18f9a651590060dcc42675f0c68ead46b963520d7a056cd827c9bfdcf1a71104"
ISOLATE97 = "c757b78493d5228e0a5c013bfd4a0755a1817bb246518125eca519fe0b370b82"


def pressure_profile(source):
    import struct
    data = source.read_bytes()
    require(struct.unpack("<4s5I", data[:24]) == (b"STRP", 1, 40, 256, 10240, 10240), "rank header")
    pairs = list(struct.iter_unpack("<HH", data[24:40984]))
    inverse = struct.unpack("<10240I", data[40984:])
    require(all(l < 40 and e < 256 and inverse[l*256+e] == i
                for i, (l, e) in enumerate(pairs)), "rank order")
    # Preserve every base slot. Split the additional space across
    # the three layers with the most CPU weight demand in G16.
    promote = {39: 56, 0: 40, 2: 32}
    selected, tail = [], []
    for pair in pairs[2244:]:
        l = pair[0]
        if promote.get(l, 0):
            selected.append(pair)
            promote[l] -= 1
        else:
            tail.append(pair)
    require(len(selected) == 128, "additional profile slots")
    ranked = pairs[:2244] + selected + tail
    result = bytearray(data)
    for i, (l, e) in enumerate(ranked):
        struct.pack_into("<HH", result, 24 + 4*i, l, e)
        struct.pack_into("<I", result, 40984 + 4*(l*256+e), i)
    return result


def inspect(parent, arm, window, trace, profile, *, layout=None, layer=True, short=None, dossier=False, sweep=None, recurrence=None, service_mask=None, quality=None, capture=None, timing=False, static_code=False, exchange=False, swaps=None, pool_dep=None, allocation=None, observe_rows=False, combine=None, res_check=False, expand=None, layers=None, conditional=False, agent_chunk=None, guard=None, split_pack=None, cold_code=False, history_fixed=None, isolate97=False):
    for p in processes():
        try:
            if (p / "exe").readlink() != STATE / "build/strata":
                continue
            pid = int(p.name)
            while pid > 1 and pid != parent:
                pid = int(Path(f"/proc/{pid}/status").read_text().split("PPid:")[1].split()[0])
            if pid != parent:
                continue
            env = set((p / "environ").read_bytes().split(b"\0"))
            for item in (b"UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION", b"STRATA_ESIMD_LV=2",
                         b"UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1", b"EnableDirectSubmission=0",
                         b"NEOReadDebugKeys=1", b"STRATA_SYCL_PREFILL_SAME_QUEUE=1", b"STRATA_COPY_ENGINE=0",
                         b"STRATA_PREFILL_MMQ=0", b"STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0",
                         b"SYCL_CACHE_PERSISTENT=0", b"ZES_ENABLE_SYSMAN=0", f"STRATA_QWEN4_LAYER_MAJOR={int(layer)}".encode(),
                         f"STRATA_QWEN4_LM_MAX_W={window}".encode()):
                require(item in env, item)
            require([x for x in env if x.startswith(b"STRATA_QWEN4_PREFILL_LOAN_END=")] ==
                    ([b"STRATA_QWEN4_PREFILL_LOAN_END=2244"] if allocation == "D" else []), "loan end")
            require([x for x in env if x.startswith(b"STRATA_QWEN4_DECODE_COMBINE=")] ==
                    ([b"STRATA_QWEN4_DECODE_COMBINE=1"] if combine else []), "mixed decode setting")
            require([x for x in env if x.startswith(b"STRATA_QWEN4_PREFILL_EXPAND=")] ==
                    ([f"STRATA_QWEN4_PREFILL_EXPAND={expand}".encode()] if expand is not None else []),
                    "prefill expansion setting")
            require([x for x in env if x.startswith(b"STRATA_QWEN4_RES_CHECK=")] ==
                    ([b"STRATA_QWEN4_RES_CHECK=1"] if res_check or (guard and guard[1]) or (cold_code and history_fixed is None) else []), "residency audit setting")
            if layers is not None:
                require(f"STRATA_LAYER_HASH_FILE={layers}".encode() in env and
                        [x for x in env if x.startswith(b"STRATA_DOORBELL_CHECK=")] ==
                        ([] if conditional else [b"STRATA_DOORBELL_CHECK=1"])
                        and b"STRATA_QWEN4_DECODE_ROUTES=1" in env, "prose layer hashes")
            if pool_dep is not None:
                require([x for x in env if x.startswith(b"STRATA_POOL_")] ==
                        [f"STRATA_POOL_DEP={pool_dep}".encode()], "pool dependency setting")
            require((b"STRATA_TRACE=1" in env) == trace, "observer")
            require([x for x in env if x.startswith(b"STRATA_QWEN4_DECODE_ROWS=")] ==
                    ([b"STRATA_QWEN4_DECODE_ROWS=1"] if observe_rows else []), "row observer")
            requested = sweep.settings(trace) if sweep is not None else {}
            if service_mask is not None:
                requested = {"STRATA_QWEN4_PREFILL_QSA": str(service_mask)}
            if capture is not None:
                path, audit = capture
                require(service_mask in (0, 1, 4, 5) and quality is None and not trace and arm == "Q"
                        and not any(x.startswith(b"STRATA_FOLLOW=") for x in env) and f"STRATA_LOGITS_DUMP={path}".encode() in env,
                        "natural verifier capture")
                if audit:
                    requested.update(STRATA_QWEN4_QSA_REPORT="1", STRATA_QWEN4_QSA_CHECK=str(int(bool(service_mask))))
            for name in ("STRATA_QWEN4_PREFILL_QSA", "STRATA_QWEN4_QSA_CHECK", "STRATA_QWEN4_QSA_REPORT",
                         "STRATA_QWEN4_PREFILL_INDEX_LD"):
                actual = [x for x in env if x.startswith((name + "=").encode())]
                require(actual == ([f"{name}={requested[name]}".encode()] if name in requested else []), name)
            if sweep is not None and sweep.exact:
                sweep.inspect_native(env, trace)
            elif arm != "M":
                require(b"STRATA_DF2_RING_LOG=1" in env, "draft log")
            for name in (b"STRATA_DF2_RING_STATS=", b"STRATA_DF2_TIMING=",
                         b"STRATA_QWEN4_LM_R_BF16="):
                require(not any(x.startswith(name) for x in env), name)
            follow = [x for x in env if x.startswith(b"STRATA_FOLLOW=")]
            if quality is not None:
                ids, logits, targets = quality
                if allocation:
                    require(b"STRATA_QWEN4_DECODE_ROUTES=1" in env and b"STRATA_DOORBELL_CHECK=1" in env and
                            f"STRATA_LAYER_HASH_FILE={logits.parent / 'layers'}".encode() in env,
                            "fixed allocation observer")
                require(short is None and service_mask in range(4) and arm == "Q" and not trace and
                        follow == [f"STRATA_FOLLOW={ids}".encode()] and
                        f"STRATA_LOGITS_DUMP={logits}".encode() in env and
                        f"STRATA_FOLLOW_LOGPOS={targets}".encode() in env and
                        b"STRATA_DECODE_TIMING=1" in env, "quality capture")
            else:
                for key in (b"STRATA_DECODE_TIMING=", b"STRATA_LOGITS_DUMP=", b"STRATA_FOLLOW_LOGPOS="):
                    if timing and key == b"STRATA_DECODE_TIMING=":
                        require(b"STRATA_DECODE_TIMING=1" in env, "decode timing")
                        continue
                    if capture is not None and key == b"STRATA_LOGITS_DUMP=":
                        continue
                    require(not any(x.startswith(key) for x in env), key)
            if short is None:
                require(not follow or quality is not None, "forced continuation")
            else:
                mode, path = short
                require(b"STRATA_QWEN4_PREFILL_REPORT=1" in env and
                        follow == [f"STRATA_FOLLOW={path}".encode()] and
                        f"STRATA_Q4_PREFILL_CPU={mode}".encode() in env and
                        b"STRATA_QWEN4_DECODE_BUDGET=3" in env and
                        (b"STRATA_QWEN4_DECODE_WINDOWS=1" in env) == trace, "short replay settings")
            args = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
            expected = {"--kv": "nvfp4", "--spec": "8", "--suffix-draft": "0",
                        "--expert-cache": "1548" if allocation in ("B", "C", "D") else "1420", "--expert-profile": str(profile),
                        "--ple-io": "ram", "--prefill": "4096",
                        "--max-context": "65536", "--vram-reserve-mib": "1024"}
            require([x for x in env if x.startswith(b"STRATA_QWEN4_DECODE_EXCHANGE=")] ==
                    ([b"STRATA_QWEN4_DECODE_EXCHANGE=1"] if exchange else []), "exchange timing")
            if guard:
                active = [v for v in env if v.startswith(b"STRATA_ADAPT_")]
                require(active == [f"{k}={v}".encode() for k,v in GUARDS[guard[0]].items()]
                        and "--adapt-async" not in args and "--adapt-every" not in args,
                        "guard settings")
            if history_fixed is not None:
                require(not any(k.startswith(b"STRATA_ADAPT_") for k in env)
                        and (b"STRATA_QWEN4_COLD_CODE=1" in env) == cold_code
                        and (b"STRATA_QWEN4_BENCH_FIXED=1" in env) == history_fixed
                        and ("--adapt-every" in args) == history_fixed, "history placement")
                if history_fixed:
                    expected["--adapt-every"] = "0"
            if cold_code:
                require(b"STRATA_QWEN4_COLD_CODE=1" in env,
                        "cold residency diagnostic")
                require(not any(k.startswith(b"STRATA_ADAPT_") for k in env), "unexpected adaptation")
            if split_pack is not None:
                require(f"STRATA_QWEN4_SPLIT_PACK={split_pack}".encode() in env, "mixed overlay")
                expected["--pack"] = str(split_pack)
            else:
                require(not any(k.startswith(b"STRATA_QWEN4_SPLIT_PACK=") for k in env), "unexpected overlay")
            if agent_chunk is not None:
                expected["--prefill"] = str(agent_chunk)
            if swaps is not None:
                require(f"STRATA_QWEN4_BENCH_SWAPS={swaps}".encode() in env and
                        "--adapt-every" not in args and "--adapt-async" not in args, "exchange trial")
                expected["--adapt-swaps"] = str(swaps)
                if capture is not None:
                    require(b"STRATA_DOORBELL_CHECK=1" in env and b"STRATA_QWEN4_DECODE_ROUTES=1" in env and
                            f"STRATA_LAYER_HASH_FILE={path.parent / 'layers'}".encode() in env, "layer inputs")
            if timing:
                require((b"STRATA_QWEN4_BENCH_FIXED=1" in env) == static_code and
                        (("--adapt-every" in args) == static_code) and
                        not any(x.startswith((b"STRATA_ADAPT_", b"STRATA_FOLLOW=")) for x in env),
                        "unexpected adaptation")
                expected.update({"--prompt-cache": "0", "--conversation-cache-mib": "0"})
                if static_code:
                    expected["--adapt-every"] = "0"
            if sweep is not None:
                require(b"STRATA_QWEN4_BENCH_FIXED=1" in env, "fixed placement")
                expected.update({"--max-context": str(sweep.context), "--adapt-every": "0",
                                 "--prompt-cache": "0", "--conversation-cache-mib": "0"})
                require(f"STRATA_QWEN4_LM_BALANCE={sweep.balance}".encode() in env and
                        b"STRATA_QWEN4_PREFILL_REPORT=1" in env and b"STRATA_QWEN4_LM_SUBCHUNK=2048" in env and
                        "--kv-resident" not in args and "--no-prefill-borrow" not in args, "sweep settings")
                for name in (b"STRATA_QWEN4_PREFILL_PROBE=", b"STRATA_QWEN4_DF2_PREFILL=",
                             b"STRATA_Q4_PREFILL_CPU=", b"STRATA_QWEN4_DECODE_WINDOWS=",
                             b"STRATA_QWEN4_DECODE_BUDGET=", b"STRATA_QWEN4_DF2_HEAD="):
                    require(not any(x.startswith(name) for x in env), name)
            if recurrence is not None or service_mask is not None:
                if recurrence is not None:
                    recurrence.inspect_native(env, False)
                else:
                    for key in (b"STRATA_QWEN4_PREFILL_GDN=", b"STRATA_QWEN4_DF2_HEAD=",
                                b"STRATA_QWEN4_DECODE_BUDGET=", b"STRATA_QWEN4_PREFILL_PROBE="):
                        require(not any(x.startswith(key) for x in env), key)
                for key in (b"STRATA_QWEN4_PREFILL_REPORT=1", b"STRATA_QWEN4_LM_SUBCHUNK=2048",
                            b"STRATA_QWEN4_LM_BALANCE=0"):
                    require(key in env, key)
                require("--kv-resident" not in args and "--no-prefill-borrow" not in args, "placement")
            if dossier:
                expected.update({"--prompt-cache": "0", "--conversation-cache-mib": "0"})
                require("--adapt-every" not in args or args[args.index("--adapt-every") + 1] != "0", "adaptation")
                require(b"STRATA_QWEN4_DECODE_BUDGET=3" in env and
                        b"STRATA_QWEN4_PREFILL_REPORT=1" in env and
                        (b"STRATA_QWEN4_DECODE_WINDOWS=1" in env) == trace, "dossier configuration")
            if short is not None:
                expected.update({"--adapt-every": "0", "--prompt-cache": "0", "--conversation-cache-mib": "0"})
            if layout:
                expected.update({"--max-context": "32768", "--prefill": "2048", "--kv-resident": "20480",
                                 "--adapt-every": "0", "--prompt-cache": "0"})
                require(b"STRATA_QWEN4_PREFILL_REPORT=1" in env, "missing dispatch receipt")
                require(args.count("--prefill-borrow") == int(layout == "borrow") and
                        args.count("--no-prefill-borrow") == int(layout == "own"), "loan policy")
            require("--expert-profile-save" not in args and digest(profile) == (ISOLATE97 if isolate97 else PRESSURE if allocation == "C" else PROFILE), "initial profile")
            require("--mtp-draft-vocab" not in args and "--draft-vocab" not in args, "subset head")
            if arm == "M":
                require("--mtp" in args and "--draft" not in args, "missing MTP")
                expected.update({"--spec-min-p": "0.8", "--mtp-q4": "proj", "--mtp-hnorm": "stream"})
            else:
                kind = "bf16" if arm == "B" else "q4"
                require("--mtp" not in args and "--draft-model" in args and
                        Path(args[args.index("--draft-model") + 1]).name == PACKS[kind][0], "draft model")
                expected.update({"--draft": "dflash2", "--draft-conf": "0.6", "--draft-cap": "8",
                                 "--draft-tap": "block-input", "--draft-fallback": "none"})
            for flag, value in expected.items():
                require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, flag)
            return True
        except OSError:
            continue
    return False


def measured(folder, case, count, *, pinned=None, exact=None):
    files = list((folder / "results").rglob("requests.jsonl"))
    require(len(files) == 1, files)
    status = verify_request_journal(files[0].parent)
    require(status["valid"] and status["complete"], status)
    journal = [json.loads(line) for line in files[0].read_text().splitlines()]
    rows = []
    for r in journal:
        if r["kind"] != "result":
            continue
        sample = r["sample"]
        require(sample["ok"] and sample["stream_complete"] and not sample["err"], sample)
        if r["phase"] != PHASE[case]:
            continue
        start = journal[r["request_index"]]
        require(start["request_sha256"] == sample["request_sha256"] and start["thinking"], "request mismatch")
        require(sample["read_tokens"] + sample["reused_tokens"] == sample["prompt_tokens"] and
                sample["prompt_tps_source"] == sample["decode_tps_source"] == "engine", "token accounting")
        require(all(math.isfinite(sample[k]) and sample[k] > 0 for k in
                    ("prompt_ms", "decode_ms", "ttft_s", "total_s", "prompt_tps", "decode_tps")), "time")
        if case == "prefill":
            fresh = sample["read_tokens"]
            require(sample["eligible"] and sample["reused_tokens"] == 0 and
                    (fresh >= 40960 if exact is None else fresh == exact >= 32768), "fresh prefill")
        else:
            require(sample["finish_reason"] == "stop" and not sample["truncated"] and
                    sample["reasoning_chars"] and sample["output_chars"] and
                    0 <= sample["drafts_accepted"] <= sample["drafts_offered"], "generation")
        if case in GENERATIONS:
            prefix, tokens = GENERATIONS[case] if pinned is None else pinned
            require(sample["request_sha256"].startswith(prefix) and sample["read_tokens"] == tokens and
                    sample["reused_tokens"] == 0 and sample["eligible"] and sample["speed_eligible"] and
                    sample["generated_tokens"] >= 1024 and sample["output_chars"] >= 512 and
                    sample["drafts_offered"] > 0, "free generation eligibility")
        rows.append(sample)
    require(len(rows) == count, ("request count", len(rows), count))
    if case == "agent":
        require(rows[0]["request_sha256"].startswith("68481bc3ca4f") and rows[0]["read_tokens"] == 540
                and not rows[0]["reused_tokens"] and sum(x["drafts_offered"] for x in rows) > 0,
                "agent opening or draft count")
    return rows


def check_slots(server, slots):
    allocated = re.findall(r"expert cache (\d+) slots", server)
    filled = re.findall(r"pre-filled (\d+) of (\d+) slots from the profile", server)
    require(allocated == [str(slots)] and filled == [(str(slots), str(slots))]
            and "slot 0 verified" in server, ("initial slots", slots, allocated, filled))


def process(root, revision, label, arm, case, window=40960, trace=False, *, sweep=None, recurrence=None, service_mask=None, capture=None, timing=False, static_code=False, exchange=False, swaps=None, pool_dep=None, allocation=None, combine=None, res_check=False, expand=None, layers=None, conditional=False, agent_chunk=None, guard=None, split_pack=None, cold_code=False, history_fixed=None, isolate97=False):
    check_inputs(case)
    profile = placement_profile()
    local = REPO / ".venv/bin/python"
    require(not local.exists() or digest(local) == PYTHON, "benchmark interpreter")
    folder = root / label
    runs = 2 if case == "prefill" and not trace else 1
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", case, folder,
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--profile", "calibrated",
           "--layer-major",
           "--spec", "8", "--expert-cache", "1420", "--suffix-draft", "0", "--runs", str(runs)]
    expected_profile = PROFILE
    if isolate97:
        import struct
        require(history_fixed is True and cold_code and allocation is None, "single-slot scope")
        payload = bytearray(profile.read_bytes())
        for rank, old, new in ((118,235,97), (2914,97,235)):
            require(struct.unpack_from("<HH", payload, 24 + 4*rank) == (2,old), "original rank")
            struct.pack_into("<HH", payload, 24 + 4*rank, 2, new)
            struct.pack_into("<I", payload, 40984 + 4*(512+new), rank)
        profile = root / (label + ".strp")
        with profile.open("xb") as out:
            out.write(payload)
        expected_profile = ISOLATE97
        require(digest(profile) == expected_profile, "single-slot profile")
        start = cmd.index("--profile")
        cmd[start:start+2] = ["--profile-path", str(profile)]
    if allocation is not None:
        require(allocation in ("A", "B", "C", "D") and case == "code" and arm == "Q" and not trace
                and all(x is None for x in (swaps, pool_dep, service_mask, recurrence, sweep, capture))
                and not static_code, "allocation trial scope")
        if allocation in ("B", "C", "D"):
            cmd[cmd.index("--expert-cache")+1] = "1548"
        if allocation == "C":
            payload = pressure_profile(profile)
            profile = root / (label + ".strp")
            with profile.open("xb") as out:
                out.write(payload)
            expected_profile = PRESSURE
            require(digest(profile) == expected_profile, "generated profile")
            start = cmd.index("--profile")
            cmd[start:start+2] = ["--profile-path", str(profile)]
    exact = sweep.minimum if sweep is not None and sweep.exact else None
    extra = {"STRATA_QWEN4_PREFILL_LOAN_END": "2244"} if allocation == "D" else {}
    if agent_chunk is not None:
        require(case == "agent" and arm == "Q" and service_mask == 4 and combine is False
                and agent_chunk in (2048, 4096) and not timing, "agent route scope")
        cmd.extend(["--context", "65536", "--prefill-chunk", str(agent_chunk)])
    elif sweep is None:
        cmd.append("--fast-prefill")
    else:
        require(arm == "Q" and case == "prefill", "sweep scope")
        cmd.extend(["--context", str(sweep.context), "--prefill-chunk", "4096"])
        extra = {"STRATA_QWEN4_BENCH_FIXED": "1",
                 "STRATA_QWEN4_LM_BALANCE": str(sweep.balance), "STRATA_QWEN4_PREFILL_REPORT": "1",
                 "STRATA_QWEN4_LM_SUBCHUNK": "2048", **sweep.settings(trace)}
    if arm == "M":
        cmd.extend(["--mtp", "--spec-min-p", "0.8"])
    else:
        cmd.extend(["--dflash2", "--draft-selector", "bf16" if arm == "B" else "q4", "--draft-conf", "0.6"])
    if case == "prose":
        cmd.extend(["--long-generation-max-tokens", "24576"])
    if case == "prefill":
        cmd.extend(["--prefill-exact-tokens" if exact else "--prefill-tokens",
                    str(sweep.minimum if sweep is not None else 40960)])
    if trace:
        cmd.append("--trace-layer-major")
    if recurrence is not None or service_mask is not None:
        require(not trace and sweep is None and arm=="Q" and case in ("agent","prose","code"),
                "prefill service")
        if service_mask is not None:
            require(recurrence is None and service_mask in (0, 1, 2, 3, 4, 5), "isolated QSA service")
            extra["STRATA_QWEN4_PREFILL_QSA"] = str(service_mask)
        else:
            extra.update(recurrence.settings(False))
        extra.update(STRATA_QWEN4_PREFILL_REPORT="1", STRATA_QWEN4_LM_SUBCHUNK="2048",
                     STRATA_QWEN4_LM_BALANCE="0")
    if capture is not None:
        path, audit = capture
        require(case == "code" and path == root / "session/logits" and not path.exists()
                and service_mask in (0, 1, 4, 5), "natural capture scope")
        extra["STRATA_LOGITS_DUMP"] = str(path)
        if audit:
            extra.update(STRATA_QWEN4_QSA_REPORT="1", STRATA_QWEN4_QSA_CHECK=str(int(bool(service_mask))))
    if swaps is not None:
        if capture is not None:
            require(not audit and (service_mask == 0 or (service_mask == 4 and swaps == 96)) and not timing and not exchange, "placement capture")
            extra.update(STRATA_QWEN4_DECODE_ROUTES="1", STRATA_DOORBELL_CHECK="1", STRATA_LAYER_HASH_FILE=str(path.parent / "layers"))
        else:
            require(exchange and timing, "exchange clocks")
        require(swaps in (64, 96), "exchange trial scope")
        extra["STRATA_QWEN4_BENCH_SWAPS"] = str(swaps)
    if layers is not None:
        require((case == "prose" or (case == "code" and history_fixed is not None)) and combine is not None and not timing and not trace and not res_check
                and layers == root / "session/layers" and not layers.exists(), "prose layer scope")
        extra.update(STRATA_LAYER_HASH_FILE=str(layers), STRATA_QWEN4_DECODE_ROUTES="1")
        if not conditional:
            extra["STRATA_DOORBELL_CHECK"] = "1"
    if expand is not None:
        require(type(expand) is int and 0 <= expand <= 7 and case == "code" and service_mask == 4
                and combine is True and not timing and not trace and not res_check, "expansion scope")
        extra["STRATA_QWEN4_PREFILL_EXPAND"] = str(expand)
    if res_check:
        require(combine is not None and timing and exchange, "residency observer scope")
        extra["STRATA_QWEN4_RES_CHECK"] = "1"
    if combine is not None:
        require(type(combine) is bool and arm == "Q" and not static_code
                and (case == "code" or (case in ("agent", "prose") and service_mask == 4))
                and (service_mask == 0 or (service_mask == 4 and not timing and not res_check))
                and not trace and timing == exchange
                and all(v is None for v in (pool_dep, allocation, swaps, sweep, recurrence, capture)),
                "mixed decode scope")
        if combine:
            extra["STRATA_QWEN4_DECODE_COMBINE"] = "1"
    if pool_dep is not None:
        require(pool_dep in (0, 1) and case == "code" and arm == "Q" and not static_code
                and swaps is None and not trace and service_mask is None and recurrence is None
                and sweep is None and capture is None, "pool comparison scope")
        extra["STRATA_POOL_DEP"] = str(pool_dep)
    if exchange:
        require(timing and not static_code, "adaptive timing only")
        extra["STRATA_QWEN4_DECODE_EXCHANGE"] = "1"
    if static_code:
        require(timing, "fixed interval diagnostic only")
        extra["STRATA_QWEN4_BENCH_FIXED"] = "1"
    if timing:
        mask_clock = service_mask in (0, 4) and exchange and not static_code and swaps is None
        require(case == "code" and (service_mask is None or mask_clock) and sweep is None and recurrence is None and
                arm == "Q" and not trace and capture is None, "decode scope")
        extra["STRATA_DECODE_TIMING"] = "1"
    if guard:
        require(case == "code" and arm == "Q" and service_mask == 4 and combine is True
                and expand is None and not timing and not res_check, "guard scope")
        extra.update(GUARDS[guard[0]])
        if guard[1]:
            extra["STRATA_QWEN4_RES_CHECK"] = "1"
    if cold_code:
        require(case == "code" and arm == "Q" and service_mask == 4 and combine is True
                and not trace and not timing and not res_check and not guard, "cold scope")
        extra["STRATA_QWEN4_COLD_CODE"] = "1"
        if history_fixed is None:
            extra["STRATA_QWEN4_RES_CHECK"] = "1"
    if history_fixed is not None:
        require(case == "code" and service_mask == 4 and combine is True and layers is not None
                and not guard and split_pack is None and not conditional and not timing, "history scope")
        if history_fixed:
            extra["STRATA_QWEN4_BENCH_FIXED"] = "1"
    if split_pack is not None:
        require(cold_code and case == "code" and arm == "Q" and service_mask == 4 and combine is True
                and expand is None and not trace and allocation is None, "split screen scope")
        extra["STRATA_QWEN4_SPLIT_PACK"] = str(split_pack)
    extra["STRATA_DF2_RING_LOG"] = "1"
    run(root, revision, label, cmd, 1500 if case == "prose" else 1200,
        lambda pid: inspect(pid, arm, window, trace, profile, sweep=sweep, recurrence=recurrence,
                            service_mask=service_mask, capture=capture, timing=timing, static_code=static_code, exchange=exchange, swaps=swaps, pool_dep=pool_dep, allocation=allocation, combine=combine, res_check=res_check, expand=expand, layers=layers, conditional=conditional, agent_chunk=agent_chunk, guard=guard, split_pack=split_pack, cold_code=cold_code, history_fixed=history_fixed, isolate97=isolate97),
        session_limit=(4 if capture else 1) << 30,
        PATH=benchmark_path(), PYTHONDONTWRITEBYTECODE="1",
        STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0", STRATA_QWEN4_LM_MAX_W=str(window), **extra)
    server = (folder / "server.log").read_text(errors="replace")
    slots = sweep.initial_slots if sweep is not None else 2244
    if allocation:
        slots = {"A": 2244, "B": 2447, "C": 2381, "D": 2447}[allocation]
    if split_pack is not None:
        slots = 2394
    check_slots(server, slots)
    require("prompt attention on the nvfp4 DPAS" in server, "attention")
    require(digest(profile) == expected_profile and f"profile {profile}: 10240 ranked pairs" in server,
            "initial calibrated placement")
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", server)
    require(len(free) == 1 and int(free[0]) >= (1024 if allocation else 512), ("VRAM admission", free))
    print(label, "initial slots", slots, "free MiB", free[0], "profile", expected_profile, flush=True)
    for marker in ("(res_put)", "Exception caught", "UR_RESULT_ERROR", "FATAL ", "backend failed", "SYCL exception", "the ring starts over", "OVERFLOW",
                   f"prompt chunk {agent_chunk or 4096} ->"):
        require(marker not in server, marker)
    rows = measured(folder, case, 6 if case == "agent" else runs, exact=exact)
    if sweep is not None:
        sweep.validate(server, rows, window, trace)
    elif case == "prefill":
        require(all(40960 < row["read_tokens"] - 1 <= 53248 for row in rows), "window transition")
        plans = re.findall(r"qwen4 layer-major: n=(\d+) W=(\d+) sweeps=(\d+) T_c=(\d+) r=(\w+) borrowed=(\d+) MiB",
                           server)
        if trace:
            n = rows[0]["read_tokens"] - 1
            require(len(plans) == 1 and plans[0][:5] ==
                    (str(n), str(min(n, window)), str((n + window - 1) // window), "2048", "fp32"), plans)
            print("admitted", plans[0], flush=True)
        else:
            require(not plans, "trace on clean sample")
    else:
        offered = sum(x["drafts_offered"] for x in rows)
        accept = sum(x["drafts_accepted"] for x in rows) / offered
        tg = sum(x["generated_tokens"] for x in rows) * 1000 / sum(x["decode_ms"] for x in rows)
        wall = (rows[-1]["client_interval"]["request_end_monotonic_ns"] -
                rows[0]["client_interval"]["request_begin_monotonic_ns"]) / 1e9
        print(label, "TG", round(tg, 3), "accepted", round(accept, 4), "wall", round(wall, 3),
              "code answer", rows[0]["output_sha256"] == CODE if case == "code" else "-", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("code", "agent", "prose", "window-trace", "window"))
    case = parser.parse_args().case
    revision = git("rev-parse", "HEAD")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require(git("hash-object", __file__) == git("rev-parse", "HEAD:bench/sycl/q4_dflash2/compare.py"), "screen")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-draft-" + case + "-"))
    print(root, flush=True)
    bodies = None
    durations = {}
    if case.startswith("window"):
        trace = case == "window-trace"
        order = (40960, 53248) if trace else (40960, 53248, 53248, 40960, 40960, 53248)
        for i, cap in enumerate(order):
            rows = process(root, revision, f"{i}-{cap}", "Q", "prefill", cap, trace)
            hashes = [x["request_sha256"] for x in rows]
            if bodies is None:
                bodies = hashes
            require(hashes == bodies, "unmatched prefill")
            durations.setdefault(cap, []).append([r["prompt_ms"] for r in rows])
    else:
        for i, order in enumerate(ORDERS):
            for arm in order:
                rows = process(root, revision, f"{i}-{arm}", arm, case)
                hashes = [rows[0]["request_sha256"]]
                if bodies is None:
                    bodies = hashes
                require(hashes == bodies, "unmatched first request")
                durations.setdefault(arm, []).append([sum(x["prompt_ms"] for x in rows)])
    for arm, values in durations.items():
        print("mean prompt ms", arm, list(map(statistics.mean, zip(*values))), flush=True)


if __name__ == "__main__":
    main()
