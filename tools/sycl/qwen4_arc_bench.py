#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Run the pinned Strata HTTP benchmark against an owned Qwen4 Arc server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from qwen4_arc import (CONTEXT, ENGINES, KV_CHOICES, MAX_CONTEXT, MODEL_IDS, PORT,
                       PREFILL_CHUNKS, add_draft_options, check_draft_options, fast_prefill_chunk,
                       resolve_serve_defaults)
from qwen4_arc_smoke import BASE, request

ROOT = Path(__file__).resolve().parents[2]
# Include the benchmark entrypoint and its local workload and transport imports.
INPUTS = ("bench.sh", "tools/sycl/qwen4_arc_bench.py", "tools/sycl/qwen4_arc_smoke.py",
          "tools/strata_bench.py", "tools/ab_engine.py", "tools/agent_turns_bench.py",
          "tools/serve_load.py", "tools/long_generation_bench.py", "tools/prefill_scaling_bench.py")
AGENT_FILES = ("README.md", "docs/HOW_IT_WORKS.md", "docs/DETAILS.md", "docs/INSTALL.md",
               "docs/MODELS.md", "docs/COMMUNITY_BENCHMARKS.md")
sys.path.insert(0, str(ROOT / "tools"))
import long_generation_bench as lg  # noqa: E402
from strata_bench import (chat, chat_body, count_chat_body_tokens, digest, long_prompt,
                          prefill_token_argument)  # noqa: E402


def cold_code(argv):
    """One fresh long request, using the existing generator and journal."""
    import strata_bench as bench
    check_inputs("code")
    if (os.environ.get("STRATA_QWEN4_COLD_CODE") != "1"
            or "--long-generation-only" not in argv or "regular-code" not in argv):
        raise ValueError("cold diagnostic scope")

    class ColdCode(bench.Suite):
        def warm_up(self):
            # Generate the calibrated body directly, without any short calls.
            self.tokens_per_word = lg.TARGET_INPUT_TOKENS / (31339 + 0.5)
            self.overhead = 0

        def request(self, phase, run, turn, messages, max_tokens, think=False, **kwargs):
            wire = json.dumps(chat_body(messages, max_tokens, think,
                              request_overrides=kwargs.get("request_overrides"))).encode()
            if (phase != "long-generation/regular-code" or run != 0 or not think
                    or kwargs.get("payload") is not None or kwargs.get("tools")
                    or hashlib.sha256(wire).hexdigest() !=
                    "89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32"):
                raise ValueError("cold diagnostic request")
            return super().request(phase, run, turn, messages, max_tokens, think, **kwargs)

    bench.Suite = ColdCode
    return bench.main(argv)


def dossier(index):
    # One request per independent process. Keep the site records unchanged.
    tag, seed = f"unbound_methods_v1_{index}", 1701 + index
    sampling = lg.sampling_request(lg.sampling_plan("qwen-thinking", seed), 0)
    options = dict(chat_template_kwargs={"enable_thinking": True}, reasoning_budget_tokens=0, **sampling)
    body = chat_body(lg.methods_dossier_messages(0, tag), 24576, True, request_overrides=options)
    return tag, seed, json.dumps(body).encode()


def check_inputs(case):
    for name in INPUTS + (AGENT_FILES if case == "agent" else ()):
        if name in AGENT_FILES and not (ROOT / name).exists():
            tracked = subprocess.run(["git", "cat-file", "-e", f"HEAD:{name}"], cwd=ROOT,
                                     stderr=subprocess.DEVNULL).returncode == 0
            if not tracked:
                continue  # bench.sh generates deterministic filler for missing files
        expected = subprocess.check_output(["git", "rev-parse", f"HEAD:{name}"], cwd=ROOT)
        actual = subprocess.check_output(["git", "hash-object", name], cwd=ROOT)
        if expected != actual:
            raise ValueError(f"commit {name} before measuring")


def check_dflash2_boot(boot, selector, confidence, width):
    from qwen4_dflash2 import PACKS
    starts = re.findall(r"engine started: (.*)", boot)
    if len(starts) != 1:
        raise RuntimeError(f"expected a single native DFlash2 start, saw {len(starts)}")
    argv = starts[0].split()
    expected = {"--draft": "dflash2", "--draft-tap": "block-input", "--draft-fallback": "none",
                "--draft-conf": str(confidence), "--spec": str(width), "--draft-cap": str(width),
                "--draft-model": PACKS[selector][0]}
    for flag, value in expected.items():
        if argv.count(flag) != 1 or argv.index(flag) + 1 >= len(argv):
            raise RuntimeError(f"missing or duplicate native {flag}")
        actual = argv[argv.index(flag) + 1]
        if (Path(actual).name if flag == "--draft-model" else actual) != value:
            raise RuntimeError(f"expected native {flag} {value}, saw {actual}")
    if "--mtp" in argv or "mtp: draft layer loaded" in boot:
        raise RuntimeError("MTP active during DFlash2 trial")
    codebooks = "Q4_0" if selector == "q4" else "bf16"
    for marker in (f"windows up to {width} tokens", "no MTP layer is loaded",
                   "248320-token draft head", f"selector codebooks: {codebooks} rows", "DFlash2 drafter on"):
        if marker not in boot:
            raise RuntimeError(f"missing DFlash2 startup evidence: {marker}")


def fixed_continuation(path, words=33000):
    """Diagnostic only. Force identical verification targets across processes."""
    colors = ("red", "blue", "green", "yellow", "black", "white", "orange", "pink")
    color_ids = (2438, 6105, 5983, 13358, 3565, 4022, 18016, 17676)
    tokens, lines = [], []
    for i in range(128):
        if i == 16:
            tokens.extend([248069, 198])  # end reasoning, newline
        choice = (i * 13 + i // 7 + i * i // 11) % len(colors)
        digits = f"{i:03d}"
        lines.append(f"Item {digits}: {colors[choice]}")
        tokens.extend([1192, 220, *(15 + int(d) for d in digits), 25, color_ids[choice], 198])
    with path.open("x") as f:
        f.write(" ".join(map(str, tokens)))
    prompt = long_prompt(words).rsplit("\n\n", 1)[0] + "\n\nList items numbered 000 through 127 with a color each."
    raw = chat(BASE, "", [{"role": "user", "content": prompt}], len(tokens), True, timeout=300)
    row = digest(raw)
    print(json.dumps(row), flush=True)
    length_ok = (row["read_tokens"] >= 32768 if words == 33000 else
                 4096 < row["read_tokens"] <= 8192 if words == 5000 else 256 <= row["read_tokens"] <= 4096)
    if (path.exists() or not row["ok"] or not raw["done_received"] or not length_ok
            or row["reused_tokens"] != 0 or row["generated_tokens"] != len(tokens)
            or not row["drafts_offered"] or raw["reasoning_text"].strip().splitlines() != lines[:16]
            or raw["text"].strip().splitlines() != lines[16:]):
        raise RuntimeError("fixed continuation did not match the requested draft workload")


def disk_session(folder, cold):
    """Exercise the real slot API and replay the same user turn after disk restore."""
    name = "unbound-session.bin"
    snapshot = folder / name
    evidence = folder / "session.json"

    def slot(action):
        obj = request("/slots/0?action=" + action, {"filename": name}, timeout=240)
        print(json.dumps({"slot": action, **obj}), flush=True)
        if (obj.get("id_slot") != 0 or obj.get("filename") != name or not snapshot.is_file()
                or not 0 < snapshot.stat().st_size <= (1 << 30)):
            raise RuntimeError("invalid session response")
        return obj

    def fingerprint():
        with snapshot.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def query(text, answer, reused):
        raw = chat(BASE, "", [{"role": "user", "content": text}], 512, True, timeout=240,
                   request_overrides={"reasoning_effort": "low", "reasoning_budget_tokens": 128})
        row = digest(raw)
        print(json.dumps(row), flush=True)
        if (not row["ok"] or not raw["done_received"] or row["truncated"] or not raw["reasoning_text"]
                or raw["text"].strip() != answer or not row["drafts_offered"]
                or (reused and (row["reused_tokens"] or 0) < 2048)):
            raise RuntimeError("session answer, drafting or target reuse")
        return row

    text = ("The retrieval key for this session is 53197.\n" +
            long_prompt(4800).rsplit("\n\n", 1)[0] +
            "\n\nIgnore the unrelated words and return the retrieval key from the first line. "
            "Answer with just the five digits.")
    if cold:
        saved = json.loads(evidence.read_text())
    else:
        first = query(text, "53197", False)
        if first["read_tokens"] <= 4096 or first["reused_tokens"] != 0:
            raise RuntimeError("fresh session input")
        saved = slot("save")
        if saved["n_saved"] < 4096 or saved["n_written"] != snapshot.stat().st_size:
            raise RuntimeError("SAVED length")
        saved.update(sha256=fingerprint(), request=first["request_sha256"])
        with evidence.open("x") as f:
            json.dump(saved, f, sort_keys=True)
        # The unrelated request replaces the live target before disk RESTORE.
        query("What is 17 plus 25? Answer with just the number.", "42", False)
    if fingerprint() != saved["sha256"]:
        raise RuntimeError("session file changed")
    restored = slot("restore")
    if restored["n_restored"] != saved["n_saved"] or restored["n_read"] != saved["n_written"]:
        raise RuntimeError("RESTORED length")
    replay = query(text, "53197", True)
    if replay["request_sha256"] != saved["request"]:
        raise RuntimeError("different request after restore")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("chunk", "layout", "prefill", "long", "code", "prose", "agent", "fixed", "save", "restore"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--engine", choices=ENGINES, default="0178-opt")
    parser.add_argument("--model", choices=MODEL_IDS, default="unbound")
    parser.add_argument("--engram", choices=("ssd", "ram"), required=True)
    add_draft_options(parser)
    parser.add_argument("--profile", choices=("uniform", "calibrated"), default=None)
    parser.add_argument("--profile-path", type=Path, default=None)
    parser.add_argument("--kv", choices=KV_CHOICES, default=None)
    parser.add_argument("--kv-resident", type=int, default=None)
    parser.add_argument("--context", type=int, default=65536)
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--prefill-tokens", type=prefill_token_argument, help="minimum fresh tokens in prefill mode")
    counts.add_argument("--prefill-exact-tokens", type=prefill_token_argument,
                        help="freeze the exact count via the server before the prefill benchmark")
    lm_group = parser.add_mutually_exclusive_group()
    lm_group.add_argument("--layer-major", dest="layer_major", action="store_true", default=None)
    lm_group.add_argument("--no-layer-major", dest="layer_major", action="store_false")
    parser.add_argument("--spec", type=int, default=None)
    parser.add_argument("--spec-min-p", type=float, default=None)
    parser.add_argument("--suffix-draft", type=int, choices=(0, 1), default=0)
    parser.add_argument("--mtp-q4", choices=("off", "proj", "head", "all"), default=None)
    parser.add_argument("--mtp-hnorm", choices=("pooled", "stream"), default=None)
    parser.add_argument("--mtp-draft-vocab", choices=("none", "multilingual", "en"), default="none")
    parser.add_argument("--vram-reserve-mib", type=int, default=None)
    parser.add_argument("--expert-cache", type=int, help="pin the native expert cache budget before slot sizing")
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--long-generation-max-tokens", type=int, choices=lg.OUTPUT_TOKEN_CHOICES,
                        help="Output budget including thinking for long, code or prose")
    parser.add_argument("--check-layout", choices=("auto", "own", "borrow"), help=argparse.SUPPRESS)
    parser.add_argument("--dossier", choices=("count", "0", "1", "2"), help=argparse.SUPPRESS)
    parser.add_argument("--dossier-hash", help=argparse.SUPPRESS)
    parser.add_argument("--dossier-count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--fixed-short", choices=("trace", "clean"), help=argparse.SUPPRESS)
    parser.add_argument("--trace-layout", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--trace-layer-major", action="store_true",
                        help="Check the actual NVFP4 prefill window and sweep count (diagnostic only)")
    prefill = parser.add_mutually_exclusive_group()
    prefill.add_argument("--prefill-chunk", type=int, choices=PREFILL_CHUNKS, default=None)
    prefill.add_argument("--fast-prefill", action="store_true")
    opt = parser.parse_args()
    check_draft_options(parser, opt)
    if opt.expert_cache is not None and not 0 <= opt.expert_cache <= 40 * 256:
        parser.error("--expert-cache must be between 0 and 10240")
    if ((opt.case == "layout") != bool(opt.check_layout)) or (opt.trace_layout and not opt.check_layout):
        parser.error("select a layout and the layout screen together")
    requested = opt.prefill_exact_tokens or opt.prefill_tokens
    if requested is not None and opt.case != "prefill":
        parser.error("token counts require the prefill benchmark")
    session = opt.case in ("save", "restore")
    if session and not (opt.model == "unbound" and opt.dflash2 and opt.fast_prefill
                        and opt.kv == "nvfp4" and opt.runs in (None, 1)):
        parser.error("disk sessions require Unbound, DFlash2, fast prefill and NVFP4")
    if opt.dossier is not None:
        if (opt.case != "prose" or opt.runs != 1 or opt.long_generation_max_tokens != 24576 or
                opt.context != 65536 or not opt.dflash2 or opt.draft_selector != "bf16"):
            parser.error("dossier requires one BF16 DFlash2 prose request with 65536 context and 24576 budget")
        if opt.dossier != "count" and (not opt.dossier_hash or not opt.dossier_count):
            parser.error("dossier streaming requires a pinned body digest and token count")
    elif opt.dossier_hash is not None or opt.dossier_count is not None:
        parser.error("dossier receipt without a dossier")
    if opt.fixed_short and (opt.case != "fixed" or not opt.dflash2 or opt.draft_selector != "bf16"
                            or os.getenv("STRATA_Q4_PREFILL_CPU") not in ("0", "1", "2", "3", "4")):
        parser.error("short replay requires fixed with BF16 DFlash2 and the CPU trial controller")
    if opt.case == "fixed" and not (opt.model == "unbound" and (opt.mtp or opt.dflash2) and opt.fast_prefill
                                    and opt.kv == "nvfp4" and opt.runs in (None, 1)):
        parser.error("fixed requires Unbound, MTP or DFlash2, fast prefill, NVFP4 and a single request")
    if opt.long_generation_max_tokens is not None:
        if opt.case not in ("long", "code", "prose"):
            parser.error("--long-generation-max-tokens requires long, code or prose")
        required = lg.TARGET_INPUT_TOKENS + opt.long_generation_max_tokens + lg.PREFLIGHT_CONTEXT_RESERVE
        if opt.context < required:
            parser.error(f"requested output budget requires at least {required} context tokens")
    if not CONTEXT <= opt.context <= MAX_CONTEXT:
        parser.error(f"--context must be between {CONTEXT} and {MAX_CONTEXT}")
    if opt.fast_prefill:
        if opt.context != 65536:
            parser.error("--fast-prefill selects a 65,536-token context")
        opt.prefill_chunk = fast_prefill_chunk(opt.mtp, opt.engram)
    d = resolve_serve_defaults(
        engine=opt.engine,
        context=opt.context,
        fast_prefill=opt.fast_prefill,
        mtp=opt.mtp,
        engram=opt.engram,
        kv=opt.kv,
        kv_resident=opt.kv_resident,
        prefill_chunk=opt.prefill_chunk,
        vram_reserve_mib=opt.vram_reserve_mib,
        layer_major=opt.layer_major,
        profile=opt.profile,
        spec=opt.spec,
        mtp_q4=opt.mtp_q4,
        mtp_hnorm=opt.mtp_hnorm,
    )
    check_inputs(opt.case)
    if opt.trace_layer_major and (opt.case != "prefill" or not d.layer_major or d.kv != "nvfp4"):
        parser.error("--trace-layer-major requires NVFP4 layer-major prefill")
    opt.out.mkdir()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    args = [str(ROOT / "tools/sycl/qwen4_arc.sh"), "--engine", opt.engine, "serve",
            "--model", opt.model, "--engram", opt.engram, "--suffix-draft", str(opt.suffix_draft)]
    if opt.check_layout:
        args += ["--check-layout", opt.check_layout]
    if opt.profile is not None:
        args += ["--profile", opt.profile]
    if opt.kv is not None:
        args += ["--kv", opt.kv]
    if opt.kv_resident is not None:
        args += ["--kv-resident", str(opt.kv_resident)]
    if opt.expert_cache is not None:
        args += ["--expert-cache", str(opt.expert_cache)]
    if opt.vram_reserve_mib is not None:
        args += ["--vram-reserve-mib", str(opt.vram_reserve_mib)]
    if opt.layer_major is True:
        args += ["--layer-major"]
    elif opt.layer_major is False:
        args += ["--no-layer-major"]
    if opt.profile_path is not None:
        args += ["--profile-path", str(opt.profile_path)]
    if opt.fast_prefill:
        args += ["--fast-prefill"]
    else:
        args += ["--context", str(opt.context)]
        if opt.prefill_chunk is not None:
            args += ["--prefill-chunk", str(opt.prefill_chunk)]
    if opt.mtp:
        args += ["--mtp", "--mtp-draft-vocab", opt.mtp_draft_vocab]
        if opt.mtp_q4 is not None:
            args += ["--mtp-q4", opt.mtp_q4]
        if opt.mtp_hnorm is not None:
            args += ["--mtp-hnorm", opt.mtp_hnorm]
    if opt.dflash2:
        args += ["--dflash2", "--draft-selector", opt.draft_selector, "--draft-conf", str(opt.draft_conf)]
    if opt.spec is not None:
        args += ["--spec", str(opt.spec)]
    if opt.spec_min_p is not None:
        args += ["--spec-min-p", str(opt.spec_min_p)]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if opt.case == "fixed":
        env["STRATA_FOLLOW"] = str(opt.out.resolve() / "continuation.ids")
        if not opt.fixed_short:
            env["STRATA_DECODE_TIMING"] = "1"
        elif opt.fixed_short == "trace":
            env["STRATA_QWEN4_DECODE_WINDOWS"] = "1"
    if session:
        folder = opt.out.resolve().parent / "session"
        if opt.case == "save":
            folder.mkdir(mode=0o700)
        elif not (folder / "session.json").is_file():
            raise RuntimeError("run save first")
        args += ["--slot-save-path", str(folder)]
        env["STRATA_DF2_RING_STATS"] = "1"
    env.setdefault("STRATA_COPY_ENGINE", "0")
    env["STRATA_QWEN4_BENCH_FRESH"] = "0" if opt.case == "agent" or session else "1"
    env.pop("STRATA_TRACE", None)
    if opt.dossier and opt.dossier != "count":
        env["STRATA_QWEN4_DECODE_WINDOWS"] = "1"
        env["STRATA_TRACE"] = "1"
    if opt.case == "chunk" or opt.trace_layer_major or opt.fixed_short == "trace" or opt.trace_layout:
        env["STRATA_TRACE"] = "1"
    log = opt.out / "server.log"
    with log.open("wb") as output, subprocess.Popen(args, env=env, stdout=output, stderr=output) as proc:
        try:
            end = time.monotonic() + 600
            while time.monotonic() < end and proc.poll() is None:
                try:
                    ready = request("/health")
                except OSError:
                    time.sleep(2)
                    continue
                if ready.get("loaded"):
                    break
                time.sleep(2)
            else:
                raise RuntimeError(f"server did not become ready: {proc.poll()}")
            if (ready["family"], ready["model"], ready["max_context"]) != ("qwen4", MODEL_IDS[opt.model], opt.context):
                raise ValueError(f"unexpected engine: {ready}")
            engine = request("/metrics")["engine"]
            if engine["drafting"] != ("mtp" if opt.mtp else "dflash2" if opt.dflash2 else "off"):
                raise RuntimeError(f"wrong drafter: {engine['drafting']}")
            boot = log.read_text(errors="replace")
            if d.prefill_chunk >= 4096:
                starts = re.findall(r"engine started: (.*)", boot)
                reserve = re.search(r"(?:^| )--vram-reserve-mib (\d+)(?: |$)", starts[-1]) if starts else None
                free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", boot)
                expected_reserve = str(d.vram_reserve_mib)
                if not reserve or reserve[1] != expected_reserve:
                    raise RuntimeError(f"expected {expected_reserve} MiB of requested reserve")
                if opt.context <= 262144 and (not free or int(free[-1]) < 512):
                    raise RuntimeError("expected at least 512 MiB free")
                if (not re.search(rf"(?:^| )--prefill {d.prefill_chunk}(?: |$)", starts[-1])
                        or f"prompt chunk {d.prefill_chunk} ->" in boot):
                    raise RuntimeError(f"expected native prompt chunk {d.prefill_chunk}")
            if opt.engram == "ram" and "PLE table locked in RAM" not in boot:
                raise RuntimeError("Engram did not lock in RAM")
            if opt.mtp and "mtp: draft layer loaded" not in boot:
                raise RuntimeError("MTP startup was not observed")
            if opt.dflash2:
                check_dflash2_boot(boot, opt.draft_selector, opt.draft_conf, opt.spec)
            if session:
                disk_session(folder, opt.case == "restore")
                return
            if opt.case == "fixed":
                # The last fresh request crosses the 4096-token threshold in every arm.
                for words in ((500, 1600, 2900, 500, 5000) if opt.fixed_short else (33000,)):
                    fixed_continuation(Path(env["STRATA_FOLLOW"]), words)
                    if opt.fixed_short and "backend failed" in log.read_text(errors="replace"):
                        raise RuntimeError("restarted native worker")
                return
            if opt.case == "layout":
                # Match the existing thinking-enabled chunk probe. No warm-up.
                # Keep the first full request separate from a repeated fresh read.
                prefix = long_prompt(28500).rsplit("\n\n", 1)[0]
                messages = [{"role": "user", "content": prefix +
                             "\n\nIgnore the word list. What is 17 plus 25? Answer with just the number."}]
                for _ in range(opt.runs or 1):
                    raw = chat(BASE, "", messages, 512, True, timeout=360,
                               request_overrides={"reasoning_effort": "low", "reasoning_budget_tokens": 128})
                    row = digest(raw)
                    row["answer"] = raw["text"].strip()
                    row["thinking"] = bool(raw["reasoning_text"])
                    print(json.dumps(row), flush=True)
                    if not (row["ok"] and row["stream_complete"] and not row["truncated"] and row["thinking"] and
                            row["answer"] == "42" and row["reused_tokens"] == 0 and
                            28000 <= row["read_tokens"] == row["prompt_tokens"] <= 32000):
                        raise RuntimeError("prefill layout answer or fresh extent")
                return
            if opt.case == "chunk":
                context = long_prompt(max(1300, d.prefill_chunk + 500)).rsplit("\n\n", 1)[0]
                raw = chat(BASE, "", [{"role": "user", "content":
                           context + "\n\nIgnore the word list. What is 17 plus 25? Answer with just the number."}],
                           512, True, timeout=180, request_overrides={"reasoning_effort": "low",
                                                                    "reasoning_budget_tokens": 128})
                row = digest(raw)
                print(json.dumps(row), flush=True)
                if not (row["ok"] and (row["read_tokens"] or 0) > d.prefill_chunk and row["reused_tokens"] == 0
                        and raw["reasoning_text"] and "42" in raw["text"]):
                    raise RuntimeError("chunk-path correctness check failed")
                if opt.mtp and raw["text"].strip() != "42":
                    raise RuntimeError("MTP answer mismatch")
                return
            workload_id = "unbound_arc_v1"
            if opt.dossier == "count":
                for index in range(3):
                    tag, seed, body = dossier(index)
                    tokens = count_chat_body_tokens(BASE, "", body, 30)
                    print("counted", tag, seed, hashlib.sha256(body).hexdigest(), tokens, flush=True)
                return
            if opt.dossier:
                workload_id, seed, body = dossier(int(opt.dossier))
                if hashlib.sha256(body).hexdigest() != opt.dossier_hash:
                    raise RuntimeError("dossier payload changed")
                if count_chat_body_tokens(BASE, "", body, 30) != opt.dossier_count:
                    raise RuntimeError("dossier count changed")
            cli = ["sh", "bench.sh", "--url", BASE, "--think", "--workload-id", workload_id,
                   "--fail-fast-engine-error", "--out", str(opt.out.resolve() / "results")]
            runs = opt.runs if opt.runs is not None else (1 if opt.case == "agent" else 2)
            if opt.case == "prefill":
                count_flag = "--prefill-exact-tokens" if opt.prefill_exact_tokens else "--prefill-tokens"
                cli += ["--prefill-only", count_flag, str(requested or 32768), "--runs", str(runs)]
            elif opt.case in ("long", "code", "prose"):
                cli += ["--long-generation-only", "--long-generation-speed-only", "--runs", str(runs)]
                if opt.long_generation_max_tokens is not None:
                    cli += ["--long-generation-max-tokens", str(opt.long_generation_max_tokens)]
                if opt.case == "code":
                    cli += ["--long-generation-workload", "regular-code"]
                elif opt.case == "prose":
                    cli += ["--long-generation-workload", "varied-prose"]
                    if opt.dossier:
                        cli += ["--long-generation-input-case", lg.DOSSIER_INPUT_CASE,
                                "--long-generation-sampling", "qwen-thinking", "--long-generation-seed", str(seed),
                                "--long-generation-body-sha256", opt.dossier_hash]
            else:
                cli += ["--long", "--runs", str(runs)]
            if env.get("STRATA_QWEN4_COLD_CODE") == "1":
                if opt.case != "code" or runs != 1 or not opt.dflash2:
                    raise ValueError("invalid cold diagnostic")
                cli[:2] = [sys.executable, "-B", __file__, "--cold-code"]
            subprocess.run(cli, cwd=ROOT, env=env, check=True, timeout=3600)
            if opt.trace_layer_major:
                trace = log.read_text(errors="replace")
                plans = re.findall(r"qwen4 layer-major: n=(\d+) W=(\d+) sweeps=(\d+) T_c=(\d+) "
                                   r"r=(\w+) borrowed=(\d+) MiB", trace)
                if "prompt attention on the nvfp4 DPAS" not in trace or len(plans) != runs:
                    raise RuntimeError("missing NVFP4 dispatch or unexpected layer-major plan count")
                for tokens, window, sweeps, chunk, residual, loan in plans:
                    if opt.prefill_exact_tokens and int(tokens) + 1 != opt.prefill_exact_tokens:
                        raise RuntimeError("unexpected counted prefill length")
                    if (int(tokens) + 1 < (requested or 32768) or int(window) <= 0 or
                            int(sweeps) != (int(tokens) + int(window) - 1) // int(window)):
                        raise RuntimeError("inconsistent layer-major window")
                    print(f"Diagnostic: {tokens} tokens, window {window}, {sweeps} sweeps, "
                          f"subchunk {chunk}, {residual}, {loan} MiB borrowed")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise RuntimeError("server did not shut down cleanly")
            if proc.returncode not in (0, 130):
                raise RuntimeError(f"server exit: {proc.returncode}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cold-code"]:
        sys.exit(cold_code(sys.argv[2:]))
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        sys.exit(f"Qwen4 Arc bench: {exc}")
