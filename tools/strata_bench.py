#!/usr/bin/env python3
"""One command that measures this Strata install the way it is used, and writes a report you can share.

    BENCH.bat                      (Windows)        ./bench.sh        (Linux)        python tools/strata_bench.py

It starts the server with your existing settings (the newest strata-*.json of this folder, or --config FILE), or uses
the one already running (it checks the config's port, or --url http://host:port), and sends a fixed suite through the
real HTTP API, three runs each, medians reported:

  1. chat       three short questions (about 100 tokens out): decode tok/s and time to first token
  2. 4K prompt  a prompt of about 4,096 tokens: prompt tok/s and time to first token (fresh every run: no cache help)
  3. 16K prompt the same at about 16,384 tokens (skipped when the context is smaller)
  4. agent      a coding-agent style session: system prompt + four tools, then five turns, each adding about 1,500 words
                of a file to the conversation and continuing from the model's own earlier replies - how many prompt
                tokens the conversation cache reused, how many had to be read again, time to first token per turn
  5. --clients N   N requests at once (the server needs --batch for them to run together): total tok/s, p50/p95 latency
  6. --long 32K    the same prompt test at about 32,768 tokens
  7. --long-generation  two >=32K-input, >=1024-output MTP workloads (default 16384 output, thinking on)

Speeds are the engine's own timings (the `timings` of the answer: prompt_per_second, predicted_per_second); time to first
token and latency are measured by this client.  Thinking is off for the suite (--think turns it on), so the answers are
short and the runs comparable.  The default run takes about 3-10 minutes after the model has loaded (the slower the card, the longer).

The result goes to bench/results/<date>-community-<gpu>-<model>/ : README.md in the format of
docs/COMMUNITY_BENCHMARKS.md, results.json (every request) and an engine log excerpt.  Home folders, user and host names,
IP addresses and API keys are replaced by placeholders before anything is written; read it once before you share it.
`--compare <older results folder>` prints the two side by side.  Standard library only.
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import hashlib
import json
import os
import platform
import re
import select
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_engine import PROMPTS, long_prompt          # noqa: E402  the same three short questions and word list
from agent_turns_bench import SYSTEM, TOOLS         # noqa: E402  the same agent system prompt and tool list
import serve_load                                   # noqa: E402  the burst client for --clients
import long_generation_bench as long_generation     # noqa: E402
import prefill_scaling_bench as prefill_scaling     # noqa: E402

SCHEMA = 2
CHAT_MAX_TOKENS = 100
LONG_MAX_TOKENS = 24
PREFILL_TOKEN_BOUNDS = (32768, 131072)
PREFILL_CONTEXT_RESERVE = LONG_MAX_TOKENS + 256
PREFILL_EXACT_MAX_TOKENS = 262144 - PREFILL_CONTEXT_RESERVE


def validate_prefill_tokens(value, *, short_diagnostic=False, exact=False):
    lower = 1024 if short_diagnostic else PREFILL_TOKEN_BOUNDS[0]
    upper = PREFILL_EXACT_MAX_TOKENS if exact else PREFILL_TOKEN_BOUNDS[1]
    if type(value) is not int or not lower <= value <= upper:
        mode = 'exact count' if exact else 'minimum'
        raise ValueError(f'prefill {mode} must be an integer from {lower} through {upper}')
    return value


def prefill_token_argument(text):
    return validate_prefill_tokens(int(text))
AGENT_MAX_TOKENS = 64
AGENT_THINK_MAX_TOKENS = 8192
AGENT_TURNS = 5
AGENT_WORDS = 1500
AGENT_MIN_CONTEXT = 10240      # the last turn of the session holds about 10K tokens
BURST_MAX_TOKENS = 128


# --------------------------------------------------------------------------------------------------------- redaction
def redactor(extra: list[str] = (), key: str = ""):
    """-> f(text) -> text with this machine's home folders, user and host names, the Strata folder, IP addresses and the
    API key replaced.  Applied to everything that is written or printed from the server's or the machine's own text."""
    subs: list[tuple[re.Pattern, str]] = []

    def add(value, label, word=False):
        if value and len(str(value)) >= 4:
            v = str(value)
            for form in sorted({v, v.replace("\\", "/"), v.replace("/", "\\")}, key=len, reverse=True):
                pat = re.escape(form)
                subs.append((re.compile(r"(?<![\w-])" + pat + r"(?![\w-])" if word else pat, re.I), label))

    add(ROOT, "<strata>")
    add(Path.home(), "<home>")
    add(tempfile.gettempdir(), "<tmp>")
    try:
        add(getpass.getuser(), "<user>", True)
    except Exception:                                   # noqa: BLE001
        pass
    add(socket.gethostname(), "<host>", True)
    add(platform.node(), "<host>", True)
    for x in extra:
        add(x, "<private>", True)
    add(key, "<key>")
    subs.sort(key=lambda p: -len(p[0].pattern))
    path_user = re.compile(r"(?i)([A-Za-z]:)?([\\/])(Users|home)([\\/])(?!<)[^\\/\s\"':;,]+")
    ip4 = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|169\.254)\.\d{1,3}\.\d{1,3}\b")
    bearer = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")

    def f(text):
        if not isinstance(text, str):
            return text
        for pat, label in subs:
            text = pat.sub(label, text)
        text = path_user.sub(lambda m: f"{m.group(1) or ''}{m.group(2)}{m.group(3)}{m.group(4)}<user>", text)
        text = bearer.sub(r"\1<key>", text)
        return ip4.sub("<ip>", text)
    return f


def redact_obj(obj, red):
    if isinstance(obj, dict):
        return {red(k) if isinstance(k, str) else k: redact_obj(v, red) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v, red) for v in obj]
    return red(obj) if isinstance(obj, str) else obj


# ---------------------------------------------------------------------------------------------------------- HTTP
def http_json(base: str, path: str, key: str = "", timeout: float = 20):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + key} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def try_json(base, path, key="", timeout=20):
    try:
        return http_json(base, path, key, timeout)
    except Exception:                                   # noqa: BLE001
        return None


def chat_body(messages, max_tokens, think=False, tools=None, request_overrides=None):
    body = {"model": "strata", "stream": True, "max_tokens": max_tokens, "temperature": 0, "messages": messages}
    if tools:
        body["tools"] = tools
    if think:
        body["chat_template_kwargs"] = {"enable_thinking": True, "preserve_thinking": True}
        body["reasoning_budget_tokens"] = 0
        body["reasoning_effort"] = "xhigh"
    if not think:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if request_overrides:
        body.update(request_overrides)
    return body


def chat(base: str, key: str, messages: list, max_tokens: int, think: bool = False, tools=None, timeout: float = 3600,
         request_overrides=None, *, payload=None) -> dict:
    """One streamed chat request -> {first, total, text, usage, timings, err}.  `first` is the seconds to the first
    non-empty content or reasoning piece (keep-alives and empty deltas ignored)."""
    if payload is None:
        payload = json.dumps(chat_body(messages, max_tokens, think, tools, request_overrides)).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + key} if key else {})})
    request_begin_monotonic_ns = time.monotonic_ns()
    t0 = time.perf_counter()
    first_output_monotonic_ns = None
    first, text, usage, timings, err, pieces = None, [], None, None, None, 0
    reasoning, finish_reason, done_received = [], None, False
    interrupted = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    done_received = True
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    err = "malformed SSE JSON"
                    break
                if j.get("error"):
                    err = str(j["error"])[:300]
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch["finish_reason"]
                    piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                    if piece:
                        if first is None:
                            first = time.perf_counter() - t0
                            first_output_monotonic_ns = time.monotonic_ns()
                        pieces += 1
                        text.append(dl.get("content") or "")
                        reasoning.append(dl.get("reasoning_content") or "")
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
    except (KeyboardInterrupt, SystemExit) as e:
        interrupted = e
        err = repr(e)[:300]
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:                              # noqa: BLE001
        err = repr(e)[:300]
    total = time.perf_counter() - t0
    return {"first": first, "total": total, "text": "".join(text), "usage": usage, "timings": timings, "err": err,
            "pieces": pieces, "reasoning_text": "".join(reasoning), "finish_reason": finish_reason,
            "done_received": done_received, "_interrupted": interrupted, "request_sha256": hashlib.sha256(payload).hexdigest(),
            "client_interval": dict(request_begin_monotonic_ns=request_begin_monotonic_ns,
                first_output_monotonic_ns=first_output_monotonic_ns,
                request_end_monotonic_ns=time.monotonic_ns())}


def count_chat_tokens(base, key, messages, timeout):
    """Count the exact prefill-only body through the fork's count-only extension."""
    return count_chat_body_tokens(base, key, chat_body(messages, LONG_MAX_TOKENS, True), timeout)


def count_chat_body_tokens(base, key, body, timeout):
    """Count a final wire body without dropping its template overrides or output cap."""
    req = urllib.request.Request(base+'/v1/chat/completions/count_tokens',
        data=body if isinstance(body, bytes) else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json',
            **({'Authorization': 'Bearer '+key} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        value = json.load(reply).get('input_tokens')
    if type(value) is not int or value <= 0:
        raise ValueError('count-only endpoint did not return a positive integer input_tokens')
    return value


def digest(r: dict) -> dict:
    """The numbers of one request, the engine's own where it reported them."""
    u, t = r.get("usage") or {}, r.get("timings") or {}
    gen = u["completion_tokens"] if u.get("completion_tokens") is not None else (r.get("pieces") or 0)
    prompt_tokens = u.get("prompt_tokens")
    usage_complete = (type(u.get("completion_tokens")) is int and u["completion_tokens"] > 0
                      and type(prompt_tokens) is int and prompt_tokens > 0)
    stream_complete = bool(r.get("done_received") and r.get("finish_reason") in ("stop", "length"))
    error = r.get("err")
    if error is None and not (usage_complete and stream_complete):
        error = "incomplete SSE response or missing token usage"
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = t.get("cache_n")
    read = t.get("prompt_n")
    if read is None and prompt_tokens is not None and cached is not None:
        read = prompt_tokens - cached
    dec, dsrc = t.get("predicted_per_second"), "engine"
    if dec is None and usage_complete and r.get("first") is not None and gen > 1 and r["total"] > r["first"]:
        dec, dsrc = round((gen - 1) / (r["total"] - r["first"]), 1), "client"
    pp, psrc = t.get("prompt_per_second"), "engine"
    if pp is None:
        pp, psrc = None, None
    return {"ok": error is None and r.get("first") is not None,
            "err": error, "ttft_s": None if r.get("first") is None else round(r["first"], 3),
            "total_s": round(r["total"], 3), "prompt_tokens": prompt_tokens, "reused_tokens": cached,
            "read_tokens": read, "generated_tokens": gen, "prompt_tps": pp, "prompt_tps_source": psrc,
            "decode_tps": dec, "decode_tps_source": dsrc if dec is not None else None,
            "prompt_ms": t.get("prompt_ms"), "decode_ms": t.get("predicted_ms"),
            "drafts_offered": t.get("draft_n"), "drafts_accepted": t.get("draft_n_accepted"),
            "finish_reason": r.get("finish_reason"), "request_sha256": r.get("request_sha256"),
            "stream_complete": stream_complete, "truncated": r.get("finish_reason") == "length",
            "generated_tokens_source": "usage" if u.get("completion_tokens") is not None else "stream_pieces",
            "client_interval": r.get("client_interval")}


# ----------------------------------------------------------------------------------------------------- statistics
def stat(values) -> dict | None:
    v = [x for x in values if isinstance(x, (int, float))]
    if not v:
        return None
    return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}


def fmt(s, digits=1, unit="") -> str:
    if not s:
        return "not measured"
    d = digits
    return f"{s['median']:.{d}f}{unit} ({s['min']:.{d}f}-{s['max']:.{d}f})"


def pctl(values, p):
    return serve_load.pct(values, p)


def agent_turn_complete(d):
    return (d.get("ok") and d.get("stream_complete") and d.get("generated_tokens_source") == "usage"
            and d.get("finish_reason") == "stop"
            and type(d.get("generated_tokens")) is int and d["generated_tokens"] > 0
            and type(d.get("prompt_tokens")) is int and d["prompt_tokens"] > 0
            and d.get("output_chars", 0) > 0)


def agent_complete(turns):
    return len(turns) == AGENT_TURNS + 1 and all(agent_turn_complete(d) for d in turns)


class RequestJournal:
    """Compact durable rows. An unfinished start/state is incomplete evidence even after SIGKILL."""
    def __init__(self, directory, red):
        self.directory, self.red = directory, red
        self.index, self.previous = 0, None
        self.lock = threading.RLock()
        self.pending = {}
        self.pending_gates, self.failed_gates = {}, []
        self.state(complete=False, terminal="running")

    def state(self, **values):
        with self.lock:
            data = {"complete": False, "qualified": False, "last_index": self.index - 1,
                    "last_sha256": self.previous, "pending": list(self.pending.values()),
                    "pending_gates": list(self.pending_gates.values()),
                    "failed_gates": self.failed_gates, **values}
            tmp = self.directory / "journal-state.tmp"
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(redact_obj(data, self.red), f, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.directory / "journal-state.json")
            # Persist the rename and journal's initial directory entry on Linux.
            if os.name == "posix":
                fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)


    def append(self, kind, phase, run=None, turn=None, **values):
        with self.lock:
            row = redact_obj({"index": self.index, "previous_sha256": self.previous,
                "kind": kind, "phase": phase, "run": run, "turn": turn, **values}, self.red)
            encoded = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            row["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
            with (self.directory / "requests.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.previous = row["sha256"]
            self.index += 1
            if kind == "start":
                self.pending[row["index"]] = {"request_index": row["index"], "phase": phase, "run": run, "turn": turn,
                    "request_sha256": row.get("request_sha256")}
                if row.get("gate_required") is True:
                    self.pending_gates[row["index"]] = self.pending[row["index"]]
            elif kind in ("result", "interrupted"):
                self.pending.pop(values.get("request_index"), None)
            elif kind == "gate":
                gate = self.pending_gates.pop(values["request_index"])
                if row["status"] == "failed":
                    self.failed_gates.append(gate)
            self.state(terminal="running")
            return row["index"]


def verify_request_journal(directory):
    """Verify the durable complete prefix and state. A truncated/stale journal is incomplete."""
    directory = Path(directory)
    previous, pending, rows, errors = None, {}, [], []
    pending_gates, failed_gates = {}, []
    try:
        for line in (directory / "requests.jsonl").read_text().splitlines():
            row = json.loads(line)
            digest = row.pop("sha256")
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if (row["index"] != len(rows) or row["previous_sha256"] != previous or
                    hashlib.sha256(canonical.encode()).hexdigest() != digest):
                raise ValueError("journal index/hash chain mismatch")
            if row["kind"] == "start":
                pending[row["index"]] = {"request_index": row["index"], "phase": row["phase"],
                    "run": row["run"], "turn": row["turn"], "request_sha256": row.get("request_sha256")}
                if "gate_required" in row and type(row["gate_required"]) is not bool:
                    raise ValueError("gate requirement must be boolean")
                if row.get("gate_required") is True:
                    pending_gates[row["index"]] = pending[row["index"]]
            elif row["kind"] in ("result", "interrupted"):
                request_index = row["request_index"]
                if request_index not in pending:
                    raise ValueError("terminal row has no pending request")
                start = pending.pop(request_index)
                if any(row[k] != start[k] for k in ("phase", "run", "turn")):
                    raise ValueError("terminal request identity mismatch")
            elif row["kind"] == "gate":
                request_index = row["request_index"]
                if request_index in pending or request_index not in pending_gates:
                    raise ValueError("gate must follow its sole request terminal row")
                gate = pending_gates.pop(request_index)
                if (any(row[k] != gate[k] for k in ("phase", "run", "turn"))
                        or row["status"] not in ("passed", "failed")):
                    raise ValueError("gate identity/status mismatch")
                if row["status"] == "failed":
                    failed_gates.append(gate)
            previous = digest
            row["sha256"] = digest
            rows.append(row)
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(repr(error))
    state = {}
    try:
        state = json.loads((directory / "journal-state.json").read_text())
        if (state["last_index"] != len(rows)-1 or state["last_sha256"] != previous or
                state["pending"] != list(pending.values()) or
                state.get("pending_gates", []) != list(pending_gates.values()) or
                state.get("failed_gates", []) != failed_gates):
            raise ValueError("journal state/head/pending mismatch")
        if state["complete"] and (pending or pending_gates or failed_gates or state["terminal"] != "complete"):
            raise ValueError("complete state has unfinished work")
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(repr(error))
    return {"valid": not errors, "complete": not errors and state.get("complete", False),
            "complete_prefix_rows": len(rows), "last_sha256": previous,
            "pending": list(pending.values()), "pending_gates": list(pending_gates.values()),
            "failed_gates": failed_gates, "errors": errors}


def client_fingerprint():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            ("tools/strata_bench.py", "tools/long_generation_bench.py", "tools/prefill_scaling_bench.py", "tools/ab_engine.py",
             "tools/agent_turns_bench.py", "tools/serve_load.py")}


# ---------------------------------------------------------------------------------------------------- the suite
class EngineRequestError(RuntimeError):
    """A returned failed digest stopped an explicitly opted-in benchmark."""


def validate_workload_id(value: str) -> str:
    """One public, reproducible prompt tag; validate before any server work."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise argparse.ArgumentTypeError("workload ID must be 1..64 characters: A-Z a-z 0-9 _ -")
    return value


def prefill_eligibility(raw, row, minimum, context):
    usage,timings=raw.get("usage") or {},raw.get("timings") or {}
    prompt,read=usage.get("prompt_tokens"),timings.get("prompt_n")
    cache_usage=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    cache_engine=timings.get("cache_n")
    caches=[v for v in (cache_usage,cache_engine) if v is not None]
    errors=[]
    if not row.get("ok"): errors.append(row.get("err") or "incomplete response")
    for name,value in (("usage.prompt_tokens",prompt),("timings.prompt_n",read)):
        if type(value) is not int or value < minimum: errors.append(f"{name} must report >= {minimum}, got {value!r}")
    if not caches or any(type(v) is not int or v!=0 for v in caches):
        errors.append(f"every reported reuse count must be zero, got {caches!r}")
    generated=usage.get("completion_tokens")
    if type(generated) is not int or not 1<=generated<=LONG_MAX_TOKENS:
        errors.append("completion usage outside 1..24")
    if type(context) is not int or type(prompt) is not int or prompt+PREFILL_CONTEXT_RESERVE>context:
        errors.append("actual prompt lacks verified context/output headroom")
    if type(read) is int and type(prompt) is int and read>prompt:
        errors.append("reported read count exceeds reported prompt count")
    for field in ('prompt_per_second', 'prompt_ms'):
        value=timings.get(field)
        if type(value) not in (float,int) or not 0<value<float('inf'):
            errors.append('missing finite positive engine '+field)
    return {"eligible":not errors,"eligibility_errors":errors,"requested_min_tokens":minimum,
            "actual_prompt_tokens":prompt,"actual_read_tokens":read,"read_tokens":read,
            "actual_reused_tokens":caches[0] if caches else None,
            "prompt_count_source":"usage.prompt_tokens","read_count_source":"timings.prompt_n",
            "reuse_counts_reported":{"usage":cache_usage,"timings":cache_engine},
            "long_input_extent":type(prompt) is int and type(read) is int and min(prompt,read)>=PREFILL_TOKEN_BOUNDS[0],
            "thinking_requested":True,"reasoning_observed":bool(raw.get("reasoning_text")),
            "reasoning_tokens_reported":(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}


def profile_request_gate(stage, phase, run):
    """Bounded diagnostic handshake; the owner controls its profiler session."""
    print('STRATA_PROFILE_GATE '+json.dumps(dict(stage=stage,phase=phase,run=run)),flush=True)
    deadline=time.monotonic()+30
    command=bytearray()
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0 or not select.select([sys.stdin.fileno()],[],[],remaining)[0]:
            raise RuntimeError('profile request gate deadline')
        byte=os.read(sys.stdin.fileno(),1)
        if not byte:raise RuntimeError('profile request gate EOF')
        if byte==b'\n':break
        if len(command)>=16:raise RuntimeError('profile request gate command extent')
        command.extend(byte)
    if command!=b'continue':raise RuntimeError('profile request gate command')


class Suite:
    def __init__(self, base, key, ctx, runs, think, log=print, want_clients=0, want_long=False, quick=False,
                 want_long_generation=False, long_generation_only=False, journal=None, fail_fast_engine_error=False, workload_id=None, prefill_only=False, prefill_tokens=65536, generation_workload=None, request_gate=None, generation_speed_only=False,
                 generation_max_tokens=long_generation.MAX_OUTPUT_TOKENS, characterize_prefill=False,
                 prefill_exact_tokens=None, generation_input_case=long_generation.STANDARD_INPUT_CASE,
                 short_prefill_diagnostic=False, generation_sampling="greedy", generation_seed=None,
                 prefill_corpus=None, prefill_repeat_body=False, warmup_only=False, standard_warmup=False,
                 generation_body_hashes=None):
        self.base, self.key, self.ctx, self.runs, self.think, self.log = base, key, ctx, runs, think, log
        self.prefill_only, self.prefill_tokens = prefill_only, prefill_tokens
        self.prefill_exact_tokens = prefill_exact_tokens
        if prefill_corpus is None:
            self.prefill_corpora = ()
        elif isinstance(prefill_corpus, str):
            self.prefill_corpora = (prefill_corpus,)
        else:
            self.prefill_corpora = tuple(prefill_corpus)
        self.prefill_repeat_body = prefill_repeat_body
        if prefill_repeat_body and (prefill_exact_tokens is None or runs < 2 or len(self.prefill_corpora) > 1):
            raise ValueError('repeating a prefill body needs exact prefill, at least two runs and at most one corpus')
        if self.prefill_corpora and (prefill_exact_tokens is None or
                                    any(not isinstance(text, str) or not text.strip() for text in self.prefill_corpora)):
            raise ValueError("nonempty corpora require exact prefill")
        self.prefill_corpus_hashes = tuple(hashlib.sha256(text.encode("utf-8")).hexdigest()
                                          for text in self.prefill_corpora)
        self.short_prefill_diagnostic = short_prefill_diagnostic
        if short_prefill_diagnostic and (not prefill_only or prefill_exact_tokens is None or
                                        prefill_exact_tokens >= PREFILL_TOKEN_BOUNDS[0]):
            raise ValueError('short prefill diagnostic requires exact input below32768 in its prefill-only scope')
        self.frozen_prefill_hashes = {}
        if prefill_exact_tokens is not None:
            validate_prefill_tokens(prefill_exact_tokens, short_diagnostic=short_prefill_diagnostic, exact=True)
            if not prefill_only or characterize_prefill:
                raise ValueError('exact prefill needs its own prefill-only scope')
            self.prefill_tokens = prefill_exact_tokens
        self.characterize_prefill = characterize_prefill
        if characterize_prefill and not prefill_only:
            raise ValueError('prefill characterization requires its independent prefill-only scope')
        if request_gate is not None and not (prefill_only or long_generation_only):
            raise ValueError('request gates require prefill-only or long-generation-only')
        self.request_gate=request_gate
        if prefill_only and (want_clients or want_long or want_long_generation or long_generation_only or quick):
            raise ValueError("prefill-only cannot be combined with other suite scopes")
        validate_prefill_tokens(prefill_tokens, short_diagnostic=short_prefill_diagnostic,
                                exact=prefill_tokens == prefill_exact_tokens)
        if prefill_only:
            self.think = True
        self.clients, self.want_long = want_clients, want_long
        self.quick = quick
        self.want_long_generation = want_long_generation
        self.long_generation_only = long_generation_only
        if warmup_only and not long_generation_only:
            raise ValueError('warmup-only requires long-generation-only')
        self.warmup_only = warmup_only
        if generation_workload is not None and (generation_workload not in long_generation.WORKLOADS or
                                               not long_generation_only or prefill_only):
            raise ValueError("a long-generation workload selection requires --long-generation-only")
        self.generation_workload = generation_workload
        if generation_speed_only and not (want_long_generation and long_generation_only):
            raise ValueError('long-generation speed-only requires --long-generation-only')
        self.generation_speed_only = generation_speed_only
        if type(generation_max_tokens) is not int or generation_max_tokens not in long_generation.OUTPUT_TOKEN_CHOICES:
            raise ValueError('unsupported long-generation output budget')
        if generation_max_tokens != long_generation.MAX_OUTPUT_TOKENS and not want_long_generation:
            raise ValueError('custom output budget requires a long-generation scope')
        self.generation_max_tokens = generation_max_tokens
        if (generation_sampling != "greedy" or generation_seed is not None) and not want_long_generation:
            raise ValueError("custom sampling requires a long-generation scope")
        self.generation_sampling = long_generation.sampling_plan(generation_sampling, generation_seed)
        long_generation.sampling_request(self.generation_sampling, max(0, runs - 1))
        if generation_input_case not in long_generation.INPUT_CASES:
            raise ValueError("unsupported long-generation input case")
        if generation_input_case != long_generation.STANDARD_INPUT_CASE and not (want_long_generation and long_generation_only):
            raise ValueError("counted long-generation inputs require --long-generation-only")
        if generation_input_case == long_generation.DOSSIER_INPUT_CASE:
            if generation_workload not in (None, "varied-prose"):
                raise ValueError("the methods dossier uses the varied-prose workload")
            self.generation_workload = "varied-prose"
        self.generation_input_case = generation_input_case
        exact_generation_input = generation_input_case in long_generation.EXACT_INPUT_CASES
        self.generation_body_hashes = tuple(generation_body_hashes or ())
        long_generation.validate_exact_body_hashes(self.generation_body_hashes, generation_input_case,
                                                   self.generation_workload, runs)
        if standard_warmup and not (exact_generation_input or prefill_exact_tokens is not None):
            raise ValueError('standard-warmup selection requires exact prefill or near-capacity long generation')
        self.standard_warmup = standard_warmup
        self.chat_only_warmup = exact_generation_input and not standard_warmup
        self.frozen_generation_inputs = {}
        self.journal = journal
        self.fail_fast_engine_error = (fail_fast_engine_error or prefill_only or warmup_only or
                                       generation_input_case in long_generation.COUNTED_INPUTS)
        self.workload_id = validate_workload_id(workload_id) if workload_id is not None else None
        self.nonce = self.workload_id if self.workload_id is not None else str(int(time.time()))
        self.tokens_per_word, self.overhead = 1.1, 40
        self.out: dict = {"chat": {}, "prompts": {}, "agent": {}, "clients": {}, "skipped": {}, "failures": []}

    def request(self, phase, run, turn, messages, max_tokens, think=False, *, payload=None, **kwargs):
        # Defensive guard also covers callers that catch the terminal exception.
        if self.fail_fast_engine_error and self.out.get("terminal_failure"):
            raise EngineRequestError(self.out["terminal_failure"]["error"])
        request_index = None
        gated = self.request_gate is not None and (self.warmup_only or phase == 'prefill-only' or
            phase.startswith(('prefill-scaling/', 'long-generation/')))
        gate_begun = False
        if payload is not None:
            frozen = self.frozen_generation_inputs.get((phase, run), {})
            if hashlib.sha256(payload).hexdigest() != frozen.get('body_sha256'):
                raise EngineRequestError('streaming body differs from the count-verified request')
            kwargs["payload"] = payload
        if self.journal:
            wire = payload if payload is not None else json.dumps(chat_body(
                messages, max_tokens, think, kwargs.get("tools"), kwargs.get("request_overrides"))).encode()
            request_index = self.journal.append("start", phase, run, turn,
                request_sha256=hashlib.sha256(wire).hexdigest(), max_tokens=max_tokens, thinking=think,
                **({"gate_required": True} if gated else {}),
                **({"input_case": self.generation_input_case,
                    "target_input_tokens": long_generation.COUNTED_INPUTS[self.generation_input_case][1]}
                   if phase.startswith("long-generation/") and self.generation_input_case in long_generation.COUNTED_INPUTS else {}))
        def gate_result(status, error=None):
            if self.journal:
                self.journal.append("gate", phase, run, turn, request_index=request_index,
                    status=status, **({"error": repr(error)[:300]} if error is not None else {}))

        def end_gate():
            try:
                self.request_gate('end', phase, run)
            except BaseException as error:
                gate_result('failed', error)
                raise
            gate_result('passed')

        try:
            if gated:
                self.request_gate('begin', phase, run)
                gate_begun = True
            raw = chat(self.base, self.key, messages, max_tokens, think, **kwargs)
            row = digest(raw)
            row.update(output_chars=len(raw["text"]), reasoning_chars=len(raw["reasoning_text"]),
                       output_sha256=hashlib.sha256(raw["text"].encode()).hexdigest(),
                       reasoning_sha256=hashlib.sha256(raw["reasoning_text"].encode()).hexdigest())
            if phase == "prefill-only" or phase.startswith('prefill-scaling/'):
                minimum = int(phase.rsplit('/', 1)[1]) if phase.startswith('prefill-scaling/') else self.prefill_tokens
                row.update(prefill_eligibility(raw, row, minimum, self.ctx))
                if phase == 'prefill-only' and self.prefill_exact_tokens is not None:
                    errors = row['eligibility_errors']
                    if row.get('actual_prompt_tokens') != self.prefill_exact_tokens or row.get('actual_read_tokens') != self.prefill_exact_tokens:
                        errors.append('actual prompt/read count differs from exact preflight target')
                    if raw.get('request_sha256') != self.frozen_prefill_hashes.get(run):
                        errors.append('timed body differs from count-verified frozen body')
                    row.update(eligible=not errors, timing_frontend_state='post-count-preflight',
                               exact_input_tokens=self.prefill_exact_tokens)
                    if len(self.prefill_corpus_hashes) > 1:
                        row['corpus_sha256'] = self.prefill_corpus_hashes[run % len(self.prefill_corpora)]
                if not row["eligible"]:
                    row.update(ok=False, err="; ".join(row["eligibility_errors"]))
            if phase.startswith("long-generation/"):
                row.update(self.generation_eligibility(raw, row, max_tokens, phase, run))
            if self.journal:
                # API evidence must survive a refused or interrupted native end gate.
                self.journal.append("result", phase, run, turn, request_index=request_index, sample=row)
        except BaseException as error:
            if self.journal:
                self.journal.append("interrupted", phase, run, turn, request_index=request_index, error=repr(error)[:300])
            if gated:
                if gate_begun:
                    try:
                        end_gate()
                    except BaseException as gate_error:
                        if hasattr(error, 'add_note'):
                            error.add_note("request end gate also failed: " + repr(gate_error)[:300])
                else:
                    gate_result('failed', error)
            raise
        if gated:
            end_gate()
        if raw.get("_interrupted") is not None:
            if self.prefill_only or self.generation_case_metadata():
                self.out.setdefault("request_samples", []).append({"phase":phase,"run":run,"turn":turn,"sample":row})
            raise raw["_interrupted"]
        if self.fail_fast_engine_error:
            sample = {"phase": phase, "run": run, "turn": turn,
                      "request_index": request_index, "sample": row}
            self.out.setdefault("request_samples", []).append(sample)
            if row.get("err") or not row.get("ok"):
                reason = row.get("err") or "no token came back"
                failure = {**sample, "classification": "engine_request_error", "error": reason}
                self.out["terminal_failure"] = failure
                self.fail(phase, row)
                # The sole result row has already been fsynced; never add interrupted.
                raise EngineRequestError(reason)
        return raw

    def prefill_plan(self):
        if self.characterize_prefill:
            return prefill_scaling.plan(self)
        if self.prefill_exact_tokens is not None:
            plan = dict(mode='prefill-only', requested_min_tokens=self.prefill_exact_tokens,
                scope='short-input-diagnostic' if self.short_prefill_diagnostic else 'long-input-prefill',
                exact_input_tokens=self.prefill_exact_tokens, construction_target_tokens=self.prefill_exact_tokens,
                initial_word_factory_target_tokens=self.prefill_exact_tokens*5//4, construction_version=2,
                max_tokens=LONG_MAX_TOKENS, thinking_requested=True, workload=self.workload_identity(),
                freshness='Distinct fixed run tags;actual reuse must be zero.',
                calibration='Count-only preflight,at most32calls/120seconds perbody;all bodies frozen before timed inference,no inference calibration or post-timing repair.',
                timing_frontend_state='post-count-preflight',
                limits='Exact rendered/read prompt counts do not prove physical engine rows,route or context capacity.')
            if self.standard_warmup:
                plan['warmup'] = 'standard'
            if self.prefill_repeat_body:
                plan['freshness'] = 'One fixed body repeated; actual reuse must be zero on every request.'
            if self.prefill_corpus_hashes:
                plan.pop('initial_word_factory_target_tokens')
                if len(self.prefill_corpus_hashes) == 1:
                    plan['corpus_sha256'] = self.prefill_corpus_hashes[0]
                else:
                    plan['corpus_sha256_cycle'] = list(self.prefill_corpus_hashes)
            return plan
        return {"mode":"prefill-only", "requested_min_tokens":self.prefill_tokens,
                "construction_target_tokens":self.prefill_tokens * 5 // 4,
                "construction_tokens_per_word":1.1, "construction_overhead":40,
                "construction_version":1, "max_tokens":LONG_MAX_TOKENS,
                "thinking_requested":True, "workload":self.workload_identity(),
                "freshness":"distinct run tags; reported reuse must equal zero",
                "calibration":"none; body never repaired from server responses"}

    def prefill_prompt(self, run):
        if self.prefill_corpora:
            tag = self.tag(run, self.prefill_exact_tokens, 'p')
            corpus = self.prefill_corpora[run % len(self.prefill_corpora)]
            return [{"role": "user", "content": f"[bench {tag}]\n{corpus}"
                     "\n\nSummarize the preceding material in five sentences."}]
        # Reuse the official prompt generator, with fixed construction constants.
        # Independent of all server responses and mutable legacy calibration state.
        return self.prompt_for(self.prefill_tokens * 5 // 4,run,fixed=True)

    def run_prefill_only(self):
        plan=self.prefill_plan()
        cohort={**plan,"requests":[],"complete":False,"eligible_runs":0}
        self.out["prefill_only"]=cohort
        required=plan["construction_target_tokens"]+PREFILL_CONTEXT_RESERVE
        if type(self.ctx) is not int or self.ctx < required:
            reason=f"prefill-only needs known context >= {required}, got {self.ctx!r}; no body repair"
            self.out["terminal_failure"]={"phase":"prefill-only/setup","error":reason}
            self.fail("prefill-only/setup",{"err":reason})
            raise EngineRequestError(reason)
        if self.standard_warmup:
            self.warm_up()
        else:
            self.request("warm-up/chat",None,None,[{"role":"user","content":PROMPTS[0]}],24,True)
        label=f"{self.prefill_tokens}-"+("exact" if self.prefill_exact_tokens is not None else "minimum")
        self.out["prompts"][label]=cohort
        frozen = []
        if self.prefill_exact_tokens is not None:
            cohort['count_preflight'] = []
            try:
                for run in range(self.runs):
                    body_run = 0 if self.prefill_repeat_body else run
                    messages, proof = prefill_scaling.exact_prompt(self, body_run,
                        lambda messages, timeout: count_chat_tokens(self.base, self.key, messages, timeout))
                    body_sha = hashlib.sha256(json.dumps(chat_body(messages,LONG_MAX_TOKENS,True)).encode()).hexdigest()
                    if body_run != run and body_sha != self.frozen_prefill_hashes[body_run]:
                        raise ValueError('repeated prefill body differs from the first count-verified body')
                    proof['run'] = run
                    proof['body_sha256'] = body_sha
                    if len(self.prefill_corpus_hashes) > 1:
                        proof['corpus_sha256'] = self.prefill_corpus_hashes[run % len(self.prefill_corpora)]
                    self.frozen_prefill_hashes[run] = body_sha
                    frozen.append(messages)
                    cohort['count_preflight'].append(proof)
            except Exception as error:
                reason = 'exact count preflight failed: '+str(error)
                self.out['terminal_failure'] = dict(phase='prefill-only/count-preflight',error=reason)
                self.fail('prefill-only/count-preflight',dict(err=reason))
                raise EngineRequestError(reason) from error
        try:
            for run in range(self.runs):
                before=len(self.out.get("request_samples",[]))
                try:
                    self.request("prefill-only",run,None,frozen[run] if frozen else self.prefill_prompt(run),LONG_MAX_TOKENS,True)
                finally:
                    # Failed and interrupted returned responses remain individual samples.
                    for sample in self.out.get("request_samples",[])[before:]:
                        if sample["phase"]=="prefill-only":
                            cohort["requests"].append({**sample["sample"],"run":run})
        finally:
            good=[r for r in cohort["requests"] if r.get("eligible") and r.get("ok")]
            cohort.update(eligible_runs=len(good),complete=len(good)==self.runs,
                          prompt_tps=stat(r["prompt_tps"] for r in good),
                          ttft_s=stat(r["ttft_s"] for r in good),
                          prompt_tokens=stat(r["actual_prompt_tokens"] for r in good),
                          read_tokens=stat(r["actual_read_tokens"] for r in good),
                          reused_tokens=stat(r["actual_reused_tokens"] for r in good))
        return self.out

    def generation_case_metadata(self):
        lg = long_generation
        if self.generation_input_case == lg.STANDARD_INPUT_CASE:
            return {}
        version, target, minimum, upper = lg.COUNTED_INPUTS[self.generation_input_case]
        dossier = self.generation_input_case == lg.DOSSIER_INPUT_CASE
        exact = self.generation_input_case in lg.EXACT_INPUT_CASES
        selected = [self.generation_workload] if self.generation_workload else list(lg.WORKLOADS)
        return {"long_generation_input": dict(case=self.generation_input_case, version=version,
            target_input_tokens=target, minimum_input_tokens=minimum, maximum_selector_input_tokens=upper,
            **({"warmup": "chat-only" if self.chat_only_warmup else "standard"} if exact else {}),
            **({"expected_request_sha256": list(self.generation_body_hashes)} if self.generation_body_hashes else {}),
            context_reserve=lg.CONTEXT_RESERVE, max_tokens=self.generation_max_tokens,
            workload=self.workload_identity(), selected_workloads=selected,
            instructions_sha256={name: hashlib.sha256((lg.DOSSIER_TASK if dossier else lg.WORKLOADS[name]["instruction"]).encode()).hexdigest()
                                 for name in selected},
            count_preflight=("Bounded exact construction and count of the final serialized payload outside TTFT."
                             if exact else "One bounded count-only request of the final nonce-tagged wire body per generation;outside TTFT."),
            construction=("Generated synthetic technical dossier with fixed records and a source reconciliation task."
                          if dossier else "Trim the standard word list to the exact count with the task and sampler fixed."
                          if exact else "Approximate target from the standard word-list calibration;no body repair after counting or timing."),
            native_evidence=("Verify the engine route and same-request continued decode from the owned native log."
                             if dossier else "Actual per-arm route/placement and same-request continued decode require the owned native log;client counts alone do not qualify split admission."))}

    def generation_version(self):
        geometry = long_generation.COUNTED_INPUTS.get(self.generation_input_case)
        return geometry[0] if geometry else long_generation.WORKLOAD_VERSION

    def generation_sampling_metadata(self):
        return {"long_generation_sampling": self.generation_sampling} if self.want_long_generation else {}

    def generation_eligibility(self, raw, sample, maximum, phase, run):
        lg = long_generation
        if self.generation_input_case in lg.COUNTED_INPUTS:
            return lg.counted_sample_eligibility(raw, sample,
                self.frozen_generation_inputs.get((phase, run)), self.generation_input_case, maximum, self.ctx)
        return lg.sample_eligibility(raw, sample, maximum=maximum, context=self.ctx)

    def exact_generation_payload(self, name, tag, filler, target, maximum, overrides):
        lg = long_generation
        started = time.monotonic()

        def candidate(cut, padding=0):
            messages = lg.word_list_messages(name, tag, filler[:cut] + ' a' * padding)
            payload = json.dumps(chat_body(messages, maximum, lg.THINKING, request_overrides=overrides)).encode()
            return messages, payload

        def count(body, timeout):
            return count_chat_body_tokens(self.base, self.key, body[1], timeout)

        return prefill_scaling.fit_exact_payload(target, len(filler), candidate, count, started=started)

    def run_long_generation(self):
        lg = long_generation
        counted = self.generation_input_case in lg.COUNTED_INPUTS
        dossier = self.generation_input_case == lg.DOSSIER_INPUT_CASE
        exact = self.generation_input_case in lg.EXACT_INPUT_CASES
        _, target, minimum, upper = lg.COUNTED_INPUTS.get(
            self.generation_input_case, (None, lg.TARGET_INPUT_TOKENS, lg.MIN_INPUT_TOKENS, None))
        maximum = self.generation_max_tokens
        required = target + maximum + lg.PREFLIGHT_CONTEXT_RESERVE
        known_context = type(self.ctx) is int and self.ctx > 0
        if (known_context and self.ctx < required) or ((counted or maximum != lg.MAX_OUTPUT_TOKENS) and not known_context):
            self.out["skipped"]["long-generation"] = f"context {self.ctx} is below {required}"
            return
        selected = [self.generation_workload] if self.generation_workload else list(lg.WORKLOADS)
        self.log(f"long generation: {', '.join(selected)}, {self.runs} runs, "
                 f"{lg.MIN_OUTPUT_TOKENS}..{maximum} actual tokens including thinking")
        cases = {name: {"expected_mtp": spec["expected_mtp"], "requests": []}
                 for name, spec in lg.WORKLOADS.items()}
        order = []
        self.out["long_generation"] = dict(workload_version=self.generation_version(),
            **self.generation_case_metadata(), complete=False, workloads=cases, order=order,
            minimum_input_tokens=minimum, target_input_tokens=target,
            minimum_generated_tokens=lg.MIN_OUTPUT_TOKENS, max_tokens=maximum,
            minimum_body_chars=lg.MIN_BODY_CHARS, thinking=lg.THINKING,
            reasoning_budget_tokens=0, temperature=self.generation_sampling["request_parameters"]["temperature"],
            sampling=self.generation_sampling, speed_only=self.generation_speed_only,
            selected_workloads=selected, diagnostic_subset=self.generation_workload is not None,
            classification=lg.classify_pair(cases, self.runs), quality_qualified=False)
        for run in range(self.runs):
            names = selected if run % 2 == 0 else list(reversed(selected))
            for name in names:
                if dossier:
                    messages = lg.methods_dossier_messages(run, self.nonce)
                else:
                    words = target * 5 // 4 if exact else max(50, int((target - self.overhead) / self.tokens_per_word))
                    filler = long_prompt(words).split("\n", 1)[1].rsplit("\n\n", 1)[0]
                    tag = (f"long-generation-near-capacity-v1 {name} run {run} {self.nonce}" if exact
                           else f"long-generation-split-v1 {name} run {run} {self.nonce}" if counted
                           else f"long-generation-v{lg.WORKLOAD_VERSION} {name} run {run}")
                    messages = lg.word_list_messages(name, tag, filler)
                overrides = {"chat_template_kwargs": {"enable_thinking": lg.THINKING}, "reasoning_budget_tokens": 0}
                overrides.update(lg.sampling_request(self.generation_sampling, run))
                phase = "long-generation/" + name
                payload = None
                if counted:
                    proof = dict(input_case=self.generation_input_case)
                    try:
                        if exact:
                            (messages, payload), fitting = self.exact_generation_payload(
                                name, tag, filler, target, maximum, overrides)
                            proof.update(fitting, body_sha256=hashlib.sha256(payload).hexdigest())
                        else:
                            body = chat_body(messages, maximum, lg.THINKING, request_overrides=overrides)
                            payload = json.dumps(body).encode()
                            proof["body_sha256"] = hashlib.sha256(payload).hexdigest()
                            proof["counted_input_tokens"] = count_chat_body_tokens(self.base, self.key, payload, 30)
                        tokens = proof["counted_input_tokens"]
                        if not (minimum <= tokens <= upper and tokens + maximum + lg.CONTEXT_RESERVE <= self.ctx):
                            raise ValueError("counted input is outside selector or context bounds")
                        if self.generation_body_hashes and proof["body_sha256"] != self.generation_body_hashes[len(order)]:
                            raise ValueError("counted body differs from its expected SHA-256")
                    except Exception as error:
                        reason = "count-only preflight failed: " + str(error)
                        if self.journal:
                            self.journal.append("count-preflight-failed", phase, run, proof=proof, error=reason)
                        self.out["terminal_failure"] = dict(phase=phase, run=run, error=reason)
                        self.fail(phase, dict(err=reason))
                        raise EngineRequestError(reason) from error
                    self.frozen_generation_inputs[(phase, run)] = proof
                    if self.journal:
                        self.journal.append("count-preflight", phase, run, proof=proof)
                raw = self.request(phase, run, None, messages, maximum, lg.THINKING,
                                   request_overrides=overrides, **({"payload": payload} if counted else {}))
                d = digest(raw)
                d.update(self.generation_eligibility(raw, d, maximum, phase, run), run=run, order=len(order),
                         output_sha256=hashlib.sha256(raw["text"].encode()).hexdigest(),
                         reasoning_sha256=hashlib.sha256(raw["reasoning_text"].encode()).hexdigest(),
                         output_chars=len(raw["text"]), reasoning_chars=len(raw["reasoning_text"]),
                         reasoning_tokens=(raw.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens"))
                cases[name]["requests"].append(d)
                order.append({"run": run, "workload": name})
                self.log(f"  run {run + 1} {name}: {d['usage_generated_tokens']} tokens, "
                         f"decode {d['decode_tps']} tok/s, drafts {d['drafts_accepted']}/{d['drafts_offered']}, "
                         f"agreement_eligible={d['agreement_eligible']} speed_eligible={d['speed_eligible']}")
                if not lg.run_eligible(d, self.generation_speed_only):
                    reason = "; ".join(d["speed_ineligible_reasons"] if self.generation_speed_only else d["ineligible_reasons"])
                    if self.generation_speed_only and not reason:
                        reason = "MTP counters are missing or invalid"
                    self.out["failures"].append({"where": f"long-generation/{name}/{run}", "error": reason})
                    if counted:
                        self.out["terminal_failure"] = dict(phase=phase, run=run, error=reason)
                        raise EngineRequestError(reason)
        for case in cases.values():
            good = [r for r in case["requests"] if r["eligible"]]
            speed = [r for r in case["requests"] if r["speed_eligible"]]
            offered = sum(r["drafts_offered"] for r in good)
            accepted = sum(r["drafts_accepted"] for r in good)
            case.update(eligible_runs=len(good), speed_eligible_runs=len(speed),
                        decode_tps=stat(r["decode_tps"] for r in speed),
                        generated_tokens=stat(r["usage_generated_tokens"] for r in good),
                        acceptance_rate=stat(r["acceptance_rate"] for r in good),
                        pooled_drafts_offered=offered, pooled_drafts_accepted=accepted,
                        pooled_acceptance_rate=accepted / offered if offered else None)
        self.out["long_generation"] = {"workload_version": self.generation_version(),
            **self.generation_case_metadata(), "complete": True,
            "speed_only": self.generation_speed_only,
            "selected_workloads": selected, "diagnostic_subset": self.generation_workload is not None,
            "minimum_generated_tokens": lg.MIN_OUTPUT_TOKENS, "max_tokens": maximum,
            "minimum_body_chars": lg.MIN_BODY_CHARS,
            "minimum_input_tokens": minimum, "target_input_tokens": target,
            "thinking": lg.THINKING, "reasoning_budget_tokens": 0,
            "temperature": self.generation_sampling["request_parameters"]["temperature"],
            "sampling": self.generation_sampling,
            "lifecycle": "warm server; alternating workload order; fresh request prefixes",
            "order": order, "workloads": cases, "classification": lg.classify_pair(cases, self.runs),
            "quality_qualified": False}

    def workload_identity(self) -> dict:
        return {"workload_id": self.workload_id, "nonce": self.nonce,
                "nonce_policy": "fixed-id" if self.workload_id is not None else "timestamp-seconds"}

    def tag(self, *parts) -> str:
        return "-".join([*map(str, parts), self.nonce])

    def fail(self, where, d):
        self.out["failures"].append({"where": where, "error": d.get("err") or "no token came back"})
        self.log(f"    FAILED: {d.get('err') or 'no token came back'}")

    def calibrate(self):
        """Words that make a prompt of a wanted size: two tiny requests (200 and 800 words) give the tokens per word as a
        slope, so the template's fixed part does not skew it."""
        pts = []
        for words in (200, 800):
            r = digest(self.request("calibration", words, None, [{"role": "user", "content": f"[{self.tag('cal', words)}]\n" + long_prompt(words)}], 1))
            pts.append(r.get("prompt_tokens"))
        slope = (pts[1] - pts[0]) / 600 if all(pts) and pts[1] > pts[0] else None
        self.tokens_per_word = slope or 1.1
        self.overhead = max(0, (pts[0] or 0) - 200 * self.tokens_per_word) if slope else 40
        self.log(f"  calibrated: about {self.tokens_per_word:.2f} tokens per word")

    def prompt_for(self, tokens: int, run: int, fixed=False) -> list:
        rate,offset=(1.1,40) if fixed else (self.tokens_per_word,self.overhead)
        words = max(50, int((tokens - offset) / rate))
        return [{"role": "user", "content": f"[bench {self.tag(run, tokens, 'p')}]\n" + long_prompt(words)}]

    def warm_up(self):
        self.log("warming up (not measured) ...")
        self.request("warm-up/chat", None, None, [{"role": "user", "content": PROMPTS[0]}], 24, self.think)
        if not self.chat_only_warmup:
            self.calibrate()
            self.request("warm-up/prompt", None, None, self.prompt_for(1024, -1), 8, self.think)

    def run_chat(self):
        self.log(f"chat: {len(PROMPTS)} short questions x {self.runs} runs, up to {CHAT_MAX_TOKENS} new tokens")
        rows = []
        for run in range(self.runs):
            for i, p in enumerate(PROMPTS):
                d = digest(self.request("chat", run, i, [{"role": "user", "content": f"[{self.tag(run, i, 'c')}] {p}"}],
                                CHAT_MAX_TOKENS, self.think))
                d.update(run=run, prompt=i)
                rows.append(d)
                if not d["ok"]:
                    self.fail("chat", d)
                else:
                    self.log(f"  run {run + 1} q{i + 1}: decode {d['decode_tps']} tok/s, first token {d['ttft_s']} s, "
                             f"{d['generated_tokens']} tokens")
        good = [r for r in rows if r["ok"]]
        self.out["chat"] = {"requests": rows, "decode_tps": stat(r["decode_tps"] for r in good),
                            "ttft_s": stat(r["ttft_s"] for r in good), "generated_tokens": stat(r["generated_tokens"] for r in good),
                            "prompt_tokens": stat(r["prompt_tokens"] for r in good)}

    def run_prompt(self, tokens: int, label: str):
        if self.ctx and tokens + LONG_MAX_TOKENS + 256 > self.ctx:
            self.out["skipped"][label] = f"the context is {self.ctx} tokens"
            self.log(f"{label} prompt: skipped (the context is {self.ctx} tokens)")
            return
        self.log(f"{label} prompt: {self.runs} fresh prompts of about {tokens} tokens, {LONG_MAX_TOKENS} new tokens")
        rows = []
        for run in range(self.runs):
            d = digest(self.request("prompt/" + label, run, None, self.prompt_for(tokens, run), LONG_MAX_TOKENS, self.think))
            d["run"] = run
            rows.append(d)
            if not d["ok"]:
                self.fail(label, d)
            else:
                self.log(f"  run {run + 1}: {d['prompt_tokens']} tokens, prompt {d['prompt_tps']} tok/s "
                         f"({d['reused_tokens'] or 0} reused), first token {d['ttft_s']} s")
        good = [r for r in rows if r["ok"]]
        self.out["prompts"][label] = {"target_tokens": tokens, "requests": rows,
                                      "prompt_tps": stat(r["prompt_tps"] for r in good),
                                      "ttft_s": stat(r["ttft_s"] for r in good),
                                      "prompt_tokens": stat(r["prompt_tokens"] for r in good),
                                      "reused_tokens": stat(r["reused_tokens"] or 0 for r in good)}

    def agent_files(self) -> list[tuple[str, str]]:
        """Five pieces of text a coding agent would read: this folder's own documents when they exist (nothing personal),
        else generated filler of the same size."""
        names = []
        for rel in ("README.md", "docs/HOW_IT_WORKS.md", "docs/DETAILS.md", "docs/INSTALL.md", "docs/MODELS.md", "docs/COMMUNITY_BENCHMARKS.md"):
            p = ROOT / rel
            if p.is_file():
                words = p.read_text(encoding="utf-8", errors="replace").split()
                if len(words) >= AGENT_WORDS // 2:
                    names.append((rel, " ".join(words[:AGENT_WORDS])))
        i = 0
        while len(names) < AGENT_TURNS:
            names.append((f"generated/part{i}.txt", long_prompt(AGENT_WORDS)))
            i += 1
        return names[:AGENT_TURNS]

    def agent_session(self, run: int) -> list[dict]:
        files = self.agent_files()
        msgs = [{"role": "system", "content": f"{SYSTEM}\n(session {self.tag(run, 'a')})"},
                {"role": "user", "content": "I will show you files from a project one at a time. After each file, answer in "
                                            "one or two sentences what it is for. Do not call tools."}]
        turns = []
        for t in range(AGENT_TURNS + 1):
            if t > 0:
                rel, body = files[t - 1]
                msgs.append({"role": "user", "content": f"File {rel}:\n{body}\n\nWhat is this file for? Two sentences."})
            r = self.request("agent", run, t, msgs,
                             AGENT_THINK_MAX_TOKENS if self.think else AGENT_MAX_TOKENS,
                             self.think, tools=TOOLS)
            d = digest(r)
            d.update(run=run, turn=t, output_chars=len(r["text"]), reasoning_chars=len(r["reasoning_text"]),
                     output_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),
                     reasoning_sha256=hashlib.sha256(r["reasoning_text"].encode()).hexdigest())
            turns.append(d)
            if not agent_turn_complete(d):
                d["err"] = d.get("err") or "incomplete turn or missing answer body/usage"
                self.fail("agent", d)
                break
            msgs.append({"role": "assistant", "content": r["text"], "reasoning_content": r["reasoning_text"]})
        return turns

    def run_agent(self):
        required = AGENT_MIN_CONTEXT + (AGENT_THINK_MAX_TOKENS * (AGENT_TURNS + 1) if self.think else 0)
        if self.ctx and self.ctx < required:
            self.out["skipped"]["agent"] = f"context {self.ctx} is below {required} including thinking/history/output room"
            self.log(f"agent: skipped: context {self.ctx} is below {required}")
            return
        self.log(f"agent: a session of {AGENT_TURNS + 1} turns with four tools, x {self.runs} runs")
        sessions = []
        for run in range(self.runs):
            turns = self.agent_session(run)
            sessions.append(turns)
            for d in turns:
                if d["ok"]:
                    self.log(f"  run {run + 1} turn {d['turn']}: prompt {d['prompt_tokens']}, reused {d['reused_tokens']}, "
                             f"read {d['read_tokens']}, first token {d['ttft_s']} s")
        complete_sessions = [s for s in sessions if agent_complete(s)]
        follow = [[d for d in s if d["turn"] > 0] for s in complete_sessions]
        hit = [sum(d["reused_tokens"] or 0 for d in s) / max(1, sum(d["prompt_tokens"] or 0 for d in s)) * 100
               for s in follow if s]
        # earlier conversation read again: what the previous turn held (prompt + its reply) minus what this turn reused
        reread, fresh = [], []
        for s in complete_sessions:
            reread.append(sum(max(0, (p["prompt_tokens"] or 0) + (p["generated_tokens"] or 0) - (d["reused_tokens"] or 0))
                              for p, d in zip(s, s[1:])))
            fresh.append(sum(d["read_tokens"] or 0 for d in s[1:]) - reread[-1])
        self.out["agent"] = {"sessions": sessions, "hit_pct": stat(hit), "reread_tokens": stat(reread), "new_tokens": stat(fresh),
                             "turn_ttft_s": stat(d["ttft_s"] for s in follow for d in s),
                             "last_turn_prompt_tokens": stat(s[-1]["prompt_tokens"] for s in follow if s),
                             "turn_decode_tps": stat(d["decode_tps"] for s in follow for d in s),
                             "first_turn_ttft_s": stat(s[0]["ttft_s"] for s in complete_sessions)}
        session_samples = []
        for run, turns in enumerate(sessions):
            offered = [d["drafts_offered"] for d in turns]
            accepted = [d["drafts_accepted"] for d in turns]
            has_counts = all(type(o) is int and type(a) is int and 0 <= a <= o
                             for o, a in zip(offered, accepted))
            offer_sum = sum(offered) if has_counts else None
            accept_sum = sum(accepted) if has_counts else None
            session_samples.append({"run": run, "completed_turns": len(turns),
                "complete": agent_complete(turns),
                "generated_tokens": sum(d["generated_tokens"] for d in turns),
                "read_tokens": sum(d["read_tokens"] or 0 for d in turns),
                "reused_tokens": sum(d["reused_tokens"] or 0 for d in turns),
                "drafts_offered": offer_sum, "drafts_accepted": accept_sum,
                "acceptance_rate": accept_sum / offer_sum if offer_sum else None})
        self.out["agent"].update(session_samples=session_samples,
            complete_sessions=len(complete_sessions),
            partial_sessions=sum(bool(s) and not agent_complete(s) for s in sessions),
            failed_sessions=sum(not s or any(not agent_turn_complete(d) for d in s) for s in sessions),
            thinking=self.think, max_tokens=AGENT_THINK_MAX_TOKENS if self.think else AGENT_MAX_TOKENS,
            scope="Six actual sequential turns; body and reasoning replayed; complete sessions only in summaries")

    def run_clients(self, n: int):
        if self.fail_fast_engine_error:
            raise ValueError("--fail-fast-engine-error cannot be combined with --clients")
        self.log(f"concurrency: {n} requests at once x {self.runs} rounds, {BURST_MAX_TOKENS} new tokens each")
        rows = []
        for rd in range(self.runs):
            res: dict = {}
            th = []
            t0 = time.perf_counter()
            for i in range(n):
                def worker(index=i):
                    request_index = self.journal.append("start", "clients", rd, index) if self.journal else None
                    try:
                        serve_load.one(self.base, self.key, "strata", index, 400, BURST_MAX_TOKENS,
                                       res, {"chat_template_kwargs": {"enable_thinking": True},
                                             "reasoning_budget_tokens": 0} if self.think else {},
                                       self.think, f" {self.tag('b', n, rd)}")
                        r = res[index]
                        sample = {k: v for k, v in r.items() if k != "text"}
                        sample["output_sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()
                        if self.journal:
                            self.journal.append("result", "clients", rd, index, request_index=request_index, sample=sample)
                    except BaseException as error:
                        if self.journal:
                            self.journal.append("interrupted", "clients", rd, index, request_index=request_index, error=repr(error)[:300])
                        res[index] = {"first": None, "tokens": 0, "total": 0, "text": "", "err": repr(error)[:300]}
                t = threading.Thread(target=worker)
                t.start()
                th.append(t)
            for t in th:
                t.join()
            wall = time.perf_counter() - t0
            toks = sum(r["tokens"] for r in res.values())
            errs = [r["err"] for r in res.values() if r["err"]]
            rows.append({"round": rd, "wall_s": round(wall, 2), "tokens": toks, "total_tps": round(toks / wall, 2),
                         "first_s": [r["first"] for r in res.values() if r["first"] is not None],
                         "latency_s": [r["total"] for r in res.values()], "errors": errs[:3], "error_count": len(errs)})
            self.log(f"  round {rd + 1}: {toks} tokens in {wall:.1f} s = {toks / wall:.1f} tok/s total"
                     + (f"  ERRORS {errs[:1]}" if errs else ""))
        firsts = [x for r in rows for x in r["first_s"]]
        lats = [x for r in rows for x in r["latency_s"]]
        self.out["clients"] = {"clients": n, "rounds": rows, "total_tps": stat(r["total_tps"] for r in rows),
                               "ttft_p50_s": round(pctl(firsts, .5), 3) if firsts else None,
                               "ttft_p95_s": round(pctl(firsts, .95), 3) if firsts else None,
                               "latency_p50_s": round(pctl(lats, .5), 3) if lats else None,
                               "latency_p95_s": round(pctl(lats, .95), 3) if lats else None,
                               "errors": sum(r["error_count"] for r in rows)}

    def run(self):
        if self.characterize_prefill:
            return prefill_scaling.run(self, EngineRequestError, stat)
        if self.prefill_only:
            return self.run_prefill_only()
        self.warm_up()
        if self.warmup_only:
            return self.out
        if self.long_generation_only:
            self.run_long_generation()
            return self.out
        self.run_chat()
        self.run_prompt(4096, "4K")
        self.run_prompt(16384, "16K")
        self.run_agent()
        if self.clients:
            self.run_clients(self.clients)
        if self.want_long:
            self.run_prompt(32768, "32K")
        if self.want_long_generation:
            self.run_long_generation()
        return self.out


def summary_metrics(out: dict) -> dict:
    """The flat {name: stat} the --compare table and the README table read."""
    m = {"chat decode tok/s": out.get("chat", {}).get("decode_tps"), "chat first token (s)": out.get("chat", {}).get("ttft_s")}
    for k, v in out.get("prompts", {}).items():
        m[f"{k} prompt tok/s"] = v.get("prompt_tps")
        m[f"{k} first token (s)"] = v.get("ttft_s")
    a = out.get("agent", {})
    if a:
        m["agent cache hit %"] = a.get("hit_pct")
        m["agent re-read tokens/session"] = a.get("reread_tokens")
        m["agent turn first token (s)"] = a.get("turn_ttft_s")
        m["agent decode tok/s"] = a.get("turn_decode_tps")
    c = out.get("clients", {})
    if c:
        m[f"{c['clients']} clients total tok/s"] = c.get("total_tps")
    for name, case in (out.get("long_generation") or {}).get("workloads", {}).items():
        m[f"{name} long decode tok/s"] = case.get("decode_tps")
        m[f"{name} MTP acceptance ratio"] = case.get("acceptance_rate")
    return m


# -------------------------------------------------------------------------------------------------- the machine
def run_cmd(cmd, timeout=15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def total_ram_gib() -> float | None:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2 ** 20, 1)
    except OSError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong)] + [
                    (n, ctypes.c_ulonglong) for n in ("a", "b", "c", "d", "e")]
            ms = MS()
            ms.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return round(ms.total / 2 ** 30, 1)
        except Exception:                               # noqa: BLE001
            pass
    return None


def cpu_name() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if os.name == "nt":
        out = run_cmd(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
        if out.strip():
            return out.strip()
    return platform.processor() or None


def gpu_info_local() -> dict:
    out = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3:
            gpus.append({"name": p[0], "vram_mib": int(float(p[1])) if p[1].replace(".", "").isdigit() else None, "driver": p[2]})
    info = {"gpus": gpus}
    head = run_cmd(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([\d.]+)", head)
    if m:
        info["cuda"] = m.group(1)
    if not gpus:
        rocm = run_cmd(["rocm-smi", "--showproductname"])
        names = re.findall(r"Card [Ss]eries:\s*(.+)", rocm) or re.findall(r"Card [Mm]odel:\s*(.+)", rocm)
        info["gpus"] = [{"name": n.strip(), "vram_mib": None, "driver": None} for n in names]
        v = run_cmd(["rocm-smi", "--showdriverversion"])
        m2 = re.search(r"Driver version:\s*(\S+)", v)
        if m2:
            info["rocm_driver"] = m2.group(1)
    return info


QUANT = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_[A-Z0-9_]+|Q\d_K(?:_[A-Z]+)?|IQ\d_?[A-Z]*|BF16|F16|Q\d))(?=[-_.]|$)")
SECRET_KEY = re.compile(r"(?i)key|token|secret|password|auth")


def base_if_path(v):
    if isinstance(v, str) and (("/" in v or "\\" in v) or re.search(r"\.(gguf|bin|json|pack|txt|jinja|so|dll|exe)$", v, re.I)):
        return re.split(r"[\\/]", v.rstrip("\\/"))[-1]
    return v


def config_view(cfg: dict) -> dict:
    """The settings worth reporting, with paths cut to file names and secrets dropped."""
    out = {}
    for k, v in cfg.items():
        if SECRET_KEY.search(k) or k in ("log", "cwd", "env"):
            continue
        if k == "exe":
            out[k] = base_if_path(v)
        elif k == "args" and isinstance(v, list):
            out[k] = [base_if_path(x) if isinstance(x, str) else x for x in v]
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = base_if_path(v)
        elif isinstance(v, (list, dict)):
            out[k] = json.loads(json.dumps(v))
    env = cfg.get("env")
    if isinstance(env, dict):
        out["env"] = {k: base_if_path(str(v)) for k, v in env.items() if k.startswith(("STRATA_", "HIP_", "CUDA_", "ROCR_", "ONEAPI_", "SYCL_")) and not SECRET_KEY.search(k)}
    return out


def launch_line(view: dict) -> str:
    args = " ".join(f'"{a}"' if " " in str(a) else str(a) for a in view.get("args", []))
    return f"{view.get('exe', 'strata')} {args}".strip()


def detect_quant(view: dict) -> str | None:
    names = [a for a in view.get("args", []) if isinstance(a, str) and re.search(r"\.(gguf|pack)$|^[\w.-]+$", a)]
    names += [str(view.get("model_name") or "")]
    for n in names:
        m = QUANT.search(n)
        if m:
            return m.group(1).upper()
    return None


def project_version() -> str | None:
    try:
        m = re.search(r"project\(strata VERSION ([\d.]+)", (ROOT / "CMakeLists.txt").read_text())
        return m.group(1) if m else None
    except OSError:
        return None


def git_commit() -> str | None:
    if not (ROOT / ".git").exists():
        return None
    out = run_cmd(["git", "-C", str(ROOT), "rev-parse", "--short=8", "HEAD"]).strip()
    return out or None


def collect_machine(base: str, key: str, cfg: dict | None) -> dict:
    status = try_json(base, "/v1/status", key) or {}
    metrics = try_json(base, "/metrics", key, 30) or {}
    props = try_json(base, "/props", key) or {}
    models = try_json(base, "/v1/models", key) or {}
    static = metrics.get("hardware_static") or {}
    eng = metrics.get("engine") or {}
    local = gpu_info_local()
    view = config_view(cfg) if cfg else {}
    gpu_names = [g["name"] for g in local["gpus"]] or ([static["gpu_name"]] if static.get("gpu_name") else [])
    m = status.get("machine") or {}
    vram_mib = (m.get("gpu") or {}).get("total_mib") or None
    if local["gpus"] and local["gpus"][0].get("vram_mib"):
        vram_mib = sum(g.get("vram_mib") or 0 for g in local["gpus"])
    n_ctx = None
    for d in models.get("data") or []:
        n_ctx = (d.get("meta") or {}).get("n_ctx") or n_ctx
    n_ctx = n_ctx or (props.get("default_generation_settings") or {}).get("n_ctx")
    return {
        "gpu": gpu_names, "gpu_vram_mib": vram_mib, "gpu_driver": (local["gpus"][0].get("driver") if local["gpus"] else local.get("rocm_driver")),
        "cuda": local.get("cuda"), "cpu": static.get("cpu_name") or cpu_name(), "cpu_cores": static.get("cores"),
        "cpu_threads": static.get("threads") or os.cpu_count(), "ram_gib": total_ram_gib(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})" if os.name == "nt" else f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "strata_version": project_version(), "strata_commit": git_commit(),
        "engine_version": (eng.get("version") or status.get("engine") or str(props.get("build_info", "")).replace("Strata ", "") or None),
        "model": view.get("model_name") or status.get("model") or props.get("model_alias"),
        "quant": detect_quant(view) if view else None,
        "context": n_ctx or eng.get("max_context"), "parallel_slots": props.get("total_slots"),
        "config": view, "launch": launch_line(view) if view else None,
        "engine_info": {k: v for k, v in eng.items() if isinstance(v, (str, int, float, bool, dict)) and k not in ("model_path",)},
        "vram_after": (status.get("vram") or {}),
    }


# --------------------------------------------------------------------------------------------------- the server
def find_configs(folder: Path = ROOT) -> list[Path]:
    out = []
    for p in folder.glob("strata-*.json"):
        if p.name.endswith(".shared-settings.json"):
            continue
        try:
            c = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(c, dict) and c.get("exe") and isinstance(c.get("args"), list):
            out.append(p)
    return sorted(out, key=lambda p: p.stat().st_mtime, reverse=True)


def is_strata(base: str, key: str) -> bool:
    h = try_json(base, "/health", key, 5)
    return bool(h and h.get("service") == "strata")


def start_server(cfg_path: Path, port: int, gpu: str | None, log_path: Path):
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--port", str(port)]
    if gpu:
        cmd += ["--gpu", gpu]
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)


def wait_ready(base: str, key: str, proc, timeout: float, log=print) -> bool:
    t0, last = time.time(), 0
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        h = try_json(base, "/health", key, 5)
        if h and h.get("service") == "strata" and h.get("loaded"):
            return True
        if time.time() - last > 30:
            log(f"  still loading ({int(time.time() - t0)} s) ...")
            last = time.time()
        time.sleep(3)
    return False


def stop_server(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()


def log_excerpt(path: Path, limit: int = 80) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    keep = re.compile(r"(?i)expert cache|slots|vram|ready|resident|kv |context|backend|gpu|prefill|mtp|spec|batch|version|hit")
    out = [x for x in lines if keep.search(x) and "[strata] done:" not in x]
    return out[:limit]


# --------------------------------------------------------------------------------------------------- the report
def slug(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:limit].strip("-") or "unknown"


def gpu_slug(machine: dict) -> str:
    names = machine.get("gpu") or []
    if not names:
        return "cpu"
    n = re.sub(r"(?i)\b(nvidia|geforce|amd|radeon|intel|graphics|corporation)\b", " ", names[0])
    s = slug(n, 30)
    return s if len(names) == 1 else f"{len(names)}x-{s}"


def model_label(machine: dict) -> str:
    model, q = machine.get("model") or "model", machine.get("quant")
    return model if not q or slug(q) in slug(model, 200) else f"{model}-{q}"


def results_dir_name(machine: dict, date: str) -> str:
    return f"{date}-community-{gpu_slug(machine)}-{slug(model_label(machine), 40)}"


def unique_dir(parent: Path, name: str) -> Path:
    p, n = parent / name, 2
    while p.exists():
        p = parent / f"{name}-{n}"
        n += 1
    return p


def row(label, prompt_tokens, reused, gen, runs, pp, dec, ttft):
    return f"| {label} | {prompt_tokens} | {reused} | {gen} | {runs} | {pp} | {dec} | {ttft} |"


def results_table(out: dict) -> list[str]:
    lines = ["| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | "
             "Decode tok/s median and range | TTFT seconds median and range |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]
    c = out.get("chat", {})
    if c:
        lines.append(row("short chat", fmt(c.get("prompt_tokens"), 0), "0", fmt(c.get("generated_tokens"), 0),
                         (c.get("ttft_s") or {}).get("n", 0), "not measured", fmt(c.get("decode_tps")), fmt(c.get("ttft_s"), 2)))
    for k, v in out.get("prompts", {}).items():
        lines.append(row(f"{k} prompt, fresh", fmt(v.get("prompt_tokens"), 0), fmt(v.get("reused_tokens"), 0), str(LONG_MAX_TOKENS) + " cap",
                         (v.get("ttft_s") or {}).get("n", 0), fmt(v.get("prompt_tps")), "not measured", fmt(v.get("ttft_s"), 2)))
    a = out.get("agent", {})
    if a:
        n = a.get("complete_sessions", sum(x.get("complete", False) for x in a.get("session_samples", [])))
        lines.append(row("agent session, follow-up turns", fmt(a.get("last_turn_prompt_tokens"), 0) + " at the last turn",
                         "see below", f"up to {a.get('max_tokens', AGENT_MAX_TOKENS)}", n, "see below", fmt(a.get("turn_decode_tps")),
                         fmt(a.get("turn_ttft_s"), 2)))
    return lines


def render_readme(res: dict) -> str:
    mc, out, p = res["machine"], res["results"], res["params"]
    if p.get('mode') == 'prefill-scaling':
        cohort = out.get('prefill_scaling', {})
        lines = ['# Prefill length characterization', '',
            f"Complete: {res.get('complete', False)}. Thinking enabled; output cap24; no tg/agent/adoption qualification.", '',
            'One short warmup and one maximum-length first request precede the warmed rounds.',
            'TTFT ends at the first nonempty reasoning or content output. Model startup is separate.', '',
            '| Round | Minimum | Actual read | Reused | Eligible | Prefill ms | pp tok/s | TTFT s |',
            '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |']
        first = cohort.get('first_long_request')
        for r in ([first] if first else []) + cohort.get('requests', []):
            lines.append(f"| {r.get('run')} | {r.get('requested_min_tokens')} | {r.get('actual_read_tokens')} | "
                         f"{r.get('actual_reused_tokens')} | {r.get('eligible')} | {r.get('prompt_ms')} | "
                         f"{r.get('prompt_tps')} | {r.get('ttft_s')} |")
        fit = cohort.get('linear_fit')
        if fit:
            lines += ['', f"Affine hypothesis only: a={fit['intercept_ms']:.3f} ms; b={fit['ms_per_token']:.6f} ms/token; "
                      f"maximum relative residual={fit['max_relative_residual']:.3%}.", fit['interpretation']]
        models = cohort.get('approximation_models')
        if models:
            lines += ['', 'Approximation candidates: x=actual read tokens/65536; T in milliseconds; no model selected.', '',
                      '| Formula | a | b | c | Mean held-out error | Max held-out error |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |']
            for model in models['candidates'].values():
                c = model['coefficients_ms']
                lines.append(f"| {model['formula_ms']} | {c['a']:.3f} | {c['b']:.3f} | "
                             f"{format(c['c'], '.3f') if 'c' in c else '-'} | "
                             f"{model['mean_held_out_relative_error']:.3%} | {model['max_held_out_relative_error']:.3%} |")
            lines += ['', models['interpretation']]
        lines += ['', 'Actual requests, order, fit residuals and failures: `results.json`; verified request journal retained until compact evidence is extracted.',
                  'Failure: '+str(res.get('terminal_failure', out.get('terminal_failure', {})))]
        return '\n'.join(lines)+'\n'
    if p.get("mode")=="prefill-only":
        cohort=out.get("prefill_only",{})
        lines=["# Prefill-only diagnostic", "",
               f"Complete: {res.get('complete',False)}. Minimum actual prompt/read tokens: {p['prefill_tokens']}. "
               f"Thinking requested: true; output cap: {LONG_MAX_TOKENS}. No decode/agent qualification.", "",
               "One short warmup, then fresh long requests. No calibration or dynamic body repair.",
               "Workload provenance: `"+json.dumps(p.get("workload"),sort_keys=True)+"`", "",
               "| Run | Actual prompt | Actual read | Actual reused | Reasoning observed | Eligible | Prompt tok/s |",
               "| --- | ---: | ---: | ---: | --- | --- | ---: |"]
        for r in cohort.get("requests",[]):
            lines.append(f"| {r.get('run')} | {r.get('actual_prompt_tokens')} | {r.get('actual_read_tokens')} | "
                         f"{r.get('actual_reused_tokens')} | {r.get('reasoning_observed')} | {r.get('eligible')} | {r.get('prompt_tps')} |")
        lines += ["", "Individual counts, body SHA256, sources, failures and construction plan: `results.json`; "
                  "durable ordered requests: `requests.jsonl` and `journal-state.json`.", "",
                  "Failure: "+str(res.get("terminal_failure",out.get("terminal_failure",{}))), "",
                  "No physical-memory, quality or optimization-adoption result follows from this client diagnostic."]
        return "\n".join(lines)+"\n"

    gpu = " + ".join(mc.get("gpu") or []) or "CPU only"
    vram = f"{mc['gpu_vram_mib'] / 1024:.0f} GiB VRAM" if mc.get("gpu_vram_mib") else "VRAM not read"
    model = (model_label(mc) if mc.get("model") else mc.get("quant")) or "model not read"
    L = [f"# Community benchmark on {gpu}", "",
         f"Measured on {res['date']} with `tools/strata_bench.py` (suite {SCHEMA}, {p['runs']} runs per test, medians with ranges). "
         f"Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no "
         f"correctness check was run.", "",
         "## Hardware and software", "",
         f"- GPU and VRAM: {gpu}, {vram}",
         f"- CPU: {mc.get('cpu') or 'not read'} ({mc.get('cpu_cores') or '?'} cores, {mc.get('cpu_threads') or '?'} threads); "
         f"installed RAM: {mc.get('ram_gib') or '?'} GiB; storage: not measured",
         f"- OS: {mc.get('os')}; GPU driver: {mc.get('gpu_driver') or 'not read'}; CUDA: {mc.get('cuda') or 'not read'}",
         f"- Strata: project {mc.get('strata_version') or '?'}, commit {mc.get('strata_commit') or 'not a git checkout'}; "
         f"engine {mc.get('engine_version') or 'not read'}",
         "- Background workloads and power limits: not recorded", "",
         "## Model and configuration", "",
         f"- Model and quantization: {model}",
         f"- Context: {mc.get('context') or 'not read'} tokens; parallel slots: {mc.get('parallel_slots') or 1}",
         f"- Settings: the install's own configuration, unchanged{' (' + mc['config']['backend'] + ' backend)' if mc.get('config', {}).get('backend') else ''}; thinking "
         f"{'on' if p['think'] else 'off'} for the suite; temperature 0", ""]
    if mc.get("launch"):
        L += ["```text", mc["launch"], "```", ""]
    env = (mc.get("config") or {}).get("env")
    if env:
        L += ["Environment of the config: " + ", ".join(f"`{k}={v}`" for k, v in env.items()), ""]
    L += ["## Method", "",
          f"Run by `{p['command']}` against the HTTP API of a Strata server "
          f"({'started by the benchmark from the install configuration' if p['started_server'] else 'already running'}); model loading is not "
          f"timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation "
          f"cache cannot help the fresh-prompt tests.", "",
          f"- short chat: the three questions of `tools/ab_engine.py`, up to {CHAT_MAX_TOKENS} new tokens, {p['runs']} runs",
          f"- 4K / 16K{' / 32K' if '32K' in res['results']['prompts'] else ''} prompts: generated word lists sized by a calibration request, "
          f"{LONG_MAX_TOKENS} new tokens, {p['runs']} fresh prompts each",
          f"- agent session: system prompt and four tools, then {AGENT_TURNS} turns that each add about {AGENT_WORDS} words of a project file "
          f"and continue from the model's own earlier answers (the way agent clients resend a conversation), {out.get('agent', {}).get('max_tokens', AGENT_MAX_TOKENS)} new tokens per turn, "
          f"{p['runs']} sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)",
          "- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, "
          "latency over all requests", "",
          "## Results", ""]
    L += results_table(out)
    L += ["", "Ranges are the lowest and highest of the runs; long-generation summaries include only eligible requests."]
    ag = out.get("agent", {})
    if ag and ag.get("sessions"):
        L += ["", "### Agent session (conversation cache)", "",
              f"Complete sessions: {ag.get('complete_sessions', 0)}; partial: {ag.get('partial_sessions', 0)}; "
              f"failed: {ag.get('failed_sessions', 0)}. Thinking: {ag.get('thinking')}; "
              f"output cap: {ag.get('max_tokens', AGENT_MAX_TOKENS)}. Statistics use complete six-turn sessions. "
              f"Cache hit over the follow-up turns: {fmt(ag.get('hit_pct'), 1, ' %')}; earlier-turn tokens read again per session: "
              f"{fmt(ag.get('reread_tokens'), 0)} (earlier turns that the cache did not hold; the {fmt(ag.get('new_tokens'), 0)} new tokens of the files are read once); first turn (nothing cached) first token: {fmt(ag.get('first_turn_ttft_s'), 2, ' s')}.", "",
              "| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |", "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for d in ag["sessions"][0]:
            if d["ok"]:
                L.append(f"| {d['turn']} | {d['prompt_tokens']} | {d['reused_tokens']} | {d['read_tokens']} | {d['prompt_tps'] or '-'} | {d['ttft_s']} | {d['decode_tps'] or '-'} |")
    cl = out.get("clients", {})
    gen = out.get("long_generation")
    if gen:
        L += ["", "### Long generation and observed MTP agreement", "",
              f"Modified upstream benchmark, workload v{gen['workload_version']}. Each response must report at least "
              f"{gen['minimum_input_tokens']} input tokens, no prefix reuse, and "
              f"{gen['minimum_generated_tokens']}..{gen['max_tokens']} actual completion tokens including thinking. "
              f"At least {gen.get('minimum_body_chars', 0)} characters of answer body must appear after thinking. "
              f"Thinking is explicitly {gen['thinking']}; reasoning_budget_tokens=0; temperature=0. "
              "Workloads alternate order in one warm server. Early stops, absent usage/engine clocks and insufficient "
              "draft counts remain recorded. Speed eligibility uses normal generation/usage/body/clock gates; "
              "agreement eligibility additionally requires valid draft counts. Zero-offer generations can have "
              "throughput but have undefined agreement.", "",
              "| Workload | Run | Generated | Decode tok/s | Accepted / offered | Acceptance | Speed eligible | Agreement eligible |",
              "| --- | ---: | ---: | ---: | --- | ---: | --- | --- |"]
        for name, case in gen["workloads"].items():
            for row in case["requests"]:
                rate = row["acceptance_rate"]
                rate_text = "unreported" if rate is None else f"{rate:.1%}"
                L.append(f"| {name} | {row['run']} | {row['usage_generated_tokens']} | {row['decode_tps']} | "
                         f"{row['drafts_accepted']} / {row['drafts_offered']} | {rate_text} | {row['speed_eligible']} | {row['eligible']} |")
        L += ["", f"Strong/weak MTP pair confirmed: {gen['classification']['qualified']}. "
              "Requires at least three eligible runs per workload, regular-code acceptance >=60% in each, "
              "varied-prose <=40% in each. Unconfirmed prompts remain candidates. "
              "This measures draft agreement; it does not prove MTP speedup or task correctness."]
    if cl:
        L += ["", f"### Concurrency: {cl['clients']} clients", "",
              f"Total {fmt(cl.get('total_tps'), 1, ' tok/s')}; first token p50 {cl.get('ttft_p50_s')} s, p95 {cl.get('ttft_p95_s')} s; "
              f"request latency p50 {cl.get('latency_p50_s')} s, p95 {cl.get('latency_p95_s')} s; errors {cl.get('errors')}. "
              f"Server parallel slots: {mc.get('parallel_slots') or 1} (requests beyond that wait their turn)."]
    if out["skipped"] or out["failures"]:
        L += ["", "### Skipped and failed", ""]
        L += [f"- skipped {k}: {v}" for k, v in out["skipped"].items()]
        L += [f"- failed {f['where']}: {f['error']}" for f in out["failures"]]
    L += ["", "Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).", "",
          "## Correctness and limitations", "",
          "Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. "
          "Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. "
          f"Total time of the suite: {res['elapsed_s']:.0f} s.", ""]
    return "\n".join(L)


def compare_table(old: dict, new: dict) -> str:
    a, b = summary_metrics(old["results"]), summary_metrics(new["results"])
    go, gn = old["results"].get("long_generation"), new["results"].get("long_generation")
    io, inn = old.get("comparison_identity"), new.get("comparison_identity")
    differences = [k for k in set(io or {}) | set(inn or {}) if (io or {}).get(k) != (inn or {}).get(k)]
    nonce_recorded = all(isinstance(identity, dict) and
                         isinstance(identity.get("workload"), dict) and
                         isinstance(identity["workload"].get("nonce"), str) and
                         bool(identity["workload"]["nonce"]) and
                         identity["workload"].get("nonce_policy") in ("fixed-id", "timestamp-seconds")
                         for identity in (io, inn))
    if not nonce_recorded:
        differences.append("missing actual nonce/workload policy")
    compatible = bool(io and inn and nonce_recorded and not differences and old.get("complete") and new.get("complete"))
    if not io or not inn:
        differences.append("missing client/workload identity")
    if not old.get("complete") or not new.get("complete"):
        differences.append("incomplete result")
    different_workload = not compatible
    rows = [f"{'':32s} {'old':>12s} {'new':>12s} {'change':>9s}"]
    for k in dict.fromkeys([*a, *b]):
        x, y = (a.get(k) or {}).get("median"), (b.get(k) or {}).get("median")
        if x is None and y is None:
            continue
        metric_compatible = compatible
        if "long decode" in k or "MTP acceptance" in k:
            metric_compatible = compatible and bool(go and gn) and all(
                c.get("eligible_runs", 0) >= 3 for g in (go, gn) for c in g["workloads"].values())
        ch = f"{(y - x) / x * 100:+.1f}%" if metric_compatible and x and y is not None else ""
        rows.append(f"{k:32s} {('-' if x is None else format(x, '.2f')):>12s} {('-' if y is None else format(y, '.2f')):>12s} {ch:>9s}")
    ho, hn = old["machine"], new["machine"]
    notes = [f"  {n}: {ho.get(f)} -> {hn.get(f)}" for n, f in (("GPU", "gpu"), ("engine", "engine_version"), ("model", "model"), ("quant", "quant"),
                                                              ("context", "context")) if ho.get(f) != hn.get(f)]
    if different_workload:
        notes.append("  not comparable: " + ", ".join(sorted(differences)) + "; descriptive values only")
    return "\n".join(rows + (["", "differences:"] + notes if notes else []))


def load_results(path: Path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def short_table(res: dict) -> str:
    m = summary_metrics(res["results"])
    lines = []
    for k, v in m.items():
        if v:
            lines.append(f"  {k:32s} {v['median']:>10.2f}   ({v['min']:.2f} - {v['max']:.2f}, n={v['n']})")
    return "\n".join(lines)


def write_results(res: dict, parent: Path, red, log_lines: list[str], directory=None) -> Path:
    d = directory or unique_dir(parent, results_dir_name(res["machine"], res["date"]))
    d.mkdir(parents=True, exist_ok=directory is not None)
    clean = redact_obj(res, red)
    (d / "results.json").write_text(json.dumps(clean, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "README.md").write_text(red(render_readme(res)), encoding="utf-8")
    if log_lines:
        (d / "engine-log-excerpt.txt").write_text(red("\n".join(log_lines)) + "\n", encoding="utf-8")
    return d


# --------------------------------------------------------------------------------------------------------- main
def server_base(host, port) -> str:
    """The address to talk to for a locally started server. The config's `host` is the interface the server
    binds - a specific IP, or a wildcard that is not connectable as written - so it cannot be polled as-is.
    An explicit `--url` bypasses this; there the caller knows the address."""
    host = host or "127.0.0.1"
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)     # wildcard binds accept loopback
    authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{authority}:{port}"


def parse_arguments(argv=None):
    """Validate the actual CLI without starting a server or reading model files."""
    ap = argparse.ArgumentParser(description="Measure this Strata install and write a shareable report (see the top of this file).")
    ap.add_argument("--config", help="the model config to run (default: the newest strata-*.json of this folder)")
    ap.add_argument("--url", help="use the server already running at this address (http://127.0.0.1:8080) instead of starting one")
    ap.add_argument("--port", type=int, help="the port to start the server on (default: the config's)")
    ap.add_argument("--gpu", help="start the server on this GPU only (as the server's --gpu)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_KEY", ""), help="the server's API key, if it has one (or STRATA_KEY)")
    ap.add_argument("--workload-id", type=validate_workload_id, help="fixed prompt-tag ID (1..64 A-Z a-z 0-9 _ -; default: current timestamp)")
    ap.add_argument("--runs", type=int, default=3, help="runs per test (default 3)")
    ap.add_argument("--clients", type=int, default=0, metavar="N", help="also send N requests at once")
    ap.add_argument("--long", action="store_true", help="also a prompt of about 32,768 tokens")
    ap.add_argument("--long-generation", action="store_true", help="also two 32K-input, >=1K-output MTP workloads (thinking on, up to 16K output)")
    ap.add_argument("--long-generation-only", action="store_true", help="run only the new long-generation workloads and warm-up")
    ap.add_argument('--warmup-only', action='store_true',
                    help='run only the selected long-generation warmup history (requires --long-generation-only)')
    ap.add_argument('--standard-warmup', action='store_true',
                    help='use the four regular warmups for exact prefill or near-capacity long generation')
    ap.add_argument("--long-generation-speed-only", action="store_true", help="allow valid zero-draft throughput baselines; keep agreement eligibility separate (requires --long-generation-only)")
    ap.add_argument("--long-generation-workload", choices=tuple(long_generation.WORKLOADS),
                    help="select one diagnostic workload with --long-generation-only; does not qualify the MTP pair")
    ap.add_argument("--long-generation-input-case", choices=long_generation.INPUT_CASES,
                    default=long_generation.STANDARD_INPUT_CASE,
                    help="prompt case (default standard-v5-33k). Counted inputs require --long-generation-only.")
    ap.add_argument("--long-generation-body-sha256", action="append",
                    help="expected body SHA-256 for an exact or dossier generation input, repeated in request order")
    ap.add_argument("--long-generation-max-tokens", type=int, choices=long_generation.OUTPUT_TOKEN_CHOICES,
                    help="finite output budget including thinking (default 16384); use the same budget in both arms")
    ap.add_argument("--long-generation-sampling", choices=long_generation.SAMPLING_PROFILES,
                    help="long-generation requests only: greedy (default) or official qwen-thinking parameters")
    ap.add_argument("--long-generation-seed", type=int,
                    help="qwen-thinking base seed (default 1); each run adds its index, shared by both workloads")
    ap.add_argument("--prefill-only", action="store_true", help="only one short warmup and fresh long prefill requests; thinking on, output capped at 24")
    ap.add_argument('--prefill-scaling', action='store_true',
                    help='characterize six short/long input lengths with thinking, total prefill time and TTFT; separate first long request, then ordered warmed rounds')
    ap.add_argument("--prefill-tokens", type=prefill_token_argument, default=None, help="minimum ACTUAL prompt/read tokens for --prefill-only, 32768..131072 (default 65536)")
    ap.add_argument('--prefill-exact-tokens',type=int,
                    help=f'exact prompt/read count, 32768..{PREFILL_EXACT_MAX_TOKENS}. Uses the fork server count-only extension and implies --prefill-only.')
    ap.add_argument('--prefill-corpus', type=Path, action='append', metavar='FILE',
                    help='UTF-8 text for exact prefill. Repeat to cycle through files in order across runs.')
    ap.add_argument('--prefill-repeat-body', action='store_true',
                    help='repeat one exact prefill body with --runs >= 2 and at most one corpus. Start the '
                         'engine with --prompt-cache 0 --conversation-cache-mib 0 to avoid KV reuse.')
    ap.add_argument('--prefill-short-diagnostic',action='store_true',
                    help='allow exact1024..32767 inputs for length diagnostics;does not qualify long-input speed')
    ap.add_argument('--profile-request-gates',action='store_true',
                    help='diagnostic only: wait for owner acknowledgement around prefill, generation or warmup-only requests')
    ap.add_argument('--profile-startup-gate',action='store_true',
                    help='diagnostic only: admit the initialized model before any warmup;requires --profile-request-gates')
    ap.add_argument("--think", action="store_true", help="leave thinking on (the default suite turns it off)")
    ap.add_argument("--out", help="where to write the results folder (default: bench/results)")
    ap.add_argument("--compare", metavar="DIR", help="a results folder (or its results.json) to put beside this run")
    ap.add_argument("--compare-only", metavar="NEW", help="print --compare of two existing results folders and stop")
    ap.add_argument("--ready-timeout", type=float, default=1800, help="seconds to wait for the model to load")
    ap.add_argument("--fail-fast-engine-error", action="store_true",
                    help="stop after the first returned failed request digest (default off; incompatible with --clients)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.prefill_corpus is not None and a.prefill_exact_tokens is None:
        ap.error('--prefill-corpus requires --prefill-exact-tokens')
    if a.prefill_repeat_body and (a.prefill_exact_tokens is None or a.runs < 2 or len(a.prefill_corpus or ()) > 1):
        ap.error('--prefill-repeat-body needs --prefill-exact-tokens, at least two runs and at most one corpus')
    if a.prefill_short_diagnostic and (a.prefill_exact_tokens is None or a.prefill_exact_tokens>=PREFILL_TOKEN_BOUNDS[0]):
        ap.error('--prefill-short-diagnostic requires --prefill-exact-tokens below32768')
    if a.prefill_exact_tokens is not None:
        try:
            validate_prefill_tokens(a.prefill_exact_tokens, short_diagnostic=a.prefill_short_diagnostic, exact=True)
        except ValueError as error:
            ap.error(str(error))
        if a.prefill_tokens is not None or a.prefill_scaling:
            ap.error('--prefill-exact-tokens cannot combine with --prefill-tokens or --prefill-scaling')
        a.prefill_only = True
        a.prefill_tokens = a.prefill_exact_tokens
    if a.prefill_scaling:
        if a.prefill_only or a.prefill_tokens is not None:
            ap.error('--prefill-scaling selects its own lengths; do not combine with --prefill-only/--prefill-tokens')
        a.prefill_only = True
    a.mode = 'prefill-scaling' if a.prefill_scaling else 'prefill-only' if a.prefill_only else 'suite'
    if a.warmup_only:
        if not a.long_generation_only:
            ap.error('--warmup-only requires --long-generation-only')
        a.mode = 'warmup-only'
    if a.long_generation_workload and not a.long_generation_only:
        ap.error("--long-generation-workload requires --long-generation-only")
    if a.long_generation_speed_only and not a.long_generation_only:
        ap.error("--long-generation-speed-only requires --long-generation-only")
    if a.long_generation_input_case != long_generation.STANDARD_INPUT_CASE and not a.long_generation_only:
        ap.error("counted --long-generation-input-case requires --long-generation-only")
    try:
        long_generation.validate_exact_body_hashes(a.long_generation_body_sha256, a.long_generation_input_case,
                                                   a.long_generation_workload, max(1, a.runs))
    except ValueError as error:
        ap.error(str(error))
    if a.standard_warmup and not (a.prefill_exact_tokens is not None or
                                  a.long_generation_input_case in long_generation.EXACT_INPUT_CASES):
        ap.error('--standard-warmup requires exact prefill or near-capacity long generation')
    if a.long_generation_input_case == long_generation.DOSSIER_INPUT_CASE and a.long_generation_workload not in (None, "varied-prose"):
        ap.error("the methods dossier uses the varied-prose workload")
    if a.long_generation_max_tokens is not None and not (a.long_generation or a.long_generation_only):
        ap.error("--long-generation-max-tokens requires --long-generation or --long-generation-only")
    a.long_generation_max_tokens = a.long_generation_max_tokens or long_generation.MAX_OUTPUT_TOKENS
    if a.long_generation_sampling is not None and not (a.long_generation or a.long_generation_only):
        ap.error("--long-generation-sampling requires --long-generation or --long-generation-only")
    a.long_generation_sampling = a.long_generation_sampling or "greedy"
    try:
        plan = long_generation.sampling_plan(a.long_generation_sampling, a.long_generation_seed)
        long_generation.sampling_request(plan, max(1, a.runs) - 1)
    except ValueError as error:
        ap.error(str(error))
    if a.fail_fast_engine_error and a.clients:
        ap.error("--fail-fast-engine-error cannot be combined with --clients")
    if a.prefill_tokens is not None and not a.prefill_only:
        ap.error("--prefill-tokens requires --prefill-only")
    if a.profile_request_gates and not (a.prefill_only or a.long_generation_only):
        ap.error('--profile-request-gates requires --prefill-only or --long-generation-only')
    if a.profile_startup_gate and not a.profile_request_gates:
        ap.error('--profile-startup-gate requires --profile-request-gates')
    if a.prefill_only and (a.clients or a.long or a.long_generation or a.long_generation_only or a.compare_only):
        ap.error("--prefill-only cannot be combined with other suite scopes or --compare-only")
    if a.prefill_only and a.runs<1:
        ap.error("--prefill-only needs positive --runs")
    if a.prefill_only:
        a.think=True
    a.prefill_tokens=a.prefill_tokens or 65536
    if a.compare_only and not a.compare:
        ap.error('--compare-only NEW needs --compare OLD')
    return a


def main(argv=None) -> int:
    a = parse_arguments(argv)
    say = (lambda *x, **k: None) if a.quiet else (lambda *x, **k: print(*x, **k, flush=True))

    if a.compare_only:
        print(compare_table(load_results(Path(a.compare)), load_results(Path(a.compare_only))))
        return 0

    corpus = None
    if a.prefill_corpus is not None:
        try:
            corpus = [path.read_bytes().decode("utf-8") for path in a.prefill_corpus]
            if any(not text.strip() for text in corpus):
                raise ValueError("a prefill corpus is empty")
        except (OSError, ValueError) as error:
            print(f"Cannot read prefill corpus: {error}", file=sys.stderr)
            return 2

    cfg_path, cfg, proc, log_path = None, None, None, None
    if a.config or not a.url:
        if a.config:
            cfg_path = Path(a.config)
            if not cfg_path.is_absolute() and not cfg_path.exists():
                cfg_path = ROOT / a.config
        else:
            found = find_configs()
            if found:
                cfg_path = found[0]
                if len(found) > 1:
                    say(f"Several models are installed; using {cfg_path.name} (the one used last). Pick another with --config FILE.")
        if cfg_path is None or not cfg_path.is_file():
            print("No Strata model is set up in this folder: run START-HERE.bat (Windows) or ./setup.sh (Linux) first, "
                  "or give --url of a running server.", file=sys.stderr)
            return 2
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    key = a.api_key or ((cfg or {}).get("api_key") or "")
    if a.url:
        base = a.url.rstrip("/")
    else:
        port = a.port or int(cfg.get("port", 8080))
        base = server_base(cfg.get("host"), port)
    red = redactor(key=key)
    started = False
    startup_health_monotonic_ns = None
    try:
        if is_strata(base, key):
            say(f"Using the Strata server already running at {base}.")
        elif a.url:
            print(f"No Strata server answers at {base}.", file=sys.stderr)
            return 2
        else:
            if try_json(base, "/health", key, 3) is not None:
                print(f"Port {port} is used by something that is not Strata: pass --port N.", file=sys.stderr)
                return 2
            log_path = Path(tempfile.gettempdir()) / f"strata-bench-{os.getpid()}.log"
            say(f"Starting {cfg_path.name} on port {port} (loading takes 1-3 minutes; the PC may be slow meanwhile) ...")
            proc = start_server(cfg_path, port, a.gpu, log_path)
            started = True
            if not wait_ready(base, key, proc, a.ready_timeout, say):
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:] if log_path.exists() else []
                print("The server did not become ready. Last log lines:\n" + red("\n".join(tail)), file=sys.stderr)
                return 1
            if a.profile_request_gates:
                startup_health_monotonic_ns = time.monotonic_ns()
        t0 = time.time()
        pre = collect_machine(base, key, cfg)
        parent = Path(a.out) if a.out else ROOT / "bench" / "results"
        directory = unique_dir(parent, results_dir_name(pre, datetime.date.today().isoformat()))
        directory.mkdir(parents=True)
        journal = RequestJournal(directory, red)
        suite = Suite(base, key, pre.get("context"), max(1, a.runs), a.think, log=say, want_clients=a.clients, want_long=a.long,
                      want_long_generation=a.long_generation or a.long_generation_only,
                      long_generation_only=a.long_generation_only, journal=journal,
                      fail_fast_engine_error=a.fail_fast_engine_error, workload_id=a.workload_id,
                      prefill_only=a.prefill_only, prefill_tokens=a.prefill_tokens,
                      generation_workload=a.long_generation_workload,
                      generation_speed_only=a.long_generation_speed_only,
                      generation_max_tokens=a.long_generation_max_tokens,
                      generation_sampling=a.long_generation_sampling, generation_seed=a.long_generation_seed,
                      generation_input_case=a.long_generation_input_case,
                      generation_body_hashes=a.long_generation_body_sha256,
                      characterize_prefill=a.prefill_scaling, prefill_exact_tokens=a.prefill_exact_tokens,
                      short_prefill_diagnostic=a.prefill_short_diagnostic, prefill_corpus=corpus,
                      prefill_repeat_body=a.prefill_repeat_body, warmup_only=a.warmup_only,
                      standard_warmup=a.standard_warmup,
                      request_gate=profile_request_gate if a.profile_request_gates else None)
        journal.append("identity", "suite", source=client_fingerprint(), **suite.generation_case_metadata(),
                       **suite.generation_sampling_metadata(),
                       long_generation_speed_only=a.long_generation_speed_only,
                       long_generation_max_tokens=a.long_generation_max_tokens,
                       model=pre.get("model"), quant=pre.get("quant"), context=pre.get("context"),
                       thinking=a.think, long_generation_thinking=long_generation.THINKING,
                       workload_version=suite.generation_version(), requested_runs=max(1, a.runs),
                       fail_fast_engine_error=suite.fail_fast_engine_error, workload=suite.workload_identity(),
                       mode=a.mode,
                       prefill_plan=suite.prefill_plan() if a.prefill_only else None)
        slots = pre.get("parallel_slots") or 1
        if a.clients and a.clients > slots:
            say(f"Note: the server runs {slots} request(s) at a time (--batch), so {a.clients} clients will partly wait their turn.")
        say("Running warmup-only diagnostic ..." if a.warmup_only else
            "Running prefill-only diagnostic ..." if a.prefill_only else "Running the suite (long generation may take much longer than the standard suite) ..."
            if suite.want_long_generation else "Running the suite (about 3-10 minutes) ...")
        try:
            terminal_error = None
            try:
                if a.profile_startup_gate:
                    profile_request_gate('ready', 'startup', -1)
                out = suite.run()
            except EngineRequestError as error:
                terminal_error = error
                out = suite.out
            # Do not ask a failed server for post-run metadata.
            machine = pre if terminal_error else collect_machine(base, key, cfg)
            if not machine.get("gpu"):
                machine["gpu"] = pre.get("gpu")
            res = {"schema": SCHEMA, "tool": "tools/strata_bench.py", "date": datetime.date.today().isoformat(),
                   "params": {**suite.generation_case_metadata(), **suite.generation_sampling_metadata(), "mode":a.mode, "prefill_exact_tokens":a.prefill_exact_tokens, "prefill_short_diagnostic":a.prefill_short_diagnostic, "prefill_tokens":a.prefill_tokens if a.prefill_only and not a.prefill_scaling else None, "workload": suite.workload_identity(), "fail_fast_engine_error": suite.fail_fast_engine_error, "runs": suite.runs, "think": a.think, "clients": a.clients, "long": a.long, "started_server": started,
                              "long_generation": suite.want_long_generation, "long_generation_only": a.long_generation_only,
                              "long_generation_speed_only": a.long_generation_speed_only,
                              "long_generation_max_tokens": a.long_generation_max_tokens,
                              "command": "python tools/strata_bench.py" + "".join(
                                  f" {x}" for x in (f"--clients {a.clients}" if a.clients else "", "--long" if a.long else "",
                                                    "--think" if a.think else "",
                                                    "--long-generation-speed-only" if a.long_generation_speed_only else "",
                                                    f"--long-generation-max-tokens {a.long_generation_max_tokens}" if suite.want_long_generation else "",
                                                    f"--long-generation-sampling {a.long_generation_sampling} --long-generation-seed {suite.generation_sampling['request_parameters']['seed']}" if suite.want_long_generation and a.long_generation_sampling != "greedy" else "",
                                                    f"--long-generation-input-case {a.long_generation_input_case}" if suite.generation_case_metadata() else "",
                                                    f"--long-generation-workload {a.long_generation_workload}" if a.long_generation_workload else "",
                                                    '--prefill-scaling' if a.prefill_scaling else f"--prefill-exact-tokens {a.prefill_exact_tokens}" if a.prefill_exact_tokens is not None else f"--prefill-only --prefill-tokens {a.prefill_tokens}" if a.prefill_only else "",
                                                    '--prefill-short-diagnostic' if a.prefill_short_diagnostic else '',
                                                    '--prefill-repeat-body' if a.prefill_repeat_body else '',
                                                    '--warmup-only' if a.warmup_only else '',
                                                    '--standard-warmup' if a.standard_warmup else '',
                                                    f"--workload-id {a.workload_id}" if a.workload_id is not None else "",
                                                    "--fail-fast-engine-error" if a.fail_fast_engine_error else "", f"--runs {a.runs}" if a.runs != 3 else "",
                                                    "--long-generation-only" if a.long_generation_only else
                                                    "--long-generation" if a.long_generation else "") if x)},
                   "elapsed_s": time.time() - t0, "machine": machine, "results": out,
                   "comparison_identity": {**suite.generation_case_metadata(), **suite.generation_sampling_metadata(), "mode":a.mode, "prefill_plan":suite.prefill_plan() if a.prefill_only else None, "workload": suite.workload_identity(), "client": client_fingerprint(), "thinking": a.think,
                       "long_generation_speed_only": a.long_generation_speed_only,
                       "long_generation_max_tokens": a.long_generation_max_tokens,
                       "reasoning_budget_tokens": 0, "temperature": 0, "model": machine.get("model"),
                       "quant": machine.get("quant"), "context": machine.get("context"),
                       "long_generation_version": suite.generation_version(),
                       "long_generation_thinking": long_generation.THINKING,
                       "long_generation_instructions": long_generation.WORKLOADS,
                       "calibration": [suite.tokens_per_word, suite.overhead],
                       "agent_files": [(n, hashlib.sha256(v.encode()).hexdigest()) for n, v in ([] if a.prefill_only else suite.agent_files())],
                       "agent_max_tokens": AGENT_THINK_MAX_TOKENS if a.think else AGENT_MAX_TOKENS},
                   "complete": terminal_error is None}
            if startup_health_monotonic_ns is not None:
                res["startup_health_monotonic_ns"] = startup_health_monotonic_ns
            if a.prefill_only or a.warmup_only:
                res["qualified"]=False
            if terminal_error is not None:
                res.update(terminal="failed", qualified=False, terminal_failure=out["terminal_failure"])
                # Save JSON before rendering: a partial suite need not support every report table.
                partial = directory / "results.tmp"
                with partial.open("w", encoding="utf-8") as handle:
                    json.dump(redact_obj(res, red), handle, indent=1, ensure_ascii=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(partial, directory / "results.json")
                journal.state(terminal="failed", complete=False, qualified=False,
                              error=str(terminal_error)[:300])
                if a.prefill_only:
                    (directory / "README.md").write_text(red(render_readme(res)),encoding="utf-8")
                say("Benchmark stopped after a failed request; partial results: " + str(directory / "results.json"))
                return 1
            parent = Path(a.out) if a.out else ROOT / "bench" / "results"
            d = write_results(res, parent, red, log_excerpt(log_path) if log_path else [], directory=directory)
            journal.state(complete=True, terminal="complete", qualified=False)
        except BaseException as error:
            journal.state(terminal=("interrupted" if isinstance(error,(KeyboardInterrupt,SystemExit)) else "failed") if a.prefill_only else ("failed" if suite.out.get("terminal_failure") else "interrupted"),
                          complete=False, qualified=False, error=repr(error)[:300])
            if a.prefill_only:
                partial={"schema":SCHEMA,"tool":"tools/strata_bench.py","date":datetime.date.today().isoformat(),
                         "params":{"mode":a.mode,"prefill_exact_tokens":a.prefill_exact_tokens,"prefill_short_diagnostic":a.prefill_short_diagnostic,"prefill_tokens":a.prefill_tokens if not a.prefill_scaling else None,"think":True,
                                   "runs":suite.runs,"workload":suite.workload_identity(),"started_server":started},
                         "comparison_identity":{"mode":a.mode,"prefill_plan":suite.prefill_plan(),
                                                "workload":suite.workload_identity(),"client":client_fingerprint()},
                         "elapsed_s":time.time()-t0,"machine":pre,"results":suite.out,"complete":False,
                         "qualified":False,"terminal":"interrupted" if isinstance(error,(KeyboardInterrupt,SystemExit)) else "failed","terminal_failure":repr(error)[:300]}
                target=directory/"results.tmp"
                with target.open("w",encoding="utf-8") as handle:
                    json.dump(redact_obj(partial,red),handle,indent=1,ensure_ascii=False)
                    handle.flush();os.fsync(handle.fileno())
                os.replace(target,directory/"results.json")
                (directory/"README.md").write_text(red(render_readme(partial)),encoding="utf-8")
            elif suite.want_long_generation:
                partial = dict(schema=SCHEMA, tool="tools/strata_bench.py",
                    date=datetime.date.today().isoformat(), complete=False, qualified=False,
                    terminal="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                    terminal_failure=repr(error)[:300], elapsed_s=time.time()-t0, machine=pre, results=suite.out,
                    params=dict(**suite.generation_case_metadata(), **suite.generation_sampling_metadata(), mode=a.mode, runs=suite.runs,
                        workload=suite.workload_identity(), long_generation=True, long_generation_only=a.long_generation_only,
                        long_generation_max_tokens=a.long_generation_max_tokens,
                        long_generation_speed_only=a.long_generation_speed_only, started_server=started),
                    comparison_identity=dict(**suite.generation_case_metadata(), **suite.generation_sampling_metadata(), mode=a.mode,
                        workload=suite.workload_identity(), client=client_fingerprint(),
                        long_generation_version=suite.generation_version()))
                target = directory / "results.tmp"
                with target.open("w", encoding="utf-8") as handle:
                    json.dump(redact_obj(partial, red), handle, indent=1, ensure_ascii=False)
                    handle.flush(); os.fsync(handle.fileno())
                os.replace(target, directory / "results.json")
            raise
        say("\nResults (median, range over the runs):")
        say(red(short_table(res)))
        if out["failures"] or out["skipped"]:
            say(f"  ({len(out['failures'])} failed request(s), {len(out['skipped'])} skipped test(s): see the report)")
        if a.compare:
            say("\nCompared with " + a.compare + ":")
            say(red(compare_table(load_results(Path(a.compare)), redact_obj(res, lambda s: s))))
        try:
            shown = d.relative_to(ROOT)
        except ValueError:
            shown = d
        say(f"\nReport: {shown / 'README.md'}")
        if suite.want_long_generation and (out["failures"] or "long-generation" in out["skipped"]):
            return 1
        if suite.want_long_generation and suite.generation_workload is not None:
            say("Diagnostic subset only: the strong/weak MTP pair remains unqualified.")
        elif suite.want_long_generation and not suite.generation_speed_only and suite.runs >= 3 and not out["long_generation"]["classification"]["qualified"]:
            return 1
        if suite.want_long_generation and suite.runs < 3:
            say("Pilot execution only: fewer than three runs cannot qualify the strong/weak MTP pair.")
        return 1 if out["failures"] and not any(out[k] for k in ("chat", "prompts", "agent")) else 0
    finally:
        if started:
            stop_server(proc)


if __name__ == "__main__":
    sys.exit(main())
