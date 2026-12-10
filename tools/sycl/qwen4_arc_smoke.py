#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Check one pinned text turn; this is not a performance benchmark."""
import argparse
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from qwen4_arc import CONTEXT, ENGINES, KV_CHOICES, MAX_CONTEXT, MODEL_IDS, PORT

BASE = f"http://127.0.0.1:{PORT}"


def request(path, body=None, timeout=2):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE + path, data=data, headers={"Content-Type": "application/json"}),
                 timeout=timeout) as reply:
        return json.load(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=ENGINES, default="0178-opt")
    parser.add_argument("--model", choices=MODEL_IDS, default="unsloth")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--engram", choices=("ssd", "ram"), default="ssd")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--profile", choices=("uniform", "calibrated"), default=None)
    parser.add_argument("--kv", choices=KV_CHOICES, default=None)
    parser.add_argument("--kv-resident", type=int, default=None)
    lm_group = parser.add_mutually_exclusive_group()
    lm_group.add_argument("--layer-major", dest="layer_major", action="store_true", default=None)
    lm_group.add_argument("--no-layer-major", dest="layer_major", action="store_false")
    parser.add_argument("--spec", type=int, default=None)
    parser.add_argument("--mtp-q4", choices=("off", "proj", "head", "all"), default=None)
    parser.add_argument("--mtp-hnorm", choices=("pooled", "stream"), default=None)
    opt = parser.parse_args()
    if not CONTEXT <= opt.context <= MAX_CONTEXT:
        parser.error(f"--context must be between {CONTEXT} and {MAX_CONTEXT}")
    model_id = MODEL_IDS[opt.model]
    launch = Path(__file__).with_name("qwen4_arc.sh")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))  # never send the test to an existing server
    args = ["bash", str(launch), "--engine", opt.engine, "serve", "--model", opt.model,
            "--engram", opt.engram, "--context", str(opt.context)]
    if opt.profile is not None:
        args += ["--profile", opt.profile]
    if opt.kv is not None:
        args += ["--kv", opt.kv]
    if opt.kv_resident is not None:
        args += ["--kv-resident", str(opt.kv_resident)]
    if opt.layer_major is True:
        args += ["--layer-major"]
    elif opt.layer_major is False:
        args += ["--no-layer-major"]
    if opt.mtp:
        args += ["--mtp"]
        if opt.mtp_q4 is not None:
            args += ["--mtp-q4", opt.mtp_q4]
        if opt.mtp_hnorm is not None:
            args += ["--mtp-hnorm", opt.mtp_hnorm]
    if opt.spec is not None:
        args += ["--spec", str(opt.spec)]
    with subprocess.Popen(args) as proc:
        try:
            deadline = time.monotonic() + 600
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode} before readiness")
                if time.monotonic() >= deadline:
                    raise TimeoutError("server did not become ready")
                try:
                    ready = request("/health")
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(2)
                    continue
                if ready.get("model") != model_id or ready.get("family") != "qwen4":
                    raise RuntimeError(f"unexpected /health response: {ready}")
                if ready.get("loaded"):
                    break
                time.sleep(2)
            if ready.get("max_context") != opt.context:
                raise RuntimeError(f"unexpected context: {ready}")
            response = request("/v1/chat/completions", {
                "model": model_id, "messages": [{"role": "user", "content":
                    "Calculate 17 plus 25. Give the final answer as a number."}],
                "temperature": 0, "max_tokens": 160, "reasoning_effort": "low",
            }, timeout=180)
            choice = response["choices"][0]
            message = choice["message"]
            usage = response["usage"]
            final = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            if "42" not in final or not reasoning or not 0 < usage["completion_tokens"] <= 160:
                raise RuntimeError(f"unexpected output: {choice['finish_reason']}, {final!r}, {usage}")
            if opt.mtp:
                metrics = request("/metrics?format=json")
                # The server can retry without MTP if VRAM placement fails.
                effective = metrics["engine"].get("drafting")
                if effective != "mtp":
                    raise RuntimeError(f"MTP did not remain active: {effective!r}")
            print(json.dumps({"model": model_id, "context": opt.context, "finish": choice["finish_reason"],
                              "usage": usage, "final": final, "reasoning_present": bool(reasoning),
                              "engram": opt.engram, "mtp": opt.mtp}), flush=True)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise RuntimeError("server did not stop normally")
    if proc.returncode not in (0, 130):
        raise RuntimeError(f"unexpected server exit: {proc.returncode}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        sys.exit(f"Qwen4 Arc smoke: {exc}")
