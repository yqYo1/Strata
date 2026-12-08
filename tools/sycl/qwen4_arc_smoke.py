#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Check one pinned text turn; this is not a performance benchmark."""
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from qwen4_arc import CONTEXT, PORT

MODEL_ID = "qwen4-35b-a3b-ud-q4_k_xl"
BASE = f"http://127.0.0.1:{PORT}"


def request(path, body=None, timeout=2):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE + path, data=data, headers={"Content-Type": "application/json"}),
                 timeout=timeout) as reply:
        return json.load(reply)


def main():
    launch = Path(__file__).with_name("qwen4_arc.sh")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))  # never send the test to an existing server
    with subprocess.Popen(["bash", str(launch), "serve"]) as proc:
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
                if ready.get("model") != MODEL_ID or ready.get("family") != "qwen4":
                    raise RuntimeError(f"unexpected /health response: {ready}")
                if ready.get("loaded"):
                    break
                time.sleep(2)
            if ready.get("max_context") != CONTEXT:
                raise RuntimeError(f"unexpected context: {ready}")
            response = request("/v1/chat/completions", {
                "model": MODEL_ID, "messages": [{"role": "user", "content":
                    "Calculate 17 plus 25. Give the final answer as a number."}],
                "temperature": 0, "max_tokens": 160, "reasoning_effort": "low",
            }, timeout=180)
            choice = response["choices"][0]
            message = choice["message"]
            usage = response["usage"]
            final = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            if "42" not in final or not 0 < usage["completion_tokens"] <= 160:
                raise RuntimeError(f"unexpected output: {choice['finish_reason']}, {final!r}, {usage}")
            print(json.dumps({"model": MODEL_ID, "context": CONTEXT, "finish": choice["finish_reason"],
                              "usage": usage, "final": final, "reasoning_present": bool(reasoning)}), flush=True)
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
