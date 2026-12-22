"""Launch the verified G25 API and print Strata counters for external clients."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PORT = 18084


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def metrics(key):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/metrics?requests=all",
                                 headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def cpu_seconds(server):
    children = Path(f"/proc/{server.pid}/task").glob("*/children")
    ids = {pid for path in children for pid in path.read_text().split()}
    samples = {}
    for pid in ids:
        stat = Path(f"/proc/{pid}/stat")
        try:
            fields = stat.read_text().split()
        except FileNotFoundError:
            continue
        if fields[1] == "(strata)":
            samples[pid] = (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")
    return samples


@contextlib.contextmanager
def panel(key):
    sys.path.insert(0, str(ROOT / "bench/sycl/row_int"))
    from capture import STATE, SOURCE, LOCK, digest, env, inputs
    with LOCK.open("r") as lock, tempfile.TemporaryDirectory(prefix="strata-api-") as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs()
        os.environ["STRATA_ROW_OBSERVER"] = str(STATE / "build")
        from observe import assets
        assets()
        config = STATE / "serve.json"
        require(digest(config) == "d1072d5d8ce7fe4cdf54acd9a44103e1ddcf2a2ab18ed7dbb5b317ca8f71a8da", config)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", PORT))
        child = env()
        child.update(STRATA_KEEP_LEFTOVERS="1", STRATA_QWEN4_LAYER_MAJOR="1", HOME=tmp, STRATA_API_KEY=key)
        py = Path.home() / ".local/share/strata-sycl/venv/bin/python"
        cmd = [py, "-B", SOURCE / "engine/sycl/serve/server_intel.py", "--engine", "strata",
               "--config", config, "--host", "127.0.0.1", "--port", str(PORT), "--offline"]
        with tempfile.TemporaryFile() as log:
            server = sp.Popen(cmd, cwd=SOURCE / "terminal", env=child, stdout=log,
                              stderr=sp.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 240
                while True:
                    require(server.poll() is None and time.monotonic() < deadline, "server startup")
                    try:
                        metrics(key)
                        break
                    except OSError:
                        time.sleep(1)
                yield server
            except Exception:
                print(os.pread(log.fileno(), 2000, max(0, log.tell()-2000)), flush=True)
                raise
            finally:
                if server.poll() is None:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(30)
                    except sp.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait()



def main():
    require(len(sys.argv) == 2, "published revision required")
    original = sp.check_output(["git", "-C", ROOT, "show", sys.argv[1] + ":bench/sycl/panel_api.py"])
    require(original == Path(__file__).read_bytes(), "controller")
    key = secrets.token_hex(32)
    with panel(key) as server:
        keyfile = Path.cwd() / "panel.key"
        with open(keyfile, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as handle:
            handle.write(key)
        try:
            count = 0
            print("ready", server.pid, flush=True)
            while server.poll() is None:
                snapshot = metrics(key)
                records = snapshot["requests"][::-1]
                require(len(records) >= count, "history truncated")
                for record in records[count:]:
                    fields = ("prompt_tokens", "prompt_read", "reused", "output_tokens",
                              "prompt_ms", "decode_ms", "drafts_accepted", "drafts_offered",
                              "first_engine_token_s", "finish")
                    print("turn", json.dumps({k: record.get(k) for k in fields}),
                          "cpu_s", cpu_seconds(server), flush=True)
                count = len(records)
                time.sleep(1)
            raise RuntimeError("server exited")
        finally:
            keyfile.unlink()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
