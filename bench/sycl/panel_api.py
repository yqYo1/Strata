"""Launch the verified G25 API and print Strata counters for external clients."""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import resource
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
    ids = set()
    for path in children:
        try:
            ids.update(path.read_text().split())
        except FileNotFoundError:
            # Short-lived HTTP threads can exit between enumeration and read.
            continue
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


def cached_config(path):
    cfg = json.loads(path.read_text())
    args = cfg["args"]
    require(args.count("--prompt-cache") == 1, "ambiguous prompt cache")
    args[args.index("--prompt-cache") + 1] = "2"
    return cfg


def long_requests(cfg, child):
    # Keep the exact native token streams used by the long-input controls.
    from placement import regular, request, timed
    cases = [
        ("summary", request().replace(b"GEN 8 ", b"GEN 4096 ", 1),
         "a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88"),
        ("ja", regular(True)[0],
         "885007b15ef04db56edf2119347a2395c8e3ffff94b251e82667cfa6c9aef256"),
    ]
    for label, wire, expected in cases:
        require(hashlib.sha256(wire).hexdigest() == expected, label)
        print("cold process", label, expected, flush=True)
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        result = timed([cfg["exe"], "--serve", *cfg["args"]], child, wire)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        done, = re.findall(rb"^DONE .+$", result.stdout, re.M)
        fields = done.split()
        tokens = re.findall(rb"^T (\d+)", result.stdout, re.M)
        print(label, done.decode(), "ids", hashlib.sha256(b",".join(tokens)).hexdigest(),
              "process_cpu_s", after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
              flush=True)
        require(result.returncode == 0 and b"ERR " not in result.stdout and
                fields[2] == fields[14] == b"32769" and fields[8] == b"0" and
                len(tokens) == int(fields[1]) and fields[5] in (b"length", b"stop") and
                0 <= int(fields[6]) <= int(fields[7]) and int(fields[7]) > 0, label)
        require(not re.search(rb"validation.*error|checksum mismatch|device lost", result.stderr, re.I),
                "engine fault")


def stall_lines(fd, end):
    tail = os.pread(fd, 65536, max(0, end-65536)).splitlines()
    starts = [i for i,line in enumerate(tail) if line.startswith(b"strata serve: stall report (engine ")]
    if not starts:
        return
    for line in tail[starts[-1]:starts[-1]+24]:
        if line.startswith((b"strata serve: stall report", b"  expert pool",
                            b"  verify window", b"  threads waiting on the disk",
                            b"  memory:", b"  2 s later:")):
            yield line[:512].decode("utf-8","replace")


@contextlib.contextmanager
def panel(key, suite, *, idle=False):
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
        cfg = cached_config(config)
        if idle:
            require(not suite, "idle survey uses a separate server")
            args = cfg["args"]
            for flag, value in (("--max-context", "1048576"), ("--prefill", "2048")):
                require(args.count(flag) == 1, flag)
                args[args.index(flag)+1] = value
            args.extend(["--kv-resident", "20480"])
            cfg.update(answer_room=False, reasoning_budget_tokens=0)
        config = Path(tmp) / "serve.json"
        config.write_text(json.dumps(cfg))
        print("cached configuration", digest(config), flush=True)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", PORT))
        child = env()
        child.update(STRATA_KEEP_LEFTOVERS="1", STRATA_QWEN4_LAYER_MAJOR="1", HOME=tmp, STRATA_API_KEY=key)
        if suite:
            long_requests(cfg, child)
        py = Path.home() / ".local/share/strata-sycl/venv/bin/python"
        cmd = [py, "-B", SOURCE / "engine/sycl/serve/server_intel.py", "--engine", "strata",
               "--config", config, "--host", "127.0.0.1", "--port", str(PORT), "--offline"]
        if idle:
            # Isolate ordinary chunked PP from the cached layer-major stalls.
            child.update(STRATA_ROPE_TABLE="1", STRATA_QWEN4_LAYER_MAJOR="0",
                         STRATA_PF_XMX="1", STRATA_PF_XMX_GU_MAX="2049", STRATA_PREFILL_STREAM_ALL="0",
                         STRATA_SYCL_BMG_EXPERT_WINDOW="0", STRATA_QWEN4_PREFILL_REPORT="1")
            child["SURVEY_LIMITS"] = os.environ["SURVEY_LIMITS"]
            cmd[2:2] = [ROOT / "bench/sycl/terminal_idle.py", "server"]
        with tempfile.TemporaryFile() as log:
            if idle:
                # The worker separately opens /dev/stderr for append. Keep
                # the server's writes from overwriting the worker's report.
                flags = fcntl.fcntl(log, fcntl.F_GETFL)
                fcntl.fcntl(log, fcntl.F_SETFL, flags | os.O_APPEND)
            server = sp.Popen(cmd, cwd=SOURCE / "terminal", env=child, stdout=log,
                              stderr=sp.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 240
                while True:
                    require(server.poll() is None and time.monotonic() < deadline, "server startup")
                    try:
                        require(metrics(key)["totals"]["requests"] == 0, "nonempty server")
                        break
                    except OSError:
                        time.sleep(1)
                if idle:
                    server.route_fd = log.fileno()
                yield server
            except Exception:
                end = os.fstat(log.fileno()).st_size
                if idle:
                    for line in stall_lines(log.fileno(), end):
                        print(line, flush=True)
                print(os.pread(log.fileno(), 2000, max(0, end-2000)), flush=True)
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
    suite = sys.argv[2:] == ["--suite"]
    require(len(sys.argv) == 2 or suite, "published revision and optional --suite required")
    if suite:
        sys.argv.pop()
    original = sp.check_output(["git", "-C", ROOT, "show", sys.argv[1] + ":bench/sycl/panel_api.py"])
    require(original == Path(__file__).read_bytes(), "controller")
    key = secrets.token_hex(32)
    with panel(key, suite) as server:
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
                for index, record in enumerate(records[count:], start=count):
                    if index == 0:
                        require(record["reused"] == 0, "cross-workload cache reuse")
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
