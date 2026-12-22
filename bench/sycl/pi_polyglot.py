"""Pi editing smoke test on pinned Exercism tasks. No leaderboard score."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "ghq/github.com/Aider-AI/polyglot-benchmark"
REVISION = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
TASKS = ("grade-school", "phone-number", "dominoes")
PI = Path("/nix/store/h27rjbijzailqyynvnrjq0jq9zpan72z-pi-1.10.0/bin/pi")
IMAGE = "eb3fc13f63205fb5cd9b2677d181e42cfaee5bfe23e1381e0112588a9bfe8cec"
POD = ["/usr/bin/podman", "run", "--rm", "--pull=never", "--read-only",
       "--cap-drop=all", "--security-opt=no-new-privileges", "--pids-limit=96",
       "--memory=1g", "--workdir=/work"]
MODEL = "qwen4-35b-a3b-unbound-q4_k_m"
PORT = 18084


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def output(*args):
    return sp.check_output(args, text=True).strip()


def fixture(task, name):
    path = f"python/exercises/practice/{task}/{name}"
    return sp.check_output(["git", "-C", DATA, "show", f"{REVISION}:{path}"])


def metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        return json.load(r)


def score(task, solution, folder):
    name = task.replace("-", "_")
    (folder / f"{name}.py").write_bytes(solution)
    (folder / f"{name}_test.py").write_bytes(fixture(task, f"{name}_test.py"))
    result = sp.run([*POD, "--network=none", "--timeout=25", "-v", f"{folder}:/work:ro",
                     IMAGE, "python", "-B", "-m", "unittest", f"{name}_test"],
                    capture_output=True, timeout=60)
    summary = re.search(rb"Ran (\d+) tests?", result.stderr)
    count = int(summary[1]) if summary else 0
    return dict(tests=count, passed=result.returncode == 0 and count > 0,
                status=result.returncode, test_tail=result.stderr[-200:].decode(errors="replace"))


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


def run_task(task, args, mounts, server):
    name = task.replace("-", "_") + ".py"
    docs = output("git", "-C", DATA, "ls-tree", "--name-only",
                  f"{REVISION}:python/exercises/practice/{task}/.docs").splitlines()
    require("instructions.md" in docs, docs)
    prompt = f"Implement {name} in the current directory. Read the stub, then edit or write the file. " \
             "Do not change other files. Tests run separately.\n\n"
    for doc in ("instructions.md", "instructions.append.md"):
        if doc in docs:
            prompt += fixture(task, ".docs/" + doc).decode() + "\n"
    with tempfile.TemporaryDirectory(prefix="strata-pi-") as tmp:
        work, agent, tests = (Path(tmp) / n for n in ("work", "agent", "tests"))
        for folder in (work, agent, tests):
            folder.mkdir()
        stub = fixture(task, name)
        target = work / name
        target.write_bytes(stub)
        provider = dict(baseUrl=args.base_url, api="openai-completions", apiKey="local",
                        models=[dict(id=args.model, contextWindow=65536, maxTokens=4096)])
        (agent / "models.json").write_text(json.dumps({"providers": {"bench": provider}}))
        cmd = [*POD, "--network=slirp4netns:allow_host_loopback=true", "--timeout=360",
               "-e", "PI_OFFLINE=1", "-e", "HOME=/tmp", "-e", "PI_CODING_AGENT_DIR=/agent",
               "-v", f"{work}:/work", "-v", f"{agent}:/agent", *mounts, IMAGE, PI,
               "--provider", "bench", "--model", args.model, "--no-session", "--no-extensions",
               "--no-mcp", "--no-skills", "--no-context-files", "--no-prompt-templates",
               "--tools", "read,edit,write", "--mode", "json", "-p", prompt]
        before = metrics(PORT)["totals"] if args.panel else None
        cpu = cpu_seconds(server) if server else {}
        start = time.monotonic()
        run = sp.run(cmd, capture_output=True, timeout=400)
        wall = time.monotonic() - start
        stats = {}
        if before is not None:
            after = metrics(PORT)
            used = cpu_seconds(server)
            stats = {k: after["totals"][k] - before[k] for k in
                     ("requests", "prompt_tokens", "reused", "prompt_ms", "output_tokens",
                      "decode_ms", "drafts_accepted", "drafts_offered")}
            stats["engine_cpu_s"] = {pid: round(t - cpu.get(pid, 0), 3) for pid, t in used.items()}
            require(0 < stats["requests"] <= len(after["requests"]), "incomplete per-turn history")
            for turn in reversed(after["requests"][:stats["requests"]]):
                print("turn", task, {k: turn.get(k) for k in ("prompt_tokens", "reused",
                      "output_tokens", "prompt_ms", "decode_ms", "drafts_accepted", "drafts_offered",
                      "first_engine_token_s", "finish")})
        events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith(b"{")]
        tools = [e.get("toolName") for e in events if e.get("type") == "tool_execution_start"]
        require(target.is_file() and not target.is_symlink() and target.stat().st_size < 262144, task)
        solution = target.read_bytes()
        result = score(task, solution, tests)
        print("task", task, json.dumps(dict(wall=round(wall, 3), tools=tools, pi=run.returncode,
              changed=stub != solution, solution=hashlib.sha256(solution).hexdigest(),
              **stats, **result)), flush=True)
        if run.returncode or not tools:
            print("pi failure", run.stderr[-400:], run.stdout[-500:], flush=True)
            raise RuntimeError("incomplete agent run")


@contextlib.contextmanager
def panel():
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
            probe.bind(("127.0.0.1", PORT))
        child = env()
        child.update(STRATA_KEEP_LEFTOVERS="1", STRATA_QWEN4_LAYER_MAJOR="1", HOME=tmp)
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
                        metrics(PORT)
                        break
                    except OSError:
                        time.sleep(1)
                yield server
            except BaseException:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("revision")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--panel", action="store_true")
    group.add_argument("--base-url", help="OpenAI-compatible URL reachable from the container")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    require(output("git", "-C", ROOT, "rev-parse", "HEAD") == args.revision, "revision")
    require(sp.check_output(["git", "-C", ROOT, "show", args.revision + ":bench/sycl/pi_polyglot.py"])
            == Path(__file__).read_bytes(), "controller")
    require(output("podman", "info", "--format", "{{.Host.Security.Rootless}}") == "true", "rootless")
    require(output("podman", "image", "inspect", IMAGE, "--format", "{{.Id}}") == IMAGE, IMAGE)
    require(hashlib.sha256(PI.read_bytes()).hexdigest() ==
            "55b700996ae5b4c6bc4e6f24dfe85a02326198b49d9b3b69fec1231eaeb6e6a4", PI)
    closure = output("nix-store", "-qR", PI.parents[1]).splitlines()
    mounts = [part for path in closure for part in ("-v", f"{path}:{path}:ro")]
    if args.panel:
        require(args.model == MODEL, "panel model")
        args.base_url = f"http://10.0.2.2:{PORT}/v1"
        sys.argv[:] = [sys.argv[0], args.revision]
    print("configuration", args.model, args.base_url, REVISION, IMAGE, PI, flush=True)
    with (panel() if args.panel else contextlib.nullcontext()) as server:
        for task in TASKS:
            run_task(task, args, mounts, server)


if __name__ == "__main__":
    main()
