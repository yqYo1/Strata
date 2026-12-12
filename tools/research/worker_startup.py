"""Check the report sandbox and Orca dispatch from inside a new worker.

Main writes terminal.json and worker-start.json from the two Orca commands in
the separate control directory. The assignee is the dispatched terminal. The
coordinator's handle in a prompt is not evidence of this worker's identity.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    if path.is_symlink() or not 0 < path.stat().st_size <= 1 << 20:
        raise ValueError(f"invalid receipt: {path.name}")
    return json.loads(path.read_bytes())


def identity(root, control, status):
    terminal = read(control / "terminal.json")
    start = read(control / "worker-start.json")
    run = read(control / "run.json")
    if not (terminal["ok"] and start["ok"] and status["ok"]):
        raise ValueError("Orca command failed")
    runtime = status["result"]["runtime"]
    assigned = terminal["result"]["terminal"]
    dispatch = start["result"]
    if not (runtime["reachable"] and status["result"]["graph"]["state"] == "ready"
            and runtime["runtimeId"] == terminal["_meta"]["runtimeId"]
            and dispatch["state"] == "ready" and dispatch["mode"] == "terminal"
            and assigned["title"] == root.name and dispatch["terminal"] == assigned["handle"]
            and dispatch["workspace"] == assigned["worktreeId"]
            and dispatch["runId"] == run["run"] and run["schedulable_now"] is True):
        raise ValueError("Orca dispatch mismatch or unavailable runtime")
    for key, prefix in (("taskId", "task_"), ("dispatchId", "ctx_"), ("terminal", "term_")):
        if not dispatch[key].startswith(prefix) or dispatch[key] == prefix:
            raise ValueError(f"missing Orca {key}")
    return dict(ok=True, reachable=True, graph_state="ready", runtime_id=runtime["runtimeId"],
                task_id=dispatch["taskId"], dispatch_id=dispatch["dispatchId"], terminal=dispatch["terminal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("orca")
    args = parser.parse_args()
    root = Path.cwd()
    control = root.with_name(root.name + "-control")
    if args.manifest != control / "source-manifest.json":
        parser.error("expected this worker's control manifest")
    checker = Path(__file__).with_name("worker_input_check.py")
    subprocess.run([sys.executable, "-B", checker, args.manifest, args.sha256], check=True, timeout=25)
    status = json.loads(subprocess.check_output([args.orca, "status", "--json"], timeout=25))
    proof = identity(root, control, status)
    with (root / "worker-orca-status.json").open("x") as out:
        json.dump(proof, out, sort_keys=True)
    print("Worker dispatch verified. Pass these IDs to worker_done.py:", proof["task_id"], proof["dispatch_id"])


if __name__ == "__main__":
    main()
