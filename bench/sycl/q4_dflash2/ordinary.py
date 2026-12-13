"""Ordinary Qwen4 MTP handoff before retiring the earlier engine generation."""
import json
from pathlib import Path
import re
import sys
import tempfile

from compare import benchmark_path, check_inputs, inspect, placement_profile
from screen import PYTHON, SYCL, digest, git, require, run

REQUEST = "b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354"


def check(server, row):
    for marker in ("backend failed", "FATAL ", "DFlash2 drafter on", "SYCL exception",
                   "UR_RESULT_ERROR", "Exception caught", "device lost", "draft queue failed",
                   "slots for qwen4 layer-major"):
        require(marker not in server, marker)
    for marker in ("mtp: draft layer loaded", "Intel(R) Arc(TM) B570 Graphics", "PLE table locked in RAM"):
        require(marker in server, marker)
    records = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                         r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", server)
    measured = [r for r in records if r[2] != "0"]
    require(len(measured) == 1 and len(records) in (1, 2) and records[-1] == measured[0], "plan")
    calls, start, count, route, width, chunk, slots, capacity, refilled = measured[0]
    require(int(calls) > 0 and (start, count, width, chunk) == ("0", "4888", "0", "4096") and
            route in ("ordinary", "expert") and slots == refilled, measured[0])
    require(row["request_sha256"] == REQUEST and row["read_tokens"] == row["prompt_tokens"] == 4889 and
            row["reused_tokens"] == 0 and row["ok"] and not row["err"] and row["stream_complete"] and
            not row["truncated"] and row["finish_reason"] == "stop" and
            row["drafts_offered"] >= row["drafts_accepted"] > 0, "MTP request")
    return measured[0]


def main():
    require(len(sys.argv) == 1 and digest(Path(sys.executable)) == PYTHON, "Python and arguments")
    check_inputs("chunk")
    rev = git("rev-parse", "HEAD")
    profile = placement_profile()
    root = Path(tempfile.mkdtemp(prefix="strata-q4-ordinary-"))
    print(root, flush=True)
    folder = root / "mtp"
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", "chunk", folder,
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--profile", "calibrated",
           "--no-layer-major", "--fast-prefill", "--spec", "8", "--expert-cache", "1420",
           "--suffix-draft", "0", "--mtp", "--spec-min-p", "0.8"]
    log = run(root, rev, "mtp", cmd, 900,
              lambda pid: inspect(pid, "M", 40960, True, profile, layer=False),
              PATH=benchmark_path(), STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0",
              STRATA_QWEN4_LM_MAX_W="40960", STRATA_QWEN4_PREFILL_REPORT="1")
    row, = [json.loads(s) for s in log.splitlines() if s.startswith('{"ok":')]
    server = (folder / "server.log").read_text(errors="replace")
    print("ordinary PASS", check(server, row), row["prompt_ms"], row["ttft_s"])


if __name__ == "__main__":
    main()
