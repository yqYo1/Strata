"""32K-context placement diagnostic, with all prefill layouts in the same binary."""
import json
import math
import re
import statistics
import sys
import tempfile
from pathlib import Path

from screen import PYTHON, SYCL, STATE, admit, digest, git, require, run
from compare import PROFILE, check_inputs, inspect, placement_profile

# Both switches matter. The layer scheduler cannot lend an owned buffer.
SETTINGS = {"O": ("auto", True), "A": ("own", False), "B": ("borrow", False),
            "C": ("borrow", True), "D": ("own", True)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
METRICS = ("prompt_ms", "ttft_s")


def check_dispatch(server, trace, arm, rows):
    layout, layer = SETTINGS[arm]
    receipt = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                         r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", server)
    require(len(receipt) == len(rows), ("dispatch receipts", receipt))
    for row, data in zip(rows, receipt):
        calls, begin, count, route, width, chunk, slots, capacity, refilled = data
        n = row["read_tokens"] - 1
        require((int(calls), int(begin), int(count)) == (1, 0, n), ("prompt split", data))
        require(int(slots) == int(refilled) and (int(slots) > 0) == (layout == "borrow") and
                (int(capacity) > 0) == (layout == "borrow"), ("loan not reproduced", data))
        active = layout == "borrow" and layer
        require(route in ("ordinary", "expert", "layer") and (route == "layer") == active and
                int(width) == (n if active else 0) and (int(chunk) >= 256 if active else int(chunk) == 2048),
                ("admission", data))
        row["plan"] = data
    if not trace:
        require("strata trace:" not in server, "trace on speed sample")
        return
    plans = re.findall(r"qwen4 layer-major: n=(\d+) W=(\d+) sweeps=(\d+) T_c=(\d+) r=(\w+) borrowed=(\d+) MiB", server)
    loans = re.findall(r"strata trace: lent (\d+) slots for (.*?) in ([\d.]+) ms", server)
    refills = re.findall(r"strata trace: refilled (\d+) slots on (\d+) stage\(s\) in ([\d.]+) ms", server)
    require(len(plans) == int(arm == "C") and
            len(loans) == len(refills) == int(layout == "borrow"), ("trace", plans, loans, refills))
    if plans:
        count = rows[0]["read_tokens"] - 1
        require(plans[0][:5] == (str(count), str(count), "1", receipt[0][5], "fp32"), plans)
    if loans:
        require(loans[0][0] == refills[0][0] == receipt[0][6] and refills[0][1] == "1",
                ("slot accounting", loans, refills))
    print(arm, "trace", plans, loans, refills, flush=True)


def sample(root, revision, label, arm, trace):
    check_inputs("layout")
    profile = placement_profile()
    layout, layer = SETTINGS[arm]
    runs = 1 if trace else 2
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", "layout", root / label,
           "--model", "unbound", "--kv", "nvfp4", "--context", "32768", "--kv-resident", "20480",
           "--engram", "ram", "--spec", "8", "--dflash2", "--draft-selector", "q4",
           "--draft-conf", "0.6", "--suffix-draft", "0", "--expert-cache", "1420",
           "--profile", "calibrated", "--prefill-chunk", "2048", "--vram-reserve-mib", "1024",
           "--check-layout", layout, "--layer-major" if layer else "--no-layer-major", "--runs", str(runs)]
    if trace:
        cmd.append("--trace-layout")
    log = run(root, revision, label, cmd, 1100,
              lambda pid: inspect(pid, "Q", 40960, trace, profile, layout=layout, layer=layer),
              PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin", PYTHONDONTWRITEBYTECODE="1",
              STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0", STRATA_DF2_RING_LOG="1",
              STRATA_QWEN4_LM_MAX_W="40960", STRATA_QWEN4_PREFILL_REPORT="1")
    rows = [json.loads(s) for s in log.splitlines() if s.startswith('{"ok":')]
    require(len(rows) == runs, "missing samples")
    server = (root / label / "server.log").read_text(errors="replace")
    for marker in ("expert cache 2244 slots", "pre-filled 2244 of 2244 slots from the profile",
                   "slot 0 verified", f"profile {profile}: 10240 ranked pairs", "PLE table locked in RAM",
                   "prompt attention on the nvfp4 DPAS", "20480 of 32768 cells per QSA layer in VRAM"):
        require(marker in server, marker)
    free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", server)
    require(len(free) == 1 and int(free[0]) >= 512 and digest(profile) == PROFILE, ("admission", free))
    for marker in ("OVERFLOW", "FATAL ", "backend failed", "device lost", "UR_RESULT_ERROR", "SYCL exception",
                   "the ring starts over", "prompt chunk 2048 ->"):
        require(marker not in server, marker)
    check_dispatch(server, trace, arm, rows)
    for row in rows:
        require(row["ok"] and row["stream_complete"] and not row["truncated"] and
                row["thinking"] and row["answer"] == "42" and 28000 <= row["read_tokens"] <= 32000 and
                row["reused_tokens"] == 0 and row["prompt_tokens"] == row["read_tokens"] and
                row["prompt_tps_source"] == "engine" and len(row["request_sha256"]) == 64, row)
        ti = row["client_interval"]
        first = ti["first_output_monotonic_ns"]
        require(ti["request_begin_monotonic_ns"] < first <= ti["request_end_monotonic_ns"], "client events")
        row["ttft_s"] = (first - ti["request_begin_monotonic_ns"]) / 1e9
        require(all(math.isfinite(row[k]) and row[k] > 0 for k in (*METRICS, "prompt_tps")), "positive clocks")
        print(label, row["read_tokens"], row["plan"], free[0], row["prompt_ms"], row["ttft_s"], flush=True)
    return rows


def main():
    require(len(sys.argv) == 1 and digest(Path(sys.executable)) == PYTHON, "arguments or interpreter")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-layout-"))
    print(root, flush=True)
    reference = None
    plans = {}
    results = {a: [] for a in "ABCD"}
    for i, order in enumerate(("OADBC", *ORDERS)):
        for arm in order:
            rows = sample(root, revision, f"{i}-{arm}", arm, not i)
            for row in rows:
                key = row["request_sha256"], row["read_tokens"], row["answer"]
                if reference is None:
                    reference = key
                require(key == reference, "unmatched body")
                require(plans.setdefault(arm, row["plan"]) == row["plan"], "layout drift")
            if i:
                results[arm].append(rows)
        if not i:
            require(plans["O"] == plans["D"] == plans["A"] and plans["A"][3] == plans["B"][3],
                    ("unmatched owned or non-layer dispatch", plans))
    for before, after in ("AB", "AD", "BC", "DC", "AC"):
        passed = True
        for request in (0, 1):
            for key in METRICS:
                x, y = ([r[request][key] for r in results[arm]] for arm in (before, after))
                wins = sum(b < a for a, b in zip(x, y))
                passed &= statistics.median(y) < statistics.median(x) and wins >= 3
                print(before, after, request, key, x, y, "wins", wins)
        print(before, after, "eligible", passed)


if __name__ == "__main__":
    main()
