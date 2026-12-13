"""Measure only DFlash2 prompt-context work on real weights. See docs/QWEN4_ARC.md."""

import re
import statistics
import sys
import tempfile
from pathlib import Path

from screen import PYTHON, SHELL, STATE, digest, git, require, run

MODES = (0, 1, 3, 5, 7, 9, 17, 25, 33, 41, 49, 57, 59, 61, 63, 127)
LENGTHS = (2046, 1254, 792)


def check_live(pid, action, selector):
    directory = Path("/proc") / str(pid)
    try:
        if (directory / "exe").readlink() != STATE / "build/q4_dflash2_parity":
            return False
        env = set((directory / "environ").read_bytes().split(b"\0"))
        argv = (directory / "cmdline").read_bytes().strip(b"\0").decode().split("\0")
    except OSError:
        return False
    require(len(argv) == 4 and argv[1] == selector, "selector argv")
    require(Path(argv[3]).name == "trunk40.gguf", "target head")
    layers = "UR_LAYER_PARAMETER_VALIDATION"
    if action == "trace":
        layers = "UR_LAYER_TRACING," + layers
    for key in ("EnableDirectSubmission=0", "NEOReadDebugKeys=1", "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1",
                "STRATA_ESIMD_LV=2", "STRATA_COPY_ENGINE=0", "STRATA_DF2_RING_LOG=1",
                "STRATA_SYCL_PREFILL_SAME_QUEUE=1", "STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0",
                "UR_ENABLE_LAYERS=" + layers, "STRATA_Q4_PANEL_FIXTURE=" + action,
                "SYCL_CACHE_PERSISTENT=0", "ZES_ENABLE_SYSMAN=0"):
        require(key.encode() in env, key)
    return True


def fixture(root, revision, action, selector="q4"):
    label = f"{action}-{selector}"
    log = run(root, revision, label, [SHELL, "check-draft", selector], 600,
              lambda pid: check_live(pid, action, selector), STRATA_Q4_PANEL_FIXTURE=action)
    for marker in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost"):
        require(marker not in log, marker)
    require(f"prefill panel COMPLETE {action}" in log, label)
    return log


def trace(log):
    require("prefill panel TRACE PASS rows=129" in log, "trace result")
    for mode in MODES:
        # 17 narrow groups vs 2 panels. Five layers each for K/V and ring writes.
        count = 221 - sum(saved for bit, saved in ((2, 15), (4, 15), (8, 75), (16, 15), (32, 75))
                          if mode & bit)
        begin = f"checked context begin {mode} rows 129"
        end = f"checked context end {mode} rows 129"
        require(log.count(begin) == log.count(end) == 1, "trace delimiters")
        chunk = log.split(begin)[1].split(end)[0]
        launches = [x for x in chunk.splitlines() if "<--- urEnqueueKernelLaunch" in x]
        require(len(launches) == count and all("UR_RESULT_SUCCESS" in x for x in launches),
                ("launches", mode, len(launches), count))
        print("launches", mode, len(launches), flush=True)


def times(log, reverse):
    marker = re.findall(r"^clock_us=([0-9.]+) reverse=([01])$", log, re.M)
    require(len(marker) == 1 and int(marker[0][1]) == reverse, marker)
    overhead = float(marker[0][0])
    rows = re.findall(r"^panel n=(\d+) round=(-?\d+) mode=(\d+) us=([0-9.]+)$", log, re.M)
    results = {}
    expected = []
    for n in LENGTHS:
        positions, edges = set(), set()
        for r in range(-1, len(MODES)):
            order = [MODES[(i + max(r, 0)) % len(MODES)] for i in
                     (0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8)]
            if reverse:
                order.reverse()
            require(sorted(order) == list(MODES), "mode coverage")
            if r >= 0:
                positions.update(enumerate(order))
                edges.update(zip(order, order[1:]))
            expected.extend((n, r, m) for m in order)
        require(len(positions) == 256 and len(edges) == 240, "unbalanced schedule")
    require(len(rows) == len(expected), "incomplete batches")
    for row, key in zip(rows, expected):
        require(tuple(map(int, row[:3])) == key, "batch order")
        t = float(row[3])
        require(2000 <= t < 600000000 and t >= 1000 * overhead, ("batch time", t))
        if key[1] >= 0:
            results[key] = t
    return results


def main():
    require(len(sys.argv) == 1, "no arguments")
    revision = git("rev-parse", "HEAD")
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    require(git("hash-object", __file__) == git("rev-parse", "HEAD:bench/sycl/q4_dflash2/panel.py"),
            "panel screen")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-df2-panel-"))
    print(root, flush=True)
    trace(fixture(root, revision, "trace"))
    for selector in ("q4", "bf16"):
        log = fixture(root, revision, "check", selector)
        require("MTP prefill upload PASS copy, full, early, exception" in log and
                "short prefill transfer PASS sync, dependent, explicit, cancel, unwind, sticky" in log and
                "linked MTP queue PASS completion and rejection" in log and
                "terminal update PASS success, false, exception" in log and
                "prefill queue PASS sticky error, context and decode blocked" in log and
                "prefill quantization PASS ties and maxima" in log and
                "prefill RMS PASS signed rows and zero blocks" in log and
                "prefill projection PASS K=10240 scalar=26592" in log and
                "prefill projection PASS K=2048 scalar=13730" in log, "scalar projection checks")
        require("prefill panel PASS comparisons=300 no-log=15 recovery=257" in log and
                "ring PASS rewind=59 swapped=2035 cold=2035" in log, "numerical comparison")
    runs = [times(fixture(root, revision, label), num) for num, label in enumerate(("first", "second"))]
    for n in LENGTHS:
        for mode in MODES:
            medians = [statistics.median(row[n, r, mode] for r in range(len(MODES))) for row in runs]
            print(n, mode, "median us", *medians, flush=True)


if __name__ == "__main__":
    main()
