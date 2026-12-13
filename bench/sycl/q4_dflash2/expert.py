"""Unbound native Q4_K prefill expansion and expert-chain component gates."""
from pathlib import Path
import math
import re
import statistics
import sys
import tempfile

from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run


def test(root, revision, action):
    label = "expert-" + action
    timed = action in ("first", "second")
    log = run(root, revision, label, [SHELL, "check-draft", label], 450)
    for key in ("admission buffers=7 ", "allocated buffers=7 ", "prefill expert PASS " + label):
        require(log.count(key) == 1, key)
    for error in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "Exception caught", "device lost"):
        require(error not in log, error)
    require("B570" in log, "device")
    actual = re.findall(r"^expert checked id=(\d+) modes=5 values=3145728$", log, re.M)
    expected = [0, 31] if timed else [0] if action == "trace" else list(range(33))
    require(list(map(int, actual)) == expected, "expert coverage")
    if action == "trace":
        for mode in range(5):
            begin, end = f"expert begin {mode}\n", f"expert end {mode}\n"
            require(log.count(begin) == log.count(end) == 1, "expert trace")
            block = log.split(begin)[1].split(end)[0]
            launches = [s for s in block.splitlines() if "<--- urEnqueueKernelLaunch" in s]
            require(len(launches) == 1 and "UR_RESULT_SUCCESS" in launches[0], (mode, len(launches)))
            begin, end = f"expert projection {mode} begin\n", f"expert projection {mode} end\n"
            require(log.count(begin) == log.count(end) == 1, "projection trace")
            calls = log.split(begin)[1].split(end)[0].count("<--- urEnqueueKernelLaunch")
            require(calls >= 64, ("missing projection calls", mode, calls))
        launches = [s for s in log.splitlines() if "<--- urEnqueueKernelLaunch" in s]
        require("UR_KERNEL_LAUNCH_FLAG_COOPERATIVE" not in log and
                all("UR_RESULT_SUCCESS" in s for s in launches), "plain projection dispatch")
        for name in ("PrefillDequantExpert", "PrefillSwiGLUInterleaved", "UnboundPrefillDQ"):
            require(any(name in s and "<--- urKernelCreate" in s for s in log.splitlines()), name)
        require(log.count("expert chain ") == log.count("expert chain g=0 rows=578 modes=5") == 1,
                "projection coverage")
        print("expert trace", len(launches), flush=True)
        return
    chains = re.findall(r"^expert chain g=(\d+) rows=(\d+) modes=5$", log, re.M)
    require(chains == [("0", "578"), ("1", "4292"), ("2", "8132")], "chain coverage")
    samples = re.findall(r"^expert sample g=(-?\d+) r=(\d+) mode=(\d+) n=(\d+) ms=([\d.]+)$", log, re.M)
    require(len(samples) == (200 if timed else 0), "batch count")
    if not timed:
        return
    timer, = re.findall(r"^expert timer_ns=([\d.]+)$", log, re.M)
    require(0 < float(timer) < 1000, "expert clock")
    table = [[[None] * 10 for _ in range(5)] for _ in range(4)]
    for i, (group, cycle, mode, count, ms) in enumerate(samples):
        g, offset = divmod(i, 50)
        r, slot = divmod(offset, 5)
        if (r >= 5) != (action == "second"):
            slot = 4 - slot
        m = (r + slot) % 5
        n = 256 if not g else 8
        require((int(group), int(cycle), int(mode), int(count)) == (g - 1, r, m, n), "expert order")
        require(math.isfinite(float(ms)) and float(ms) >= 5, "expert batch duration")
        table[g][m][r] = float(ms) / n
    print(action, "timer ns", timer, "median ms", [list(map(statistics.median, t)) for t in table], flush=True)
    return table


def beats(t, m, ref):
    return (statistics.median(t[m]) < statistics.median(t[ref]) and
            sum(a < b for a, b in zip(t[m], t[ref], strict=True)) >= 6)


def main():
    require(sys.argv[1:] in (["trace"], ["screen"]) and digest(Path(sys.executable)) == PYTHON, "usage or Python")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-expert-"))
    print(root, flush=True)
    test(root, revision, "trace")
    if sys.argv[1] == "trace":
        return
    test(root, revision, "check")
    tables = [test(root, revision, key) for key in ("first", "second")]
    for m in range(1, 5):
        for ref in ([0, 2, 3] if m == 4 else [0, 1] if m != 1 else [0]):
            print("contrast", m, ref, [[beats(t, m, ref) for t in table] for table in tables])
    eligible = [m for m in range(1, 5) if all(
        beats(table[0], m, 0) and
        sum(beats(t, m, 0) for t in table[1:]) >= 2 and
        sum(statistics.median(t[m]) for t in table[1:]) < sum(statistics.median(t[0]) for t in table[1:])
        for table in tables)]
    ranked = sorted(eligible, key=lambda m: (sum(statistics.median(t[m]) for tab in tables for t in tab[1:]), m))
    print("component ranking", ranked, flush=True)


if __name__ == "__main__":
    main()
