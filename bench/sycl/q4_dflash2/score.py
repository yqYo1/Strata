"""Check the oneMKL Qwen4 prefill scoring component under the panel build."""
from pathlib import Path
import re
import statistics
import sys
import tempfile

from screen import PYTHON, SHELL, digest, git, require, run


CHECK = ((8191, 65536, 1), (16383, 65536, 255), (16896, 65536, 256), (17036, 65536, 256),
         (33184, 65536, 256), (262127, 262144, 256), (1048576, 1048576, 256))
TRACE = ((33343, 65536, 256),)
SPEED = ((32768, 65536, 256), (131072, 262144, 256), (262144, 262144, 256), (1048559, 1048576, 256))
ROW = re.compile(r"^score cells=(\d+) queries=(\d+) active=(\d+) stride=(\d+) ld=(\d+) output=(\d+) "
                 r"passes=(\d+) full=(\d+) round=(-?\d+) mode=(\d+) us=([\d.]+)$", re.M)


def sample(root, rev, action):
    label = "score-" + action
    timed = action in ("first", "second")
    trace = action == "trace"
    shapes = SPEED if timed else TRACE if trace else CHECK
    log = run(root, rev, label, [SHELL, "check-draft", label], 900)
    for bad in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost", "Exception caught"):
        require(bad not in log, bad)
    require(log.count("prefill score PASS " + label) == 1 and "B570" in log, "score completion")
    for marker in ("admission buffers=7 ", "allocated buffers=7 "):
        require(log.count(marker) == len(shapes), "memory admission")
    if trace:
        require("UR_KERNEL_LAUNCH_FLAG_COOPERATIVE" not in log, "unexpected cooperative score launch")
    if timed:
        clocks = re.findall(r"^score timer_ns=([0-9.]+)$", log, re.M)
        require(len(clocks) == 1 and 0 < float(clocks[0]) < 1000, "timer")
    rows = iter(ROW.findall(log))
    results = {}
    for cells, context, nq in shapes:
        active = cells // 4 + 1
        passes = (524288 + active - 1) // active if timed else 1
        base = min(8192, 32 * (33 * 16 * 258 + 64) // (nq * 4))
        values = [[] for _ in range(10)]
        for r in range(-1, 10) if timed else (0,):
            for i in range(10):
                mode = (i + max(0, r)) % 10
                if action == "second":
                    mode = 9 - mode
                ld = [base, base // 128 * 128, 4096, base, 8192][mode % 5]
                full = (cells - nq + 1) // 4 // ld if mode >= 5 else 0
                row = next(rows)
                expected = (cells, nq, active, context // 4 + 2, ld, int(mode % 5 >= 3), passes, passes * full, r, mode)
                require(tuple(map(int, row[:-1])) == expected, ("score shape or order", expected, row))
                if trace:
                    begin, end = f"score begin {mode}\n", f"score end {mode}\n"
                    require(log.count(begin) == log.count(end) == 1, "trace delimiters")
                    span = log.split(begin)[1].split(end)[0]
                    launches = [x for x in span.splitlines() if "<--- urEnqueueKernelLaunch" in x]
                    tiles = (active + ld - 1) // ld
                    require(len(launches) >= 2 * tiles and all("UR_RESULT_SUCCESS" in x for x in launches),
                            ("GEMM/reduction dispatch", mode, tiles, len(launches)))
                    print("mode", mode, "tiles", tiles, "observed launches", len(launches), flush=True)
                duration = float(row[-1])
                require(0 < duration < 900e6, "duration")
                if timed and r >= 0:
                    require(duration >= 2000, "short timing batch")
                    values[mode].append(duration / passes)
        if timed:
            results[cells] = [statistics.median(v) for v in values]
            print(action, cells, "us per batch", [round(x, 3) for x in results[cells]], flush=True)
    require(next(rows, None) is None, "extra score sample")
    return results


def main():
    require(sys.argv[1:] in ([], ["trace"]) and digest(Path(sys.executable)) == PYTHON,
            "usage: score.py [trace] with pinned Python")
    rev = git("rev-parse", "HEAD")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-score-"))
    print(root, flush=True)
    sample(root, rev, "trace")
    if sys.argv[1:]:
        return
    sample(root, rev, "check")
    results = [sample(root, rev, action) for action in ("first", "second")]
    # Evaluate every unit separately, retaining interactions and comparison signs.
    for n, _, _ in SPEED:
        for offset in (0, 5):
            for a, b in ((0, 1), (0, 2), (0, 3), (3, 4), (0, 4)):
                ratios = [x[n][b + offset] / x[n][a + offset] for x in results]
                print(n, a + offset, b + offset, ratios, flush=True)
        for i in range(5):
            print(n, i, i + 5, [x[n][i + 5] / x[n][i] for x in results], flush=True)
        for i in range(1, 10):
            refs = {0}
            if i >= 5:
                refs.update((5, i - 5))
            if i % 5 == 4:
                refs.add(i - 1)
            refs.discard(i)
            ok = all(x[n][i] < x[n][k] for x in results for k in refs)
            print(n, "mode", i, "component", "eligible" if ok else "miss", flush=True)


if __name__ == "__main__":
    main()
