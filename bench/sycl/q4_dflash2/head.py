"""Compare the seven-row DFlash2 decode head on the actual Unbound Q8_0 weights."""

from pathlib import Path
import math
import re
import statistics
import sys
import tempfile

from screen import PYTHON, SHELL, digest, git, require, run


def sample(root, revision, action):
    label = "head-" + action
    timed = action in ("first", "second")
    trace = action == "trace"
    log = run(root, revision, label, [SHELL, "check-draft", label], 450)
    for bad in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost", "Exception caught"):
        require(bad not in log, bad)
    require(log.count("decode head PASS " + label) == 1 and "B570" in log, "head completion")
    for key in ("admission buffers=4 ", "allocated buffers=4 ", "repacked_bytes=540344320 "):
        require(log.count(key) == 1, key)
    expected = [(str(i), str(m), str(248320 * 7)) for i in range(1 if timed or trace else 5) for m in range(3)]
    require(re.findall(r"^head checked set=(\d+) mode=(\d+) values=(\d+)$", log, re.M) == expected,
            "incomplete parity")
    if trace:
        for mode in range(3):
            begin, end = f"head begin {mode}\n", f"head end {mode}\n"
            require(log.count(begin) == log.count(end) == 1, "head trace markers")
            span = log.split(begin)[1].split(end)[0]
            launches = [line for line in span.splitlines() if "<--- urEnqueueKernelLaunch" in line]
            require(len(launches) == 2 and all("UR_RESULT_SUCCESS" in line for line in launches),
                    ("prepare/project", mode, len(launches)))
    measurements = re.findall(r"^head sample round=(\d+) mode=(\d+) count=8 ms=([\d.]+)$", log, re.M)
    require(len(measurements) == (36 if timed else 0), "batch count")
    if not timed:
        return None
    timer, = re.findall(r"^head timer_ns=([\d.]+)$", log, re.M)
    require(0 < float(timer) < 1000, "head clock")
    table = [[], [], []]
    for i, (r, m, ms) in enumerate(measurements):
        cycle, slot = divmod(i, 3)
        if (cycle % 6 >= 3) != (action == "second"):
            slot = 2 - slot
        arm = (cycle + slot) % 3
        require(int(r) == cycle and int(m) == arm and math.isfinite(float(ms)) and float(ms) >= 5,
                (r, m, ms))
        table[arm].append(float(ms) / 8)
    print(label, "medians ms", list(map(statistics.median, table)), flush=True)
    return table


def main():
    require(len(sys.argv) == 1 and digest(Path(sys.executable)) == PYTHON, "pinned Python only")
    revision = git("rev-parse", "HEAD")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-df2-head-"))
    print(root, flush=True)
    for action in ("trace", "check"):
        sample(root, revision, action)
    tables = [sample(root, revision, action) for action in ("first", "second")]
    passed = {}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        wins = [sum(y < x for x, y in zip(table[a], table[b])) for table in tables]
        ratios = [statistics.median(table[b]) / statistics.median(table[a]) for table in tables]
        passed[a, b] = min(wins) >= 9 and max(ratios) < 1
        print(a, "to", b, "wins", wins, "ratios", ratios, "pass", passed[a, b])
    print("component seven", passed[0, 1], "packed", passed[0, 2] and passed[1, 2])


if __name__ == "__main__":
    main()
