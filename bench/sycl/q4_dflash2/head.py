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
        rows = re.findall(r"^head control unequal=(\d+) first=(\d+) peak=(\S+) distinct=(\d+) "
                          r"native=(\d+)/(\d+) unmasked=(\d+)/(\d+)$", log, re.M)
        require(re.findall(r"^head partial mode=(\d+) dots=28672 scales=28672$", log, re.M)
                == ["0", "2"], "head partial coverage")
        require(len(rows) == 1, "head arithmetic control")
        count, first, peak, tests, a, b, c, d = rows[0]
        require(0 < int(count) <= 7 * 248320 and int(first) < 7 * 248320 and
                0 < float(peak) < math.inf and 0 < int(tests) <= 4 * 16 * 7 and
                int(a) + int(b) <= int(tests) and int(c) + int(d) <= int(tests), rows[0])
        print("unmasked arithmetic", rows[0], flush=True)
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


def graph_case(root, revision, selector, mode, raw=False, probe=False):
    settings = {"STRATA_QWEN4_DF2_HEAD": str(mode)}
    if probe:
        settings["STRATA_DF2_EAGER_CHECK"] = "1"
    if raw:
        settings["STRATA_B60_HEAD_Q8_SOA"] = "0"
    label = f"replay-{selector}-{mode}-{'raw' if raw else 'soa'}"
    log = run(root, revision, label, [SHELL, "check-draft", selector], 450, **settings)
    for bad in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost", "Exception caught"):
        require(bad not in log, bad)
    require("B570" in log and log.count("repacked_bytes=540344320 ") == int(not raw), "head setup")
    rejected = raw and mode != 0
    require(log.count("decode head refusal PASS") == int(rejected), "raw head guard")
    if probe:
        for phase in ("raw", "prepared"):
            require(log.count(f"eager {phase} PASS repeats=64") == 1, phase)
    if rejected:
        require("head replay" not in log and "decode graph PASS" not in log, "invalid replay after refusal")
        return None
    for marker in (f"head type=8 soa={int(not raw)} rows=248320",
                   f"decode graph PASS selector={selector} payloads=8 widths=7 vocab=248320",
                   "ring PASS rewind=59 swapped=2035 cold=2035"):
        require(log.count(marker) == 1, marker)
    expected = [(n, 7, mode, 248320 * 7) for n in range(1, 9)]
    expected += [(1, width, 0, 248320 * width) for width in range(6, 0, -1)]
    rows = re.findall(r"^head replay payload=(\d+) width=(\d+) route=(\d+) values=(\d+)$", log, re.M)
    require([tuple(map(int, row)) for row in rows] == expected, (label, rows))
    results = [line.split()[1:] for line in log.splitlines() if line.startswith("selector input=")]
    require(len(results) == 14 and all(len(row) == 8 for row in results), "selector results")
    print(label, "passed", len(rows), "replays", flush=True)
    return results


def graph_checks(root, revision):
    graph_case(root, revision, "q4", 2, raw=True)
    graph_case(root, revision, "q4", 0, raw=True)
    reference = None
    for selector in ("q4", "bf16"):
        baseline = graph_case(root, revision, selector, 0)
        if reference is not None:
            require([x[0] for x in baseline] == reference, "selector inputs differ")
        reference = [x[0] for x in baseline]
        for mode in (1, 2):
            require(graph_case(root, revision, selector, mode) == baseline, "graph or token/probability drift")
    print("head decode replay PASS", flush=True)


def main():
    require(sys.argv[1:] in ([], ["trace"], ["repeat"], ["witness"]), "expected trace, repeat, witness or no arguments")
    require(digest(Path(sys.executable)) == PYTHON, "pinned Python only")
    revision = git("rev-parse", "HEAD")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-df2-head-"))
    print(root, flush=True)
    if sys.argv[1:] in (["repeat"], ["witness"]):
        for selector, order in (("bf16", (1, 0, 0, 1)), ("q4", (0, 1, 1, 0))):
            reference = None
            for i, mode in enumerate(order):
                folder = root / f"{selector}-{i}"
                folder.mkdir()
                result = graph_case(folder, revision, selector, mode, probe=sys.argv[1] == "witness")
                if reference is None:
                    reference = result
                require(result == reference, "repeat graph or token/probability drift")
        print("repeat PASS", flush=True)
        return
    sample(root, revision, "trace")
    if sys.argv[1:]:
        return
    sample(root, revision, "check")
    graph_checks(root, revision)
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
