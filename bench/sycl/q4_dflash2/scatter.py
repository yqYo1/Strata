"""Compare the ordered Qwen4 prefill scatter with the layer-major slice path."""

from pathlib import Path
import re
import statistics
import sys
import tempfile

from screen import PYTHON, SHELL, digest, git, require, run

SHAPES = [(8192, 16, 512), (33184, 8, 1024), (40960, 6, 1280)]
CHECKS = [(1, 1, 1), (1, 8, 1), (8192, 16, 512), (65536, 8, 1024), (33184, 7, 1169)]
PATTERN = re.compile(r"^scatter slots=(\d+) slices=(\d+) rows=(\d+) duplicates=(\d+) passes=(\d+) "
                     r"round=(-?\d+) mode=(\d+) us=([0-9.]+)$", re.M)


def conflicts(slots, slices, rows):
    state = 0x98342aca
    freq = [0] * slots
    for _ in range(slices):
        used = set()
        for _ in range(rows // slices):
            state ^= (state << 13) & 0xffffffff
            state ^= state >> 17
            state ^= (state << 5) & 0xffffffff
            t = state % slots
            while t in used or freq[t] == 8:
                t = (t + 1) % slots
            freq[t] += 1
            used.add(t)
    return rows - sum(n != 0 for n in freq)


def sample(root, revision, action):
    label = "scatter-" + action
    log = run(root, revision, label, [SHELL, "check-draft", label], 300)
    for bad in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost"):
        require(bad not in log, bad)
    require(log.count("ordered prefill PASS " + label) == 1 and "B570" in log, "completion")
    trace = action == "trace"
    timed = action in ("first", "second")
    shapes = SHAPES if timed else [(67, 3, 19)] if trace else CHECKS
    for prefix in ("admission buffers=6 ", "allocated buffers=6 "):
        require(log.count(prefix) == len(shapes), "memory admission")
    if trace:
        for mode, count in enumerate((4, 4, 2)):
            begin = f"prefill scatter begin {mode} 57"
            end = f"prefill scatter end {mode} 57"
            require(log.count(begin) == log.count(end) == 1, "trace delimiters")
            span = log.split(begin)[1].split(end)[0]
            launches = [line for line in span.splitlines() if "<--- urEnqueueKernelLaunch" in line]
            require(len(launches) == count and all("UR_RESULT_SUCCESS" in x for x in launches),
                    ("scatter dispatch", mode, count, len(launches)))
    if timed:
        clocks = re.findall(r"^scatter timer_ns=([0-9.]+)$", log, re.M)
        require(len(clocks) == 1 and 0 < float(clocks[0]) < 1000, "timer")
    rows = iter(PATTERN.findall(log))
    results = {}
    for slots, slices, count in shapes:
        n = slices * count
        if timed or slots == 33184:
            dups = conflicts(slots, slices, n)
        else:
            dups = 0 if slots == 8192 else n - count
        values = [[], [], []]
        for r in (range(-1, 6) if timed else [0]):
            for i in range(3):
                mode = (i + max(0, r)) % 3
                if action == "second":
                    mode = 2 - mode
                row = next(rows)
                require(tuple(map(int, row[:-1])) == (slots, slices, n, dups, 8 if timed else 1, r, mode),
                        ("group shape or order", row))
                us = float(row[-1])
                require(0 < us < 300e6, "duration")
                if timed and r >= 0:
                    require(us >= 2000, "short timed batch")
                    values[mode].append(us)
        if timed:
            results[slots] = [statistics.median(v) for v in values]
            print(action, slots, dups, "median us", results[slots], flush=True)
    require(next(rows, None) is None, "extra samples")
    return results


def main():
    require(len(sys.argv) == 1 and digest(Path(sys.executable)) == PYTHON, "pinned Python only")
    revision = git("rev-parse", "HEAD")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-scatter-"))
    print(root, flush=True)
    for a in ("trace", "check"):
        sample(root, revision, a)
    first = sample(root, revision, "first")
    second = sample(root, revision, "second")
    for slots in first:
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            ratios = [m[slots][b] / m[slots][a] for m in (first, second)]
            print(slots, a, b, "ratios", ratios, flush=True)
    ok = all(m[n][2] < min(m[n][0], m[n][1]) for m in (first, second) for n, _, _ in SHAPES)
    print("ordered component", "eligible" if ok else "miss", flush=True)


if __name__ == "__main__":
    main()
