"""Check recurrence dispatch, output coverage and repeated Qwen4 prefill timing."""
from pathlib import Path
import re
import statistics
import sys
import tempfile

from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run


ORDER = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
TIMED = ((416, 0), (416, 64), (2048, 0), (2048, 64))


def parse(log, action):
    trace = action == "trace"
    timed = action in ("first", "second")
    require(log.count("GDN PASS gdn-" + action) == 1 and "B570" in log, "GDN completion")
    for error in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "Exception caught", "device lost",
                  "UR_KERNEL_LAUNCH_FLAG_COOPERATIVE"):
        require(error not in log, error)
    cases = ((7, 64),) if trace else TIMED if timed else tuple(
        (n, p) for n in (1, 7, 127, 128, 416, 2047, 2048) for p in (0, 64))
    for name in ("admission", "allocated"):
        require(log.count(name + " buffers=8 ") == len(cases), "GDN memory admission")
    require([x for x in log.splitlines() if x.startswith("gdn checked")] ==
            [f"gdn checked rows={n} pad={p} modes=3" for n, p in cases], "GDN coverage")
    if trace:
        for name in ("PrefillGdnColumns", "Qwen4PrefillRegister", "PrefillGdnNorm"):
            require(any(name in l and "<--- urKernelCreate" in l for l in log.splitlines()), name)
        for mode in range(3):
            a, b = f"gdn enter {mode}\n", f"gdn leave {mode}\n"
            require(log.count(a) == log.count(b) == 1, "trace boundaries")
            calls = [l for l in log.split(a)[1].split(b)[0].splitlines() if "<--- urEnqueueKernelLaunch" in l]
            require(len(calls) == 2 and all("UR_RESULT_SUCCESS" in l for l in calls), "GDN dispatch")
    else:
        require("<--- urEnqueueKernelLaunch" not in log, "unexpected trace")
    batches = [l.split()[2:] for l in log.splitlines() if l.startswith("gdn batch ")]
    require(len(batches) == (144 if timed else 0), "GDN batches")
    if not timed:
        return
    timer, = re.findall(r"^gdn timer ([0-9.]+)$", log, re.M)
    require(0 < float(timer) < 1000, "GDN timer")
    result = {}
    for i, (n, pad) in enumerate(TIMED):
        groups = [[], [], []]
        for r in range(12):
            for j, mode in enumerate(ORDER[r % 6 if action == "first" else 5 - r % 6]):
                values = list(map(int, batches[i * 36 + r * 3 + j]))
                require(len(values) == 6 and values[:5] == [n, pad, r, mode, 64 if n == 416 else 16] and
                        values[5] >= 5000000, ("order or batch floor", values))
                groups[mode].append(values[5])
        result[(n, pad)] = groups
    return result


def compare(first, second):
    for shape in TIMED:
        for mode, parent in ((1, 0), (2, 0), (2, 1)):
            paired = []
            for data in (first, second):
                groups = data[shape]
                wins = sum(t < ref for t, ref in zip(groups[mode], groups[parent], strict=True))
                faster = statistics.median(groups[mode]) < statistics.median(groups[parent])
                paired.append((wins, faster))
            yield shape, mode, parent, paired, all(w >= 8 and f for w, f in paired)


def main():
    require(sys.argv[1:] in (["screen"], ["trace"]) and digest(Path(sys.executable)) == PYTHON, "usage")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-gdn-"))
    print(root, flush=True)

    def exercise(action):
        label = "gdn-" + action
        return parse(run(root, revision, label, [SHELL, "check-draft", label], 450,
                         session_limit=64 << 20), action)

    exercise("trace")
    if sys.argv[1] == "screen":
        exercise("check")
        first = exercise("first")
        second = exercise("second")
        for result in compare(first, second):
            print("contrast", *result, flush=True)


if __name__ == "__main__":
    main()
