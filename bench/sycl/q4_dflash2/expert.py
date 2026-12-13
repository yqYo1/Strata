"""Unbound mixed L7 and Q4_K L19 prefill projections and slot lifetime."""
from pathlib import Path
import re
import sys
import tempfile

from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run


def test(root, revision, action):
    label = "expert-" + action
    log = run(root, revision, label, [SHELL, "check-draft", label], 450)
    for key in ("admission buffers=7 ", "allocated buffers=7 ", "prefill expert PASS " + label):
        require(log.count(key) == 1, key)
    for error in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "Exception caught", "device lost"):
        require(error not in log, error)
    require("B570" in log, "device")
    actual = re.findall(r"^expert checked id=(\d+) modes=2 values=3145728$", log, re.M)
    expected = [0] if action == "trace" else list(range(32))
    require(list(map(int, actual)) == expected, "expert coverage")
    expected = [578] if action == "trace" else [578, 4292, 8132]
    chains = re.findall(r"^expert chain g=(\d+) rows=(\d+) modes=4$", log, re.M)
    require([(int(i), int(n)) for i, n in chains] == list(enumerate(expected)), "chain coverage")
    if action == "trace":
        for mode in range(2):
            begin, end = f"expert begin {mode}\n", f"expert end {mode}\n"
            require(log.count(begin) == log.count(end) == 1, "expert trace")
            block = log.split(begin)[1].split(end)[0]
            launches = [s for s in block.splitlines() if "<--- urEnqueueKernelLaunch" in s]
            require(len(launches) == 1 and "UR_RESULT_SUCCESS" in launches[0], (mode, len(launches)))
        for mode in range(4):
            begin, end = f"expert projection {mode} begin\n", f"expert projection {mode} end\n"
            require(log.count(begin) == log.count(end) == 1, "projection trace")
            calls = log.split(begin)[1].split(end)[0].count("<--- urEnqueueKernelLaunch")
            require(calls >= 64, ("missing projection calls", mode, calls))
        launches = [s for s in log.splitlines() if "<--- urEnqueueKernelLaunch" in s]
        require("UR_KERNEL_LAUNCH_FLAG_COOPERATIVE" not in log and
                all("UR_RESULT_SUCCESS" in s for s in launches), "plain projection dispatch")
        for name in ("PrefillDequantExpert", "PrefillSwiGLUInterleaved"):
            require(any(name in s and "<--- urKernelCreate" in s for s in log.splitlines()), name)
        print("expert trace", len(launches), flush=True)
    print(label, "PASS", expected, flush=True)


def replay(root, revision, action):
    from intervals import projection_receipt

    label = "expert-" + action
    trace = action == "trace"
    # Cross-check against the committed histogram, independent of the
    # fixture's table. An unrelated edit to the document cannot change it.
    contents = git("show", "65e9b1f2dc7015a08ad3d6867567db61a8feb638:docs/QWEN4_ARC.md")
    text = contents.rsplit("Entries are in expert ID order, including zeros.", 1)[1].split("```")[1]
    counts = [int(v) for row in text.splitlines()[1:] for v in row.split(",")]
    require(len(counts) == 256 and sum(counts) == 32776, "L19 reference")
    if trace:
        ids = [i for i, v in enumerate(counts) if v][:8]
        counts = [int(i in ids) for i in range(256)]
    groups = [(8, 8)] if trace else [(16, n) for n in (6880, 3092, 2050, 6519, 2347, 1944, 1274,
                                                       2240, 1163, 4863)] + [(12, 404)]
    log = run(root, revision, "l19-" + action, [SHELL, "check-draft", label], 450,
              STRATA_Q4_EXPERT_LAYER="19", STRATA_QWEN4_PREFILL_PROJECT="1")
    for key in ("admission buffers=10 ", "allocated buffers=10 ", "B570"):
        require(key in log, key)
    for error in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "Exception caught",
                  "device lost", "UR_KERNEL_LAUNCH_FLAG_COOPERATIVE", "prefill expert PASS"):
        require(error not in log, error)
    data = re.findall(r"^L19 group=(\d+) members=(\d+) rows=(\d+) modes=4$", log, re.M)
    require([tuple(map(int, row)) for row in data] == [(i, *v) for i, v in enumerate(groups)], "L19 groups")
    entries = sum(m for m, _ in groups)
    rows = sum(counts)
    summary = f"L19 PASS groups={len(groups)} active={entries} rows={rows}"
    require(log.count(summary) == 1, "L19 result")
    projection_receipt(log, [dict(counts=counts)], [dict(direct=entries, staged=0, resident=0)], rows // 8, 1)
    launches = [s for s in log.splitlines() if "<--- urEnqueueKernelLaunch" in s]
    require(trace == bool(launches) and all("UR_RESULT_SUCCESS" in s for s in launches), "L19 submissions")
    if trace:
        calls = []
        for mode in range(4):
            begin, end = f"L19 begin {mode}\n", f"L19 end {mode}\n"
            require(log.count(begin) == log.count(end) == 1, "L19 trace")
            block = log.split(begin)[1].split(end)[0]
            calls.append(block.count("<--- urEnqueueKernelLaunch"))
            require(calls[-1] >= 32 + 8 * (mode == 3), ("L19 missing calls", mode, calls))
        require(calls[1] == calls[2] == calls[3] - 8 and sum(calls) == len(launches), ("L19 trace", calls))
        print("L19 submissions", calls, flush=True)
    print(summary, flush=True)


def main():
    require(sys.argv[1:] in (["trace"], ["check"], ["l19-trace"], ["l19-check"]) and digest(Path(sys.executable)) == PYTHON, "usage or Python")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-expert-"))
    print(root, flush=True)
    if sys.argv[1].startswith("l19-"):
        replay(root, revision, sys.argv[1][4:])
    else:
        test(root, revision, sys.argv[1])


if __name__ == "__main__":
    main()
