"""Unbound layer 7 mixed-type prefill projections and slot lifetime."""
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


def main():
    require(sys.argv[1:] in (["trace"], ["check"]) and digest(Path(sys.executable)) == PYTHON, "usage or Python")
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-expert-"))
    print(root, flush=True)
    test(root, revision, sys.argv[1])


if __name__ == "__main__":
    main()
