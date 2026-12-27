"""Reverse only the ordering in the gated Japanese TG investigation."""

import fcntl
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import value_time as timing
from value_time import LOCK, ROOT, check, git, public

SOURCE = "365369dc2f3609fbd62a8cac9f2c4c4c50ae40b1"


def verify():
    path = Path(__file__).resolve()
    check(
        path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
        "reverse plan",
    )
    git(ROOT, "merge-base", "--is-ancestor", SOURCE, sys.argv[1])
    git(
        ROOT,
        "diff",
        "--exit-code",
        SOURCE,
        sys.argv[1],
        "--",
        "bench/sycl/row_long.py",
        "bench/sycl/row_http.py",
        "bench/sycl/row_coding.py",
        "bench/sycl/row_pp/value_time.py",
        "bench/sycl/row_pp/dual_http.py",
        "bench/sycl/row_pp/value_proof.py",
        "bench/sycl/row_pp/dual_suite.py",
    )
    timing.proof.guard()
    timing.suite.verify_clients()


def compare(run):
    observations = {}
    results = [[], []]
    for char in "10010110":
        verify()
        arm = int(char)
        print("replay", "ja", arm, flush=True)
        result = run(
            public.live.packed.ORIGINAL, test=timing.trial, task="ja", arm=arm, observed=observations
        )
        verify()
        results[arm].append(result)
    for turn in (0, 1):
        for k, phase in enumerate(("PP", "TG")):
            delta = [b[turn][k] - a[turn][k] for a, b in zip(*results, strict=True)]
            print("delta_ms", "ja", turn, phase, delta, flush=True)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("reverse order")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(10000)
        verify()
        public.live.main(compare)
        signal.alarm(0)
