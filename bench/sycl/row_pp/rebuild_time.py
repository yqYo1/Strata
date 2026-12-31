"""Independent first and second requests, four balanced sequences per workload."""

import fcntl
import os
from pathlib import Path
import signal
import sys

SOURCE = Path(__file__).resolve()
sys.path.insert(0, str(SOURCE.parent))
import rebuild_proof as proof
from rebuild_proof import LOCK, ROOT, check, git

A = (0, 1, 2, 4, 3)
B = (3, 2, 0, 4, 1)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def main():
    cases = []
    for task, order in ORDER:
        check(task in proof.proof.base.BASE and sorted(order) == list(range(5)), "timing order")
        cases.extend((task, m) for m in order)
    check(len(cases) == 40, "independent blocks")
    path = str(SOURCE.relative_to(ROOT))

    def guard():
        check(SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)

    guard()
    proof.run(cases, False, guard)
    guard()
    print("PP history timing complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP history service comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(23000)
        main()
        signal.alarm(0)
