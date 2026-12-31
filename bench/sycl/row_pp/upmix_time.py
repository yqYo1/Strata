"""Independent first and second requests, four balanced sequences per workload."""

import fcntl
import os
from pathlib import Path
import signal
import sys

SOURCE = Path(__file__).resolve()
sys.path.insert(0, str(SOURCE.parent))
import upmix_proof as proof
from upmix_proof import LOCK, ROOT, check, git

A = (0, 1, 2, 3, 7, 4)
B = (7, 2, 0, 4, 3, 1)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def main():
    cases = []
    for task, order in ORDER:
        check(task in proof.base.BASE and sorted(order) == [0, 1, 2, 3, 4, 7], "timing order")
        cases.extend((task, m) for m in order)
    check(len(cases) == 48, "independent blocks")
    path = str(SOURCE.relative_to(ROOT))

    def guard():
        check(SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)

    guard()
    proof.run(cases, False, guard)
    guard()
    print("PP mix timing complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP mix service comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(34500)
        main()
        signal.alarm(0)
