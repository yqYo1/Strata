"""Balanced serial TG timing after the independent placement and rank checks."""

import fcntl
import os
from pathlib import Path
import signal
import sys

SOURCE = Path(__file__).resolve()
sys.path.insert(0, str(SOURCE.parent))
import victim_proof as proof
from victim_proof import LOCK, ROOT, check, git, public

A = (4, 7, 0, 1, 3, 2)
B = (1, 2, 0, 4, 7, 3)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def main():
    path = str(SOURCE.relative_to(ROOT))
    for task, order in ORDER:
        check(task in proof.BASE and sorted(order) == [0, 1, 2, 3, 4, 7], "timing order")
    check(len(ORDER) == 8, "eight independent blocks")
    cases = tuple((task, m) for task, order in ORDER for m in order)

    def guard():
        check(SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
        proof.guard()

    class Stage(proof.Stage):
        def verify(self):
            check(SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
            super().verify()

    def run(series):
        def checked(overlay, **kwargs):
            check(kwargs["test"] is proof.linear.trial, "full request")
            task = kwargs["task"]
            kwargs["stage"] = lambda m: Stage(m, task, False, {})
            return series(overlay, **kwargs)

        proof.series(checked, cases, False)

    guard()
    public.live.main(run)
    guard()
    print("victim timing complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG placement comparison")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(34500)
        main()
        signal.alarm(0)
