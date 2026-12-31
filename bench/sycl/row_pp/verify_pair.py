"""Adjacent service pairs for the TG-only change and the following PP."""

import fcntl
import os
from pathlib import Path
import signal
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import verify_time as trial
from verify_time import LOCK, ROOT, check, control, live, proof, unit, work


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    trial.guard()


class Pair(trial.Attention):
    protocol = sys.modules[__name__]


def main():
    cases = []
    for block in range(6):
        for task in (("summary", "ja") if block % 2 == 0 else ("ja", "summary")):
            pair = (-1, 9) if (block in (0, 3, 4)) == (task == "summary") else (9, -1)
            cases.extend((task, mode) for mode in pair)
    check(len(cases) == 24 and all(cases.count((t, m)) == 6
          for t in ("summary", "ja") for m in (-1, 9)), "paired order")
    proof.guard(full=True)
    guard()
    live.main(lambda run: control.proof.base.series(run, cases, False, policy=Pair))
    guard()
    proof.guard(full=True)
    print("TG attention pair complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG attention pairs")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(15000)
        main()
        signal.alarm(0)
