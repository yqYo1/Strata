"""Replay single and cross-checked integer planes on a short prompt sequence."""

import fcntl
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_transfer as transfer
from front_transfer import LOCK, ROOT, check, unit

# Hold the overlap and tracing constant. Planes 8 evaluates the direct
# product and both expansion kernels against it before accumulation.
SETTINGS = ((7, False), (0, False), (7, True), (8, False))
ORDER = tuple((2, 1, p, a) for p, a in SETTINGS + SETTINGS[::-1])


def verify():
    transfer.guard()
    path = str(Path(__file__).resolve().relative_to(ROOT))
    check(Path(__file__).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP plane test")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(6200)
        transfer.main(ORDER, verify)
        signal.alarm(0)
