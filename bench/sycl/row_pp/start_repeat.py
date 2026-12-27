"""Retry the long numeric proof alone, keeping the stopped worker unchanged."""

import fcntl
import re
import subprocess
import time
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import value_proof as probe


def replay(run):
    observed = {}
    for index, early in enumerate((1, 0, 0, 1)):
        start = int(time.time())
        print("repeat", index, early, flush=True)
        try:
            run(probe.live.packed.ORIGINAL, test=probe.bounded, long=True, early=early, observed=observed)
        finally:
            log = subprocess.check_output(
                ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], text=True, timeout=30
            )
            probe.check(
                len(log) < 8 << 20
                and not re.search(
                    r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                    log,
                    re.I,
                ),
                log[-900:],
            )
        print("validated", index, early, flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("long graph replay")

    with probe.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(5400)
        probe.guard()
        probe.live.main(replay)
        signal.alarm(0)
