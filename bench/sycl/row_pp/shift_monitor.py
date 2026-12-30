"""Attribute unexpectedly long first requests on the packed PP control."""

import fcntl
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shift_time as service
from bytes_time import LOCK, ROOT, check, git, pp_link, public

sys.path.insert(0, str(HERE.parent))
import row_monitor as monitor


class Probe(service.Stage):
    def verify(self):
        super().verify()
        monitor.verify()
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "counter controller")
        check(monitor.public is public, "worker dependency")

    def evidence(self, data):
        super().evidence(data)
        check(not any(t in data for t in (b"ROWPPHOST ", b"ROWPPKV ", b"ROWPVSHIFT ",
                                         b"ROWBYTEOK ", b"ROWBYTEDIFF ")), "attribution only")


def sample(run):
    Probe(0).verify()
    monitor.clock_probe()
    times = []
    for observed in (0, 1, 1, 0):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 2100, "remaining observer budget")
        print("counter", observed, flush=True)
        times.append(run(public.live.packed.ORIGINAL, test=monitor.trial, task="summary",
                         observed=observed, work=pp_link.CAPACITY, instrument=Probe(0), count=192))
    for name, seq in zip(("PP", "TG"), zip(*times, strict=True), strict=True):
        a, b, c, d = seq
        ratio = (b+c)/(a+d)
        print("observer", name, seq, ratio, max(a,d)/min(a,d) <= 1.05 and 0.95 <= ratio <= 1.05,
              flush=True)
    Probe(0).verify()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("first-request attribution")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(7200)
        Probe(0).verify()
        public.live.main(sample)
        Probe(0).verify()
        signal.alarm(0)
        print("counter comparison complete", flush=True)
