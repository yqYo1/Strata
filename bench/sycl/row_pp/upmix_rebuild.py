"""Attribute prompt time inside DFlash2 begin_request for the two cache turns."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

SOURCE = Path(__file__).resolve()
sys.path.insert(0, str(SOURCE.parent))
import upmix_proof as proof
from upmix_proof import LOCK, ROOT, check, git

CASES = (("summary", 0), ("summary", 7), ("ja", 3), ("ja", 0),
         ("ja", 0), ("ja", 3), ("summary", 7), ("summary", 0))
RING = rb"^strata dflash2 ring: request (\d+) resume (\d+) of (\d+): [^\n]*?" \
       rb"rebuilt (\d+) rows \(missing (\d+)\) in (\d+\.\d+) ms$"
NOTICE = rb"^strata serve: DFlash2: (\d+) context rows of the window rebuilt " \
         rb"from the drafter's log in (\d+\.\d+) ms$"


def controller():
    path = str(SOURCE.relative_to(ROOT))
    check(SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)


def history(data, task):
    rows = re.findall(RING, data, re.M)
    notices = re.findall(NOTICE, data, re.M)
    for row in rows:
        print("history", task, *(v.decode("ascii") for v in row), flush=True)
    check(len(rows) == data.count(b"strata dflash2 ring: request ") == 2, "two requests")
    times = []
    for turn, row in enumerate(rows):
        req, resume, n, rebuilt, missing = map(int, row[:5])
        check((req, resume, n) == (1+turn, 32765*turn, 32769), "resume position")
        check(missing == 0 and rebuilt <= 2043*turn, ("unexpected history", row))
        if rebuilt:
            times.append((rebuilt, float(row[5])))
    check(len(notices) == len(times) == data.count(b"context rows of the window rebuilt ")
          and b"the ring starts over" not in data, "rebuild notices")
    for (count, ms), (done, last) in zip(times, notices, strict=True):
        print("history-end", task, int(done), float(last), flush=True)
        check(int(done) == count and float(last) >= ms-0.056, "inconsistent last_ms")


class Clock(proof.Stage):
    def verify(self):
        controller()
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check(not any(k.startswith("STRATA_DF2_RING") for k in child), "drafter log overrides")
        child["STRATA_DF2_RING_STATS"] = "1"

    def evidence(self, data):
        history(data, self.task)
        super().evidence(data)


def main():
    controller()
    proof.guard()
    proof.public.live.main(lambda series: proof.base.series(series, CASES, False, policy=Clock))
    proof.guard()
    controller()
    print("history diagnostic complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP history checks")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(10600)
        main()
        signal.alarm(0)
