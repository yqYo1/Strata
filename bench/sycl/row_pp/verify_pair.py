"""Adjacent service pairs for the TG-only change and the following PP."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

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


def clock_check(data, turns):
    records = re.findall(rb"^ROWPROCESS (.+)\n", data, re.M)
    check(len(records) == 5 * turns, "clock coverage")
    for i in range(turns):
        pp, refill, gap, tg, cost = (r.split() for r in records[5*i:5*i+5])
        for phase, row in zip((b"pp", b"refill", b"gap", b"tg"), (pp, refill, gap, tg)):
            check(len(row) == 6 and row[0] == phase and all(x.isdigit() for x in row[1:]),
                  "phase fields")
        check(len(cost) == 2 and cost[0] == b"read_ns" and cost[1].isdigit(), "clock cost")
        # 0.1 percent of a phase in microseconds equals that number in ns.
        limit = min(int(pp[1]), int(tg[1]))
        check(0 < int(cost[1]) < limit, ("clock overhead ns", i, int(cost[1]), limit))
    return int(cost[1]), limit


def boundary_tests():
    def sample(pp, tg, cost):
        return (f"ROWPROCESS pp {pp} 0 0 0 0\nROWPROCESS refill 0 0 0 0 0\n"
                f"ROWPROCESS gap 1 0 0 0 0\nROWPROCESS tg {tg} 0 0 0 0\n"
                f"ROWPROCESS read_ns {cost}\n").encode()
    first = sample(12862605, 33413430, 14277)
    check(clock_check(first + sample(180807, 30653486, 180806), 2) == (180806, 180807),
          "clock just under")
    for bad in (sample(180807, 30653486, 253789), sample(180807, 30653486, 180807),
                sample(30653486, 180807, 180807), sample(10, 10, 0), first[:-1], b""):
        try:
            clock_check(first + bad, 2)
        except RuntimeError:
            continue
        raise RuntimeError("clock negative")


def adjacent(run):
    def worker(overlay, *, stage, blocks, mode, **kwargs):
        policy = stage(mode)
        turns = 0

        def observed(task, name, n, words):
            nonlocal turns
            blocks(task, name, n, words)
            if name != "answer":
                return
            # The client has finished SSE and closed both stopwatches.
            # Read only the worker's existing CPU records before reuse.
            turns += 1
            check(turns <= 2, "unexpected request")
            until = time.monotonic() + 10
            while True:
                with policy.log.open("rb") as stream:
                    data = stream.read((32 << 20) + 1)
                check(len(data) <= 32 << 20, "observer log size")
                if len(re.findall(rb"^ROWPROCESS read_ns \d+\n", data, re.M)) >= turns:
                    break
                check(time.monotonic() < until, "no native phase costs")
                time.sleep(0.02)
            print("clock gate", task, mode, turns, *clock_check(data, turns), flush=True)

        result = run(overlay, stage=lambda m: policy, blocks=observed, mode=mode, **kwargs)
        check(turns == 2, "both request clocks")
        return result
    return worker


def main():
    boundary_tests()
    cases = []
    for block in range(6):
        for task in (("summary", "ja") if block % 2 == 0 else ("ja", "summary")):
            pair = (-1, 9) if (block in (0, 3, 4)) == (task == "summary") else (9, -1)
            cases.extend((task, mode) for mode in pair)
    check(len(cases) == 24 and all(cases.count((t, m)) == 6
          for t in ("summary", "ja") for m in (-1, 9)), "paired order")
    proof.guard(full=True)
    guard()
    live.main(lambda run: control.proof.base.series(adjacent(run), cases, False, policy=Pair))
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
