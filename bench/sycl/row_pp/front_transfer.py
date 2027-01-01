"""Compare the three transfer schedules on a fixed short PP sequence."""

import fcntl
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_first as first
from front_first import ROOT, LOCK, check, live, replay, s, unit

# u=2 overlaps Level Zero and compute, u=1 waits before
# issuing the same transfer, u=0 uses the compute queue.
FIRST = ((2, 0), (1, 1), (0, 0), (0, 1), (1, 0), (2, 1))
ORDER = tuple((u, t, 7, False) for u, t in FIRST + FIRST[::-1])
HISTORICAL = "915e526e16be71b52223ff2f7be34be9f19f96668bbf89398baf0c06ad1cb3a7"


def guard():
    path = str(Path(__file__).resolve().relative_to(ROOT))
    check(Path(__file__).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    first.guard(True)


def main(order=ORDER, verify=guard):
    verify()
    docs = replay.fixture()

    def runs(exercise):
        expected = {}
        observed = {}
        primers = None
        failed = 0
        reference = None
        n = 0
        for i, (upload, trace, planes, audit) in enumerate(order):
            print("transfer", i, upload, trace, flush=True)
            print("planes", planes, int(audit), flush=True)
            verify()
            examples, seed = exercise(live.packed.ORIGINAL, test=first.one, docs=docs, trace=trace,
                                      count=1, upload=upload, repeat=2, planes=planes, check_copy=audit)
            verify()
            check(len(seed) == 6, "primer coverage")
            if primers is None:
                primers = seed
            s.repeat(primers, seed)
            for j, (idx, actual) in enumerate(zip(first.SUBSET + (22, 3, 22, 3), examples, strict=True)):
                n += 1
                row, tags, routes, host = actual
                key = row[3][0]
                if idx == 3 and key[3] == HISTORICAL and reference is None:
                    reference = row
                baseline, before, _, _ = expected.setdefault(idx, actual)
                check(baseline[3][0][:3] == key[:3] and row[2] == baseline[2], "first label")
                print("contrast", i, j, idx, key[3][:16], row[1][:16], flush=True)
                mismatch = first.differences(before, tags, "GDN")
                if trace:
                    _, _, old, rows = observed.setdefault(idx, actual)
                    mismatch |= first.differences(old, routes, "routes")
                    mismatch |= first.differences([r[1] for r in rows], [r[1] for r in host], "IDs")
                    first.differences([r[0] for r in rows], [r[0] for r in host], "activation")
                    print("route digest", s.BYTE(b"".join(a+b for a, b in routes)), flush=True)
                if row != baseline:
                    print("delta", idx, replay.distance(baseline[0], row[0], 0),
                          replay.outcome(baseline[0], 0), replay.outcome(row[0], 0), flush=True)
                failed += int(mismatch or row != baseline)
        print("transfer contrasts", n, "not equal to first", failed, flush=True)
        check(n == 10 * len(order) and len(expected) == len(observed) == 6 and reference is not None, "coverage")
        check(not failed, "differences between matched requests")

    live.main(runs)
    verify()
    print("transfer screen complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP transfer screen")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(6200)
        main()
        signal.alarm(0)
