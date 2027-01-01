"""Check the exact loan and turn checkpoint boundaries in the fitted PP worker."""

import fcntl
import json
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_probe as proof
import seam_trial as seam
from front_probe import LOCK, ROOT, check, live, s, unit


def guard(path, full=False):
    check(path == proof.work(), "fitted PP engine")
    for name in (__file__, seam.__file__):
        f = Path(name).resolve()
        check(f.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + str(f.relative_to(ROOT))), name)
    proof.guard(full=full)


def setup(args, child):
    proof.setup(args, child, False)


def inspect(frame, profile, reads):
    seam.validate(frame, profile, reads)
    proof.audit_fields(frame)
    mixers, calls = [], []
    for a, b, kind in reads:
        if kind != "layer":
            continue
        n = b - a
        check(1025 <= n <= 2049, "seam length")
        tc = 1024 if n <= 2048 else 2048
        mixers.append((0, 0, a, n, 0, 160, 0) if tc == 1024 else (3, 0, a, n, 80, 80, 0))
        for layer in range(3, 40, 4):
            for pos in range(a, b, tc):
                height = min(tc, b - pos)
                calls.append((5, 5 if height == 2048 else 0, 0, layer, pos, height))
    for tag, count, expected in ((b"ROWMIX", 7, mixers), (b"ROWBYTES", 6, calls)):
        got = live.numbers(frame, b"^" + tag + rb" (\d+)" * count + rb"$")
        check(got == expected and frame.count(tag + b" ") == len(expected),
              ("tag", tag, got[:2], expected[:2]))
    check(not re.search(rb"^ROW(FRONT|MIXDIFF|BYTEDIFF|WIDE) ", frame, re.M), "unexpected side path")


def main():
    path = proof.work()
    guard(path, True)
    items = [seam.fixed(pair, i) for i, pair in enumerate(seam.PAIRS)]
    wire = json.dumps([items, seam.FORCE], separators=(",", ":")).encode()
    check(s.BYTE(wire) == seam.WIRE, "pinned seam inputs")

    def runs(exercise):
        for mode in (1, 0):
            exercise(live.packed.ORIGINAL, test=seam.proof, work=path, mode=mode, items=items,
                     verify_worker=guard, configure=setup, check_frame=inspect)

    live.main(runs)
    guard(path, True)
    print("short PP seams complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("short PP seams")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(4200)
        main()
        signal.alarm(0)
