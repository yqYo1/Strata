"""Pair PP product storage choices on the two serialized HTTP workloads."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bank_proof as probe
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public


class Stage(linear.Stage):
    protocol = probe
    option = probe.OPTION
    levels = (0, 1, 2, 3)

    def verify(self):
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "PP series controller")
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check(args[args.index("--prompt-cache") + 1] == "2" and child["STRATA_ROW_PLANES"] == "7",
              "prompt cache and products")

    def evidence(self, data):
        check(public.live.numbers(data, rb"^ROWPLANES (\d+) (\d+)$")
              == [(7, n * 320) for n in (16384, 16381)], "both sweeps")
        probe.product_coverage(data, self.mask, 7, (16384, 16381), self.shapes)


class Replies(linear.Blocks):
    def __call__(self, task, name, n, words):
        super().__call__(task, name, n, words)
        check((n, words) == self.witness[task, name], "reply blocks")


def compare(run):
    blocks = Replies()
    seen = {}
    shapes = {}
    # Reverse both task and level order. Exercise one axis at a time
    # between neighboring levels in each cold-start block.
    sequence = (
        ("summary", (0, 1, 3, 2)),
        ("ja", (3, 2, 0, 1)),
        ("ja", (1, 0, 2, 3)),
        ("summary", (2, 3, 1, 0)),
    )
    for k, (task, order) in enumerate(sequence, 1):
        check(sorted(order) == list(Stage.levels), "incomplete block")
        Stage.shapes = shapes.setdefault(task, {})
        for level in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 4200, "remaining PP series budget")
            print("factor", k, task, level, flush=True)
            t = time.monotonic()
            run(public.live.packed.ORIGINAL, test=linear.trial, task=task, mode=level,
                seen=seen, blocks=blocks, stage=Stage)
            print("complete", k, task, level, time.monotonic() - t, flush=True)
    check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 64, "HTTP completeness")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP product comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(21600)
        Stage(0).verify()
        public.live.main(compare)
        Stage(3).verify()
        signal.alarm(0)
        print("PP product series complete", flush=True)
