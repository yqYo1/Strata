"""Pair PP scheduling and attention on the two serialized HTTP workloads."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitted_proof as probe
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public


class Stage(linear.Stage):
    protocol = probe
    option = probe.OPTION
    levels = (0, 1, 5, 8, 9, 13)

    def __init__(self, level):
        super().__init__(level)
        self.mask = level & 7
        self.width_mode = 2 if level & 8 else 0
        if self.width_mode:
            self.pp_lengths = (32765,)

    def verify(self):
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "PP series controller")
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        probe.configure(args, child, self.width_mode, self.mask, self.audit)

    def evidence(self, data):
        probe.coverage(data, self.width_mode, self.mask, self.audit, 32765)


class Audit(Stage):
    audit = True


class Replies(linear.Blocks):
    def __call__(self, task, name, n, words):
        super().__call__(task, name, n, words)
        check((n, words) == self.witness[task, name], "reply blocks")


def check_tail(run):
    seen = {}
    blocks = Replies()
    print("Audit the 2045-row tail on one fitted window", flush=True)
    run(public.live.packed.ORIGINAL, test=linear.trial, task="summary", mode=13, seen=seen,
        blocks=blocks, stage=Audit)
    check(len(seen) == len(blocks.witness) == 2 and blocks.count == 4, "tail coverage")


def compare(run, *, repeat=False):
    blocks = Replies()
    seen = {}

    # Change one axis at a time and reverse the sequence within each task.
    sequence = (
        ("summary", (0, 8, 9, 1, 5, 13)),
        ("ja", (13, 5, 1, 9, 8, 0)),
        ("ja", (0, 8, 9, 1, 5, 13)),
        ("summary", (13, 5, 1, 9, 8, 0)),
    )
    levels = Stage.levels
    if repeat:
        levels = (0, 5, 13)
        sequence = (
            ("summary", (0, 5, 13)),
            ("ja", (5, 13, 0)),
            ("ja", (13, 5, 0)),
            ("summary", (0, 13, 5)),
            ("summary", (5, 13, 0)),
            ("ja", (0, 5, 13)),
            ("ja", (0, 13, 5)),
            ("summary", (13, 5, 0)),
        )
    for k, (task, order) in enumerate(sequence, 1):
        check(sorted(order) == list(levels), "incomplete block")
        for level in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 4200, "remaining PP series budget")
            print("factor", k, task, level, flush=True)
            t = time.monotonic()
            run(public.live.packed.ORIGINAL, test=linear.trial, task=task, mode=level,
                seen=seen, blocks=blocks, stage=Stage)
            print("complete", k, task, level, time.monotonic() - t, flush=True)
    check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 96, "HTTP completeness")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("Fitted PP comparison")

    repeat = sys.argv[2:] == ["--handoff"]
    if repeat:
        sys.argv.pop()
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(25200)
        if not repeat:
            Audit(13).verify()
            public.live.main(check_tail)
        Stage(0).verify()
        print("handoff check", int(repeat), flush=True)
        public.live.main(lambda run: compare(run, repeat=repeat))
        Stage(13).verify()
        signal.alarm(0)
        print("Fitted PP series complete", flush=True)
