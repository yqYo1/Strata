"""Matched cold and cached HTTP turns for each eligible PP attention change."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_time as linear
import cooperative_proof as probe
from bytes_time import LOCK, ROOT, check, git, public


class Stage(linear.Stage):
    protocol = probe
    option = probe.OPTION
    levels = (0, 1, 2, 3, 4, 5, 6)

    def configure(self, args, child):
        check(args.count("--prompt-cache") == 1 and args[args.index("--prompt-cache") + 1] == "2",
              "automatic prompt cache")
        super().configure(args, child)

    def verify(self):
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "PP series controller")
        super().verify()


class Check2045(Stage):
    audit = True


def check_tail():
    Check2045(6).verify()

    def exercise(run):
        seen = {}
        blocks = linear.Blocks()
        print("HTTP 2045-tail audit, no timing credit", flush=True)
        run(public.live.packed.ORIGINAL, test=linear.trial, task="summary", mode=6, seen=seen,
            blocks=blocks, stage=Check2045)
        check(len(seen) == 2 and len(blocks.witness) == 2 and blocks.count == 4, "tail coverage")

    public.live.main(exercise)
    Check2045(6).verify()


def main():
    Stage(1).verify()
    # Reversed second blocks balance linear drift within each task.
    # Different starts also change the neighbors of the same arm.
    sequence = [
        ("summary", (0, 1, 2, 3, 4, 5, 6)),
        ("ja", (4, 5, 2, 3, 0, 6, 1)),
        ("ja", (1, 6, 0, 3, 2, 5, 4)),
        ("summary", (6, 5, 4, 3, 2, 1, 0)),
    ]
    check(all(sorted(order) == list(Stage.levels) for _, order in sequence), "incomplete block")

    def compare(run):
        seen = {}
        blocks = linear.Blocks()
        for k, (task, order) in enumerate(sequence, 1):
            for level in order:
                check(signal.getitimer(signal.ITIMER_REAL)[0] > 1950, "remaining PP series budget")
                print("factor", k, task, level, flush=True)
                t = time.monotonic()
                run(public.live.packed.ORIGINAL, test=linear.trial, task=task, mode=level, seen=seen,
                    blocks=blocks, stage=Stage)
                print("complete", k, task, level, time.monotonic() - t, flush=True)
        check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 112, "HTTP completeness")

    public.live.main(compare)
    Stage(6).verify()
    print("PP steps complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP step comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(25200)
        check_tail()
        main()
        signal.alarm(0)
