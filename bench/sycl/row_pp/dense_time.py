"""Pair PP GDN weight reuse on the two serialized HTTP workloads."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dense_proof as probe
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public


class Stage(linear.Stage):
    protocol = probe
    option = probe.OPTION
    levels = (0, 1)
    pp_lengths = (32765,)

    def verify(self):
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "PP GDN series controller")
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        probe.fitted.configure(args, child, 2, 5, False, expected=probe.work())
        check(child[self.option] == str(self.mask) and self.option + "_CHECK" not in child,
              "GDN mode")

    def evidence(self, data):
        probe.fitted.coverage(data, 2, 5, False, 32765)
        probe.counts(data, self.mask, self.pp_lengths)


class Replies(linear.Blocks):
    def __call__(self, task, name, n, words):
        super().__call__(task, name, n, words)
        check((n, words) == self.witness[task, name], "reply blocks")


def compare(run):
    blocks = Replies()
    seen = {}
    # Four process pairs per workload with balanced direction and position.
    sequence = (
        ("summary", (0, 1)), ("ja", (1, 0)),
        ("ja", (0, 1)), ("summary", (1, 0)),
        ("summary", (1, 0)), ("ja", (0, 1)),
        ("ja", (1, 0)), ("summary", (0, 1)),
    )
    for k, (task, order) in enumerate(sequence, 1):
        check(sorted(order) == list(Stage.levels), "incomplete block")
        for level in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 4200, "remaining PP series budget")
            print("factor", k, task, level, flush=True)
            t = time.monotonic()
            run(public.live.packed.ORIGINAL, test=linear.trial, task=task, mode=level,
                seen=seen, blocks=blocks, stage=Stage)
            print("complete", k, task, level, time.monotonic() - t, flush=True)
    check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 64, "HTTP completeness")


def pressure(run):
    sys.path.insert(0, str(HERE.parent))
    import row_monitor as monitor

    check(public is monitor.public, "attribution worker dependency")
    monitor.verify()
    monitor.clock_probe()
    controls = []
    for observed in (0, 1, 1, 0):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 2300, "attribution budget")
        print("attribution", observed, flush=True)
        stage = Stage(0)
        stage.verify()
        controls.append(run(public.live.packed.ORIGINAL, test=monitor.trial, task="summary",
                            observed=observed, work=linear.pp_link.CAPACITY, instrument=stage, count=256))
    for name, (a, b, c, d) in zip(("PP", "TG"), zip(*controls, strict=True), strict=True):
        ratio = (b+c)/(a+d)
        print("observer", name, a, b, c, d, ratio,
              max(a, d)/min(a, d) <= 1.05 and 0.95 <= ratio <= 1.05, flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP GDN comparison")

    check(sys.argv[2:] in ([], ["--monitor"]), "arguments")
    measuring = len(sys.argv) == 3
    if measuring:
        sys.argv.pop()
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(9600 if measuring else 21600)
        Stage(0).verify()
        public.live.main(pressure if measuring else compare)
        Stage(1).verify()
        signal.alarm(0)
        print("PP GDN complete", "attribution" if measuring else "series", flush=True)
