"""Compare CPU task boundaries for TG on the two serialized HTTP workloads."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tg_pool_proof as probe
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public


class Stage(linear.Stage):
    protocol = probe
    option = probe.OPTION
    levels = (0, 1, 2, 3)
    pp_lengths = (32765,)
    traffic = {}

    def verify(self):
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "TG schedule controller")
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check(child.pop(self.option) == str(self.mask), "TG policy")
        probe.configure(args, child, self.mask, False)

    def evidence(self, data):
        probe.fitted.coverage(data, 2, 5, False, 32765)
        rows = probe.totals(data, self.mask, False)
        check(len(rows) == 2, "two TG turns")
        for turn, row in enumerate(rows):
            check(row[2] in (906, 1023) and row[3:6] == self.traffic.setdefault(
                (row[2], turn), row[3:6]), "changed TG counts")


class Diagnostic(Stage):
    def __init__(self, observed):
        super().__init__(0)
        self.observed = observed

    def configure(self, args, child):
        super().configure(args, child)
        check("STRATA_QWEN4_DECODE_EXCHANGE" not in child, "exchange override")
        if self.observed:
            child.update(STRATA_DECODE_TIMING="1", STRATA_QWEN4_DECODE_EXCHANGE="1")

    def evidence(self, data):
        probe.fitted.coverage(data, 2, 5, False, 32765)
        check(len(probe.totals(data, self.mask, False)) == 1, "single TG turn")
        if not self.observed:
            check(b"strata decode timing:" not in data and b"Q4 decode exchange " not in data,
                  "unexpected TG timing")

    def decode(self, data, row):
        if self.observed:
            linear.row_long.decode_report(data, row, check, subchunk=True)


class Replies(linear.Blocks):
    def __call__(self, task, name, n, words):
        super().__call__(task, name, n, words)
        check((n, words) == self.witness[task, name], "reply blocks")


def compare(run):
    blocks = Replies()
    seen = {}
    # Each mask occurs in every position once per workload.
    sequence = (
        ("summary", (0, 1, 3, 2)), ("ja", (3, 2, 0, 1)),
        ("ja", (1, 0, 2, 3)), ("summary", (2, 3, 1, 0)),
        ("summary", (1, 0, 2, 3)), ("ja", (2, 3, 1, 0)),
        ("ja", (0, 1, 3, 2)), ("summary", (3, 2, 0, 1)),
    )
    for k, (task, order) in enumerate(sequence, 1):
        check(sorted(order) == list(Stage.levels), "incomplete block")
        for level in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 4200, "remaining TG series budget")
            print("factor", k, task, level, flush=True)
            t = time.monotonic()
            run(public.live.packed.ORIGINAL, test=linear.trial, task=task, mode=level,
                seen=seen, blocks=blocks, stage=Stage)
            print("complete", k, task, level, time.monotonic() - t, flush=True)
    check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 128 and len(Stage.traffic) == 4, "HTTP completeness")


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
        stage = Diagnostic(observed)
        stage.verify()
        controls.append(run(public.live.packed.ORIGINAL, test=monitor.trial, task="summary",
                            observed=observed, work=linear.pp_link.CAPACITY, instrument=stage, count=256))
    for name, (a, b, c, d) in zip(("PP", "TG"), zip(*controls, strict=True), strict=True):
        ratio = (b+c)/(a+d)
        print("observer", name, a, b, c, d, ratio,
              max(a, d)/min(a, d) <= 1.05 and 0.95 <= ratio <= 1.05, flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG pool comparison")

    check(sys.argv[2:] in ([], ["--monitor"]), "arguments")
    measuring = len(sys.argv) == 3
    if measuring:
        sys.argv.pop()
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(9600 if measuring else 28800)
        Stage(0).verify()
        public.live.main(pressure if measuring else compare)
        Stage(1).verify()
        signal.alarm(0)
        print("TG pool complete", "attribution" if measuring else "series", flush=True)
