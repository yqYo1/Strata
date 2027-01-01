"""Observe first use on the unchanged fitted service and its new shared control."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import verify_time as service
from verify_time import LOCK, ROOT, check, control, live, proof, unit

sys.path.insert(0, str(ENTRY.parents[1]))
import row_monitor as meter


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    service.guard()
    meter.verify()
    check(meter.public is proof.pp_link.public, "service identity")


class Cold(control.Replay):
    def __init__(self, image):
        super().__init__(0, "summary", False, {})
        check(image in (-2, -1), "control")
        self.protocol = control if image == -2 else service
        self.image = image

    def verify(self):
        super().verify()
        guard()

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == self.protocol.work() / "strata" and
              child["STRATA_ROW_SKIP_Q8"] == "1" and child["STRATA_SH_STREAM"] == "0" and
              args[args.index("--prompt-cache") + 1] == "2" and
              not any(k.startswith((proof.OPTION, "STRATA_QFUSE", "STRATA_VERIFY_QDEDUP",
                                    "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED", "STRATA_FOLLOW"))
                      for k in child), "shared configuration")

    def evidence(self, data):
        control.proof.base.fitted.coverage(data, 2, 5, False, 32765)
        control.proof.counts(data, 3, False, [(0, 32765)])
        proof.capture(data, self.image, (), ())
        check(not re.search(rb"^ROWRESTORE|^Q4 routes |^strata decode timing:|^ROWBYTEOK |^ROWBYTEDIFF |"
                            rb"^ROWPPHOST |^ROWPPKV |^ROWPVSHIFT |^ROWPUBLISHED |^ROWADJACENT |"
                            rb"^strata dflash2 ring:", data, re.M), "instrumentation")
        ranks = live.numbers(data, rb"^ROWDF2TOP (\d+) (\d+) (\d+)$")
        check((0, 248320, 7) in ranks and all(m == 0 and n == 248320 and 1 <= t <= 7 for m, n, t in ranks),
              "draft dispatch")
        (lease,) = live.numbers(data, rb"^ROWVICTIMS" + rb" (\d+)"*12 + rb"$")
        print("first lease", *lease, flush=True)
        check(data.count(b"ROWVICTIMS ") == 1 and lease[:-1] ==
              (1, 906, 211, 3115, 0, 5936285696, 842, 0, 0, 0, 0) and lease[-1] > 0,
              "summary transfer counts")
        clocks = re.findall(rb"^ROWPROCESS (.+)$", data, re.M)
        check(len(clocks) == 5 and 0 < int(clocks[4].split()[1]) <
              min(int(clocks[i].split()[1]) for i in (0, 3)), "clock overhead")


def sample(run):
    guard()
    meter.clock_probe()
    result = {-2: [], -1: []}
    for observed, order in ((0, (-2, -1)), (1, (-1, -2)), (1, (-2, -1)), (0, (-1, -2))):
        for image in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 2300, "remaining observer time")
            print("sample", image, observed, flush=True)
            times = run(live.packed.ORIGINAL, test=meter.trial, task="summary", observed=observed,
                        work=proof.pp_link.CAPACITY, instrument=Cold(image), count=120)
            print("measured", image, observed, *times, flush=True)
            result[image].append(times)
    for image, values in result.items():
        for name, seq in zip(("PP", "TG"), zip(*values, strict=True), strict=True):
            a, b, c, d = seq
            ratio = (b + c) / (a + d)
            print("observer", image, name, seq, ratio, max(a, d) / min(a, d) <= 1.05 and
                  0.95 <= ratio <= 1.05, flush=True)
    guard()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("shared control device counters")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(9200)
        proof.guard(full=True)
        live.main(sample)
        proof.guard(full=True)
        signal.alarm(0)
        print("control observations complete", flush=True)
