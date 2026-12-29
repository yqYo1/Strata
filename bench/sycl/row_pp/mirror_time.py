"""Measure TG-only admission, upload and service controls in separate Unbound processes."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_time as service
import mirror_probe as probe
from run import ROOT, LOCK, check, git


class Mirror(service.Stage):
    option = "STRATA_ROW_TG_MIRROR"
    protocol = probe
    levels = tuple(range(8))

    def verify(self):
        super().verify()
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "TG timing controller")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[args.index("--prompt-cache") + 1] == "2" and child[self.option] == str(self.mask)
              and not any(v in child for v in ("STRATA_ROW_ROUTE_FILE", "STRATA_ROW_CHECK_COPY",
                  "STRATA_ROW_TG_TAIL", "STRATA_ROW_CHECK_POLICY", "STRATA_TRACE",
                  "STRATA_QWEN4_DECODE_ROUTES", "STRATA_ROW_MIXED_AUDIT")),
              "prompt cache and TG control")

    def evidence(self, data):
        check(not re.search(rb"^(?:MIRROR(?:HITS|IDS|ROOM)|ROW(?:BYTES|COPY|PLAN|PUBLISHED|KEPT)) ",
                            data, re.M), "unexpected observer")
        rooms = probe.live.numbers(data, rb"^ROWROOM (\d+) (\d+) (\d+) (\d+) (\d+)$")
        print("PP samples", self.mask, rooms, flush=True)
        check([w for w, *_ in rooms] == [16384, 16381] and
              all(size > 0 and probe.MARGIN <= free <= total and limit >= probe.EXTENT
                  for _, size, free, total, limit in rooms), "PP room under TG storage")
        loads = probe.live.numbers(data, rb"^MIRRORLOAD (\d+) (\d+) (\d+) (\d+) (\d+)$")
        print("TG uploads", self.mask, loads, flush=True)
        check(len(loads) == int(self.mask == 2 or self.mask >= 4), "upload events")
        for arm, count, sent, size, us in loads:
            check(arm == self.mask and count == sent == 80 and 0 < us and
                  0 <= probe.EXTENT-size <= 80*262144 and (probe.EXTENT-size) % 262144 == 0,
                  "physical TG uploads")


def main():
    # All 8 treatments use the same immutable worker and both requests in one process.
    # Every order is repeated backwards for each workload in independent processes.
    seq = [(task, mode) for task, order in (
        ("summary", (0, 1, 2, 3, 4, 5, 6, 7)), ("ja", (7, 6, 5, 4, 3, 2, 1, 0)),
        ("ja", (0, 1, 2, 3, 4, 5, 6, 7)), ("summary", (7, 6, 5, 4, 3, 2, 1, 0)),
    ) for mode in order]
    check(len(seq) == 32 and len(set(seq)) == 16, "TG pairs")

    def compare(run):
        seen = {}
        blocks = service.Blocks()
        for j, (task, mode) in enumerate(seq, 1):
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 4200, "incomplete TG order")
            print("factor", j, task, mode, flush=True)
            started = time.monotonic()
            run(service.public.live.packed.ORIGINAL, test=service.trial, stage=Mirror,
                task=task, mode=mode, seen=seen, blocks=blocks)
            print("complete", j, task, mode, time.monotonic() - started, flush=True)
        check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 128, "TG repeats")

    Mirror(0).verify()
    service.public.live.main(compare)
    Mirror(0).verify()
    print("TG mirror screen complete", flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("TG mirror timing")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(28000)
        main()
        signal.alarm(0)
