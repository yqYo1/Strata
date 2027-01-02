"""Balanced service screen for the TG-only change and the following PP."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import step_proof as proof
from step_proof import LOCK, ROOT, check, control, live, unit, work

# Two different orders and their reversals, task order alternates.
# -2 old service, -1 new inactive, 0 split, 2/3/4/8 one width, 1 all.
A = (proof.OLD, *proof.MODES)
P = (proof.OLD, -1, 0, 1, 2, 3, 4, 8)
Q = (3, 2, 8, 4, proof.OLD, -1, 1, 0)
PAIRS = (P, P[::-1], Q, Q[::-1])
ORDER = tuple((t, PAIRS[i if t == "summary" else 3-i])
              for i in range(4)
              for t in (("summary","ja") if i%2 == 0 else ("ja","summary")))


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard()


class Group(control.Replay):
    @property
    def protocol(self):
        # Make every admission check see the actual worker, including
        # the original executable used in the integration control.
        return self

    def guard(self):
        guard()

    def work(self):
        return control.work() if self.mode_step == proof.OLD else work()

    def __init__(self, mode, task, audit, reference):
        # Keep previous prompt replay and automatic FIFO fixed.
        super().__init__(0, task, audit, reference)
        self.mode_step = mode
        check(not audit and mode in A, "serial width trial")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == self.protocol.work() / "strata" and child["STRATA_ROW_REPORT"] == "1" and
              child["STRATA_ROW_WORDS"] == "2" and "STRATA_ROW_EMPTY" not in child and
              "STRATA_ROW_SHORT" not in child and child["STRATA_ROW_SKIP_Q8"] == "1" and child["STRATA_SH_STREAM"] == "0" and
              not any(k.startswith((proof.OPTION, "STRATA_QFUSE", "STRATA_VERIFY_QDEDUP", "STRATA_SYCL_QSA_CHUNK_DOWN",
                                    "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED",
                                    "STRATA_FOLLOW", "STRATA_DIAG_POOL", "STRATA_POOL_SPIN_US", "STRATA_GDN_QK_REG",
                                    "STRATA_GDN_SPLIT", "STRATA_PRIVATE_B60_NEXT_POOL", "STRATA_VERIFY_NO_HOST",
                                    "STRATA_ROW_TG_REGIONS")) for k in child), "activation graph settings")
        check(self.protocol.work() == (control.work() if self.mode_step == proof.OLD else work()),
              "worker selection")
        check(args[args.index("--prompt-cache")+1] == "2", "cache retention")
        if self.mode_step >= 0:
            child[proof.OPTION] = str(self.mode_step)

    def evidence(self, data):
        super().evidence(data)
        proof.capture(data, self.mode_step, {1,3,5,6,7}, proof.ACTIVE)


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
        check(int(pp[1]) > 10000 and int(tg[1]) > 1000000, "phase duration")
        limit = min(int(pp[1]), int(tg[1]))
        check(0 < int(cost[1]) < limit, ("clock overhead ns", i, int(cost[1]), limit))
    return int(cost[1]), limit, [int(x) for x in (pp[1:] + refill[1:] + gap[1:] + tg[1:])]


def boundary_tests():
    def sample(pp, tg, cost):
        return (f"ROWPROCESS pp {pp} 0 0 0 0\nROWPROCESS refill 0 0 0 0 0\n"
                f"ROWPROCESS gap 1 0 0 0 0\nROWPROCESS tg {tg} 0 0 0 0\n"
                f"ROWPROCESS read_ns {cost}\n").encode()
    first = sample(12862605, 33413430, 14277)
    check(clock_check(first + sample(180807, 30653486, 180806), 2)[:2] == (180806, 180807),
          "clock just under")
    for bad in (sample(180807, 30653486, 253789), sample(180807, 30653486, 180807),
                sample(30653486, 1808070, 1808070), sample(10, 10, 0), first[:-1], b""):
        try:
            clock_check(first + bad, 2)
        except RuntimeError:
            continue
        raise RuntimeError("clock negative")


def supervised(run):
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
            cost, limit, details = clock_check(data, turns)
            print("clock gate", task, mode, turns, cost, limit, *details, flush=True)

        result = run(overlay, stage=lambda m: policy, blocks=observed, mode=mode, **kwargs)
        check(turns == 2, "both request clocks")
        return result
    return worker


def main():
    boundary_tests()
    cases = []
    for task, order in ORDER:
        check(task in control.proof.base.BASE and sorted(order) == sorted(A), "arm order")
        cases.extend((task, m) for m in order)
    check(len(cases) == 64 and all(cases.count((t, m)) == 4
          for t in ("summary", "ja") for m in A), "paired order")
    for m in A:
        places = [p.index(m) for p in PAIRS]
        check(len(set(places)) == 4 and sum(places) == 14, "distinct balanced positions")
    check(all(abs(p.index(0) - p.index(1)) == abs(p.index(-2) - p.index(-1)) == 1
              for p in PAIRS), "adjacent paired controls")
    proof.guard(full=True)
    guard()
    live.main(lambda run: control.proof.base.series(supervised(run), cases, False, policy=Group))
    guard()
    proof.guard(full=True)
    print("TG step service complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG step service")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(39600)
        main()
        signal.alarm(0)
