"""Balanced model comparison of split attention graphs and exact decode arithmetic."""

import fcntl
import os
from pathlib import Path
import signal
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import verify_proof as proof
from verify_proof import LOCK, ROOT, check, control, unit, live, work

# Position -1 is the original shared dispatch in the same new executable.
# All tasks run identical settings at each position.
A = (-1, 0, 1, 2, 9)
B = (9, 1, -1, 0, 2)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard()


class Attention(control.Replay):
    protocol = sys.modules[__name__]

    def __init__(self, mode, task, audit, reference):
        # Keep previous prompt replay and automatic FIFO fixed.
        super().__init__(0, task, audit, reference)
        self.attention = mode
        check(not audit and mode in A, "clean graph trial")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == work() / "strata" and
              not any(k.startswith((proof.OPTION, "STRATA_SYCL_QSA_CHUNK_DOWN",
                                    "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED",
                                    "STRATA_FOLLOW")) for k in child), "attention graph settings")
        if self.attention >= 0:
            child[proof.OPTION] = str(self.attention)

    def evidence(self, data):
        super().evidence(data)
        # Width 3 is used both by prompt verification and by TG. The
        # remaining long widths continue to use the linked generator.
        proof.capture(data, self.attention, {3, 5, 6, 7, 8}, {1, 2, 3, 4})


def main():
    cases = []
    for task, order in ORDER:
        check(task in control.proof.base.BASE and sorted(order) == list(A), "arm order")
        cases.extend((task, m) for m in order)
    check(len(cases) == 40, "timing blocks")
    proof.guard(full=True)
    guard()
    live.main(lambda run: control.proof.base.series(run, cases, False, policy=Attention))
    guard()
    proof.guard(full=True)
    print("TG attention service complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG attention service comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(21800)
        main()
        signal.alarm(0)
