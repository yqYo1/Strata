"""Two-turn service policy for the serial TG input transform comparison."""

from pathlib import Path
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import input_proof as proof
from input_proof import LOCK, ROOT, check, control, unit, live, work

# Position -1 is the original shared dispatch in the same new executable.
# All tasks run identical settings at each position.
A = (-1, 0, 1, 2, 3)
B = (2, 0, 3, -1, 1)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard()


class Transform(control.Replay):
    protocol = sys.modules[__name__]

    def __init__(self, mode, task, audit, reference):
        # Keep previous prompt replay and automatic FIFO fixed.
        super().__init__(0, task, audit, reference)
        self.transform = mode
        check(not audit and mode in A, "clean graph trial")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == work() / "strata" and child["STRATA_ROW_REPORT"] == "1" and
              child["STRATA_ROW_WORDS"] == "2" and "STRATA_ROW_EMPTY" not in child and
              "STRATA_ROW_SHORT" not in child and child["STRATA_ROW_SKIP_Q8"] == "1" and child["STRATA_SH_STREAM"] == "0" and
              not any(k.startswith((proof.OPTION, "STRATA_QFUSE", "STRATA_VERIFY_QDEDUP", "STRATA_SYCL_QSA_CHUNK_DOWN",
                                    "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED",
                                    "STRATA_FOLLOW")) for k in child), "activation graph settings")
        if self.transform >= 0:
            child[proof.OPTION] = str(self.transform)

    def evidence(self, data):
        super().evidence(data)
        # Replayed prompt uses only T=3. All eight generation widths are exercised.
        proof.capture(data, self.transform, {3}, proof.WIDTHS)
