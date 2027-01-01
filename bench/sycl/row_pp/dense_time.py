"""Two-turn service policy for the serial TG projection comparison."""

from pathlib import Path
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import dense_proof as proof
from dense_proof import LOCK, ROOT, check, control, unit, live, work

# Position -1 is the original shared dispatch in the same new executable.
# All tasks run identical settings at each position.
A = (-1, 0, 8, 1, 2, 4, 3, 5, 6, 7)
B = (7, 0, 5, 2, 8, -1, 4, 6, 1, 3)
ORDER = (("summary", A), ("ja", A[::-1]), ("ja", A), ("summary", A[::-1]),
         ("ja", B), ("summary", B[::-1]), ("summary", B), ("ja", B[::-1]))


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard()


class Projection(control.Replay):
    protocol = sys.modules[__name__]

    def __init__(self, mode, task, audit, reference):
        # Keep previous prompt replay and automatic FIFO fixed.
        super().__init__(0, task, audit, reference)
        self.projection = mode
        check(not audit and mode in A, "clean graph trial")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == work() / "strata" and
              "STRATA_ROW_SKIP_Q8" in child and child["STRATA_SH_STREAM"] == "0" and
              not any(k.startswith((proof.OPTION, "STRATA_QFUSE", "STRATA_VERIFY_QDEDUP", "STRATA_SYCL_QSA_CHUNK_DOWN",
                                    "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED",
                                    "STRATA_FOLLOW")) for k in child), "activation graph settings")
        if self.projection >= 0:
            child[proof.OPTION] = str(self.projection)

    def evidence(self, data):
        super().evidence(data)
        # Width 3 is used both by prompt verification and by TG. The
        # remaining long widths continue to use the linked generator.
        proof.capture(data, self.projection, {1, 3, 5, 6, 7, 8}, {2, 3, 4})
