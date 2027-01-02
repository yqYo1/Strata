"""Two-turn paired serial service with unchanged draft and placement."""

from pathlib import Path
import sys

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import gap_proof as proof
from gap_proof import LOCK, ROOT, check, control, unit, live, work

# Williams balance for old, inactive, counted control and rest.
# New inference process for each position. Reuse its own cache once.
A = (proof.OLD, *proof.MODES)
LATIN = tuple(tuple(A[(k+i)%4] for i in (0,1,3,2)) for k in range(4))
ORDER = tuple((t, LATIN[i if t == "summary" else 3-i])
              for i in range(4)
              for t in (("summary","ja") if i%2 == 0 else ("ja","summary")))


def guard():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard()


class Pause(control.Replay):
    protocol = sys.modules[__name__]

    def __init__(self, mode, task, audit, reference):
        # Keep previous prompt replay and automatic FIFO fixed.
        super().__init__(0, task, audit, reference)
        self.pause = mode
        check(not audit and mode in A, "serial rest trial")

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == self.protocol.work() / "strata" and child["STRATA_ROW_REPORT"] == "1" and
              child["STRATA_ROW_WORDS"] == "2" and "STRATA_ROW_EMPTY" not in child and
              "STRATA_ROW_SHORT" not in child and child["STRATA_ROW_SKIP_Q8"] == "1" and child["STRATA_SH_STREAM"] == "0" and
              not any(k.startswith((proof.OPTION, "STRATA_QFUSE", "STRATA_VERIFY_QDEDUP", "STRATA_SYCL_QSA_CHUNK_DOWN",
                                    "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED",
                                    "STRATA_FOLLOW", "STRATA_DIAG_POOL", "STRATA_POOL_SPIN_US")) for k in child), "activation graph settings")
        check(self.protocol.work() == (control.work() if self.pause == proof.OLD else work()),
              "worker selection")
        check(args[args.index("--prompt-cache")+1] == "2", "cache retention")
        if self.pause >= 0:
            child[proof.OPTION] = str(self.pause)

    def evidence(self, data):
        super().evidence(data)
        n = control.proof.base.BASE[self.task][0]
        proof.gaps(data, self.pause, [n, n], cover=True)
