"""Build only the private physical-fill generator. Public GEN guards stay in force."""
import fcntl
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import dual_unit as unit
from dual_unit import ROOT, LOCK, BASE, CORE, check

GEN=CORE.parent/"program/generate.cpp"
FILES=tuple(str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(),Path(unit.__file__)))


def validate():
    unit.validate(FILES)
    source=unit.sources()[GEN]
    check((BASE/GEN.name).read_text()==source and "STRATA_Q4_CONTEXT_GATE" in source,
          "dual physical gate")
    return source


def identity(work,revision,products):
    unit.identity(work,revision,products,FILES)
    check(validate()==(work/GEN.name).read_text(),"physical source")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        unit.relink(GEN,validate,"strata-row-extent-",options=("-DSTRATA_Q4_CONTEXT_GATE=1",),
                    binary="q4_context_gate")
