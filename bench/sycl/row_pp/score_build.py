"""Vary only paired prompt attention. Keep the TG implementation and placement unchanged."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
import score_layout
import pp_link
from dual_unit import ROOT, LOCK, BASE, check

QSA = pp_link.QSA
FILES = pp_link.FILES + tuple(
    str(p.relative_to(ROOT))
    for p in (
        Path(__file__).resolve(),
        Path(score_layout.__file__),
        *(HERE / f for f in ("score_launch.inc",)),
    )
)


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    source = unit.sources()[QSA]
    check((BASE / QSA.name).read_text() == source, "paired score source")
    return score_layout.render(source)


def identity(work, revision, products):
    unit.identity(work, revision, products, FILES)
    check(validate() == (work / QSA.name).read_text(), "score trial source")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pp_link.relink(validate, "strata-row-score-")
