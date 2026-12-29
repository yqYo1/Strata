"""Observe the actual PP memory margin when the TG graphs are already live."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
import pp_link
from dual_unit import check, ROOT, LOCK

OBSERVE = HERE / "reserve_room.inc"
FILES = tuple(dict.fromkeys(pp_link.FILES + tuple(
    str(path.resolve().relative_to(ROOT)) for path in
    (Path(__file__), OBSERVE, HERE / "spans.hpp", HERE / "bridge.inc")
)))


def render():
    src = (unit.BASE / "sweep.cpp").read_text()
    check(sha256(src.encode()).hexdigest() ==
          "1333c50c16891935c8e4562ce90c654d5f9737143c724eb8a63cf387e9ed1d82", "dual sweep")
    head, marker = "void finish(Sweep& s) {", '    std::fprintf(stderr,"ROWSWEEP mode='
    check(src.count(head) == src.count(marker) == 1 and src.index(head) < src.index(marker), "PP boundary")
    return src.replace(head, '#include "late_prefill.hpp"\n' + head).replace(
        marker, "    prefill_reserve_headroom(s);\n" + marker
    )


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((unit.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "packed QSA")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "independent admission image")
    unit.identity(work, revision, products, FILES)
    check(
        set(products) == {"late_prefill.hpp", "sweep.cpp", "sweep.o", "strata"}
        and (work / "sweep.cpp").read_text() == render()
        and (work / "late_prefill.hpp").read_bytes() == OBSERVE.read_bytes(),
        "PP observation inputs",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-room-", sweep_header=OBSERVE.read_text)
        validate()
