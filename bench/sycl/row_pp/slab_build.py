"""Characterize the packed PP weight copy, A8 bank and sorted expert groups."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_build as edge
from bytes_build import once, unit, LOCK, ROOT, check, pp_link, PREFILL

HEADER = HERE / "slab.inc"
FILES = edge.FILES + tuple(
    str(p.resolve().relative_to(ROOT))
    for p in (Path(__file__), HEADER, HERE / "bridge.inc", HERE / "spans.hpp")
)


def render():
    src = (unit.BASE / "sweep.cpp").read_text()
    check(
        sha256(src.encode()).hexdigest()
        == "1333c50c16891935c8e4562ce90c654d5f9737143c724eb8a63cf387e9ed1d82",
        "validated sweep",
    )
    src = once(src, "struct Sweep {", '#include "late_prefill.hpp"\nstruct Sweep {\n    SlabProbe probe;')
    src = once(
        src,
        "        if(mode==3 || planes==8)",
        "        probe.init(*this);\n        if(mode==3 || planes==8)",
    )
    at = "    if(s.check_copy && !s.cache.empty())"
    src = once(src, at, "    s.probe.check_weights(s,0);\n" + at)
    at = "x+size_t(r)*2048,s.device_signs,s.bank+r);"
    src = once(src, at, at + "\n    s.probe.tokens(s);")
    src = once(
        src,
        'throw std::runtime_error("row input");',
        """{
            std::fprintf(stderr,"ROWSLABINVALID %d %d %d %a\\n",s.layer,first+i,tok[i],double(weight[i]));
            throw std::runtime_error("row input");
        }""",
    )
    at = "    pp::accumulate<4>(q,rows,s.links,dw,y,acc);"
    src = once(
        src,
        at,
        "    s.probe.product(s,first,rows,count,dt,dw,y);\n"
        + at
        + "\n    if(s.offset==s.hits)s.probe.check_weights(s,1);",
    )
    at = "    s.q.memcpy(&bad,s.bad,4).wait_and_throw();"
    return once(src, at, at + "\n    if(s.layer==39 && s.offset==s.hits)s.probe.report(s);")


def caller():
    src = edge.caller()
    check(
        sha256(src.encode()).hexdigest()
        == "069e7fd5ab0f8b57453acc1fc53e461339f7907448f29b279a3e458ad5e2aa08",
        "exact marked caller",
    )
    # This link uses the pinned original QSA. Never let the extension
    # layouts fall through to a backend without those variants.
    at = "    strata::prefill::row_bytes::Pass row_bytes_pass(*m.cs);"
    return once(
        src,
        at,
        at
        + """
    if (row_bytes_pass.choice || row_bytes_pass.audit)
        throw std::runtime_error("slab check only supports packed attention");""",
    )


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((unit.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "pinned attention")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "independent observer")
    unit.identity(work, revision, products, FILES)
    check(
        (work / "sweep.cpp").read_text() == render()
        and (work / "late_prefill.hpp").read_text() == HEADER.read_text()
        and (work / PREFILL.name).read_text() == caller(),
        "marked PP pair",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-pp-slab-", sweep_header=HEADER.read_text, prefill_view=caller)
        validate()
