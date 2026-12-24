"""Isolated PP experiment for the native copy engine on B570."""
import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from row_pp import bcs_build
from row_service import BCS_REV, BRIDGE_REV, ROOT, check, git

bridge = bcs_build.bridge


def guard(rev):
    for name, ref in (("bcs_spans.py", rev), ("bcs_build.py", BCS_REV),
                      ("spans.hpp", BRIDGE_REV), ("bridge.inc", BRIDGE_REV)):
        path = HERE / name
        check(git(ROOT, "show", ref + ":" + str(path.relative_to(ROOT))) == path.read_bytes(), name)


def planner():
    # Private to sweep.cpp. Keep the original header and the SYCL limit intact.
    text = (HERE / "spans.hpp").read_text()
    limit = "static constexpr int limit = 19;"
    check(text.count(limit) == 1 and text.startswith("#pragma once\n"), "planner")
    return (text.removeprefix("#pragma once\n").replace(limit, "static constexpr int limit = 32;")
            .replace("largest 18 gaps for a maximum of 19", "largest 31 gaps for a maximum of 32"))


def render():
    text = bcs_build.render()
    include = '#include "spans.hpp"'
    gate = "valid=valid && runs<=19 &&"
    entry = 'if (const char* bcs=std::getenv("STRATA_ROW_PP_BCS")) {'
    check(all(text.count(s) == 1 for s in (include, gate, entry)), "BCS span anchors")
    # Never pass longer lists to the fallback SYCL copy loop.
    return (text.replace(include, planner())
            .replace(gate, "valid=valid && runs<=PrefillSpans::limit &&")
            .replace(entry, '''const char* bcs=std::getenv("STRATA_ROW_PP_BCS");
        if (!bcs || bcs[0]!='2' || bcs[1])
            throw std::runtime_error("extended spans require PP BCS overlap");
        {'''))


def inputs():
    guard(sys.argv[1])
    bcs_build.bridge_inputs()
    for ref in ("HEAD", "@{u}"):
        check(git(ROOT, "rev-parse", ref).decode().strip() == sys.argv[1], ref)
    path = HERE / "build.py"
    check(git(ROOT, "show", BRIDGE_REV + ":" + str(path.relative_to(ROOT))) == path.read_bytes(), path)


if __name__ == "__main__":
    bridge.inputs = inputs
    bridge.render = render
    with bridge.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bridge.build()
