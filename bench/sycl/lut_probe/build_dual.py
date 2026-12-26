"""Build every changed G25 unit, including the physical direct-span PP sweep."""
import fcntl
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import run_mixed as packed
from run import ROOT, LOCK, check, git
import engine
from row_pp import bcs_build

# Also read these from the build revision before reusing a compiled engine.
RECIPE = (
    "bench/sycl/lut_probe/build_dual.py", "bench/sycl/lut_probe/run_mixed.py",
    "bench/sycl/row_context.py", "bench/sycl/row_service.py",
    "bench/sycl/row_pp/build.py", "bench/sycl/row_pp/bcs_build.py",
    "bench/sycl/row_pp/bridge.inc", "bench/sycl/row_pp/spans.hpp",
)
BUILD_INPUTS = RECIPE + (
    "bench/sycl/row_int", "include/strata/sycl", "tools/sycl/qwen4_row_pack.py",
)


def validate():
    packed.verify()
    engine.inputs()
    check(Path(os.environ["STRATA_ROW_OVERLAY"]).resolve(strict=True)==packed.ORIGINAL,
          "reference overlay")
    for path in RECIPE:
        check(git(ROOT,"show",sys.argv[1]+":"+path)==(ROOT/path).read_bytes(),path)
    rendered=engine.sources()
    generator=rendered[engine.CORE.parent/"program/generate.cpp"]
    for marker in ("groups.init(", "row_owners.publish(slot,i)", "ROWPUBLISHED ", "ROWREFILL ",
                   'c.backend="sycl-row"', "files.push_back({std::string(\"row \")+name",
                   "if (!row_engine::active() && srcp == nullptr)"):
        check(generator.count(marker)==1,marker)
    sweep=bcs_build.render()
    for marker in ('#include "bridge.inc"', "s.upload_mode=*bcs-'0'",
                   "const size_t stride=format.stride(l);", "prefill_lut_grouped"):
        check(marker in sweep,marker)
    check("Layout::stride(l)" not in sweep and "Layout::offset(l)" not in sweep,"fixed row layout")


def identity(work, revision, products):
    validate()
    git(ROOT, "merge-base", "--is-ancestor", revision, sys.argv[1])
    git(ROOT, "diff", "--exit-code", revision, sys.argv[1], "--", *BUILD_INPUTS)
    for path, source in engine.sources().items():
        check((work/path.name).read_text()==source,path)
    check((work/"sweep.cpp").read_text()==bcs_build.render(),"compiled PP")
    check(products and engine.manifest(work)==products,"dual engine changed")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        engine.build(sweep_renderer=bcs_build.render, validate=validate)
