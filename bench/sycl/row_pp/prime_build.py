"""Start the first PP upload from validated arena spans during dense work."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, check, git


def render():
    text = bcs.render()
    # Only this new sweep accepts the test switch. Keep the staged fallback
    # unchanged, including its host prepare and its original first-mode join.
    edits = (
        ("    if(s.first_mode) {", """
    if (const auto* prime=std::getenv("STRATA_ROW_PP_PRIME")) {
        if ((*prime!='0' && *prime!='1') || prime[1] || s.first_mode)
            throw std::runtime_error("PP prime setting");
        if (*prime=='1' && s.cache[0].host) {
            if (!s.direct || s.upload_mode!=2 || s.pending.valid())
                throw std::runtime_error("PP prime ownership");
            s.first_mode=2;
        }
    }
    if(s.first_mode) {"""),
        ("            s.prepare(0);", "            if(!s.cache[0].host) s.prepare(0);"),
        ("if(host && s.upload_mode==2 && layer>0) s.pending.get();",
         "if(host && s.upload_mode==2 && (layer>0 || s.first_mode==2)) s.pending.get();"),
    )
    for old, new in edits:
        check(text.count(old)==1, old)
        text = text.replace(old, new)
    return text


def inputs():
    bcs.inputs()
    path = Path(__file__).resolve()
    check(git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(), path)
    old = bcs.bridge.service.BCS_REV
    check(git(ROOT, "show", old+":bench/sycl/row_pp/bcs_build.py")
          ==Path(bcs.__file__).read_bytes(), "original BCS recipe")


if __name__=="__main__":
    bcs.bridge.inputs = inputs
    bcs.bridge.render = render
    with bcs.bridge.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        bcs.bridge.build()
