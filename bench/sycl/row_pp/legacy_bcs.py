"""Recover and check the exact retired-source candidate before its last paired replay."""
import ast
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"row_int"))
from run import ROOT, check, git
import capture

BUILD = "4ee4f7986a97a659bc4e5311e46658146e28fef3"
RECEIPT = "648767b9526697d8f4702d41dd5e90d9ee431135"
USER = "bench/sycl/row_service.py"
SOURCE = ("bench/sycl/row_int", "include/strata/sycl", "tools/sycl/qwen4_row_pack.py")
PP = ("build.py", "bcs_build.py", "bridge.inc", "spans.hpp")


def receipt():
    tree = ast.parse(git(ROOT,"show",RECEIPT+":"+USER))
    keys = {"BCS_REV","ARENA_REV","BRIDGE_REV","ARENA_PRODUCTS","BCS_PRODUCTS"}
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in keys}


def main(revision):
    check(sys.flags.isolated and sys.dont_write_bytecode, "isolated recovery")
    check(git(ROOT,"show",revision+":"+str(Path(__file__).resolve().relative_to(ROOT)))==
          Path(__file__).read_bytes(),"controller")
    saved=receipt()
    check(saved["BCS_REV"]==BUILD,"original build")
    for old,new in ((saved["ARENA_REV"],BUILD),(saved["BRIDGE_REV"],BUILD),
                    (BUILD,RECEIPT),(RECEIPT,revision)):
        git(ROOT,"merge-base","--is-ancestor",old,new)
    git(ROOT,"diff","--exit-code",saved["ARENA_REV"],BUILD,"--",*SOURCE)
    git(ROOT,"diff","--exit-code",saved["BRIDGE_REV"],BUILD,"--",
        *("bench/sycl/row_pp/"+n for n in PP if n!="bcs_build.py"))
    # Capture, runtime and input validation helpers are shared with the
    # current guard. Never transplant a new renderer into the old build.
    git(ROOT,"diff","--exit-code",BUILD,revision,"--",
        *("bench/sycl/row_int/"+n+".py" for n in ("capture","run","pv_heads","observe","prefill_overlap")))
    roots=(*SOURCE,*("bench/sycl/row_pp/"+n for n in PP))
    entries=git(ROOT,"ls-tree","-r","-l",BUILD,"--",*roots).decode().splitlines()
    check(0<len(entries)<=96 and sum(int(e.split()[3]) for e in entries)<1<<20,"source budget")
    base=Path(os.environ["STRATA_ROW_OBSERVER"]).resolve(strict=True)
    bcs=Path(os.environ["STRATA_ROW_LEGACY"]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="strata-recover-bcs-") as tmp:
        # Only the old renderers read from here. Keep capture.HERE at the
        # original absolute include root and run in a separate interpreter.
        root=Path(tmp)
        for e in entries:
            meta,path=e.split("\t")
            rel=Path(path)
            check(meta.startswith("100") and not rel.is_absolute() and ".." not in rel.parts,path)
            src=git(ROOT,"show",BUILD+":"+path)
            check(len(src)==int(meta.split()[3]),path)
            if rel.name in ("engine.py","decode_groups.py","sweep.cpp") or rel.name in PP:
                out=root/rel
                out.parent.mkdir(exist_ok=True,parents=True)
                out.write_bytes(src)
                check(out.read_bytes()==src,path)
        sycl=root/"bench/sycl"
        sys.path[:0]=[str(sycl/"row_int"),str(sycl),str(HERE.parent)]
        import engine, decode_groups
        from row_pp import bcs_build
        check(all(Path(m.__file__).is_relative_to(sycl) for m in
                  (engine,decode_groups,bcs_build,bcs_build.bridge)), "historical imports")
        check(capture.HERE==HERE.parent/"row_int","capture path")
        check(engine.manifest(base)==saved["ARENA_PRODUCTS"] and
              engine.manifest(bcs)==saved["BCS_PRODUCTS"],"old outputs")
        sources=engine.sources()
        for path,text in sources.items():
            check((base/path.name).read_text()==text,path)
        check((bcs/"sweep.cpp").read_text()==bcs_build.render(),"original PP")
    print("recovered",BUILD,len(entries),len(sources),"BCS2",saved["BCS_PRODUCTS"]["strata"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
