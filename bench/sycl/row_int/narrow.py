"""Generate isolated AVX2 constant reduction width variants of the current decode projection."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pair import MODEL, READY
from run import HERE, ROOT, LOCK, IC, check, command, digest, env, guard

HEADERS=ROOT/"include/strata/sycl"


def variant(mode):
    code=(HEADERS/"qwen4_row_decode.hpp").read_text()
    code=code.replace("qwen4_row::decode",f"qwen4_row::arm{mode}")
    if not mode:
        return code
    def change(old,new):
        nonlocal code
        check(code.count(old)==1,old)
        code=code.replace(old,new)
    change("int rows=1>","int rows=1,int width=0>")
    change("void project(int k,", "void project(int runtime_k,")
    change("    alignas(64) int packed", """    const int k=width ? width : runtime_k;
    alignas(64) int packed""")
    for k,bit in ((2048,1),(512,2)):
        if not mode&bit: continue
        for rows,anchor,call in (
            (1,"    (bits==6?project<true,true>:","(k,n,lo,hi,meta,a,out)"),
            (2,"        auto fn = p.bits==6 ? project<true,true,2>",None)):
            fn=f"project<true,true,{rows},{k}>:project<false,true,{rows},{k}>"
            if rows==1:
                change(anchor,f"    if(k=={k}) return (bits==6?{fn}){call};\n"+anchor)
            else:
                change(anchor,f"        if(p.k=={k}) (p.bits==6?{fn})(p.k,p.n,p.low,p.high,p.tags,a,w.dot);\n        else {{\n"+anchor)
                # Close only the newly added fallback block.
                close="        fn(p.k,p.n,p.low,p.high,p.tags,a,w.dot);"
                change(close,close+"\n        }")
    return code


def main():
    guard(overlay=True)
    def stamps():
        return {p.name:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for p in MODEL.iterdir() for s in [p.stat()]}
    baseline=stamps()
    check(digest(MODEL/"ready.json")==READY,"overlay")
    for name,h in json.loads((MODEL/"ready.json").read_bytes())["files"].items():
        check(digest(MODEL/name)==h,name)
    work=Path(tempfile.mkdtemp(prefix="strata-narrow-"))
    print(work,flush=True)
    for i in range(4):
        (work/f"arm{i}.hpp").write_text(variant(i))
    target=work/"component"
    environment=env()
    def verify():
        guard(overlay=True)
        check(stamps()==baseline,"overlay changed")
        for i in range(4):
            check((work/f"arm{i}.hpp").read_text()==variant(i),"render")
    verify()
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-pthread","-I",work,"-I",HEADERS,
             HERE/"narrow.cpp","-o",target],work,environment,120)

    def identity():
        return {p.name:(p.stat().st_size,digest(p)) for p in sorted(work.iterdir())}
    record=identity()
    print(record,flush=True)
    check(set(record)=={"component",*(f"arm{i}.hpp" for i in range(4))},"products")
    for order in (0,1):
        verify()
        check(identity()==record,"build")
        log=command([target,MODEL,str(order)],work,environment,240)
        print(log,flush=True)
        lines=iter(log.splitlines())
        for layer in (5,39):
            for rows in (1,):
                for workers in (1,5):
                    fields=next(lines).split()
                    check(fields[:4]==["us",str(layer),str(rows),str(workers)] and
                          len(fields)==28 and all(0<float(v)<1e6 for v in fields[4:]),"sample")
        check(list(lines)==["PASS"],"receipt")
    verify()
    check(identity()==record,"retire")
    for name in record:
        (work/name).unlink()
    work.rmdir()
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
