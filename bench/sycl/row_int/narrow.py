"""Check decode group partitions under six-worker contention."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pair import MODEL, READY
from run import HERE, ROOT, LOCK, IC, check, command, digest, env, guard

HEADERS=ROOT/"include/strata/sycl"


def variant():
    # Same triple specialization as 43eb84828c, isolated from production.
    code=(HEADERS/"qwen4_row_decode.hpp").read_text()
    for old,new in (
        ("if constexpr(rows==2)", "if constexpr(rows==2 || rows==3)"),
        ("project<true,true,2> : project<false,true,2>", "project<true,true,rows> : project<false,true,rows>"),
        ("static_assert(rows == 1 || rows == 4);","static_assert(rows == 1 || rows == 3 || rows == 4);"),
    ):
        check(code.count(old)==1,old)
        code=code.replace(old,new)
    return code.replace("static_assert(rows == 1 || rows == 2 || rows == 4);",
                        "static_assert(rows >= 1 && rows <= 4);",1)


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
    (work/"group.hpp").write_text(variant())
    target=work/"component"
    environment=env()
    def verify():
        guard(overlay=True)
        check(stamps()==baseline,"overlay changed")
        check((work/"group.hpp").read_text()==variant(),"render")
    verify()
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-pthread","-I",work,"-I",HEADERS,
             HERE/"narrow.cpp","-o",target],work,environment,120)

    def identity():
        return {p.name:(p.stat().st_size,digest(p)) for p in sorted(work.iterdir())}
    record=identity()
    print(record,flush=True)
    check(set(record)=={"component","group.hpp"},"products")
    for order in (0,1):
        verify()
        check(identity()==record,"build")
        log=command([target,MODEL,str(order)],work,environment,240)
        print(log,flush=True)
        lines=iter(log.splitlines())
        for layer in (0,5):
            for rows in range(3,9):
                for workers in (6,):
                    fields=next(lines).split()
                    check(fields[:4]==["us",str(layer),str(rows),str(workers)] and
                          len(fields)==20 and all(0<float(v)<1e6 for v in fields[4:]),"sample")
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
