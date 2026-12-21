"""Isolated decode input check and six-worker component sweep."""
import fcntl
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import HERE, IC, LOCK, ROOT, check, command, digest, env, guard


def main():
    guard(overlay=True)
    work=Path(tempfile.mkdtemp(prefix="strata-rotate-"))
    print(work,flush=True)
    target=work/"component"
    environment=env()
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-pthread","-I",ROOT/"include/strata/sycl",
             HERE/"rotation.cpp","-o",target],work,environment,120)
    record=(target.stat().st_size,digest(target))
    print(record,flush=True)

    def verify():
        guard(overlay=True)
        check(list(work.iterdir())==[target] and record==(target.stat().st_size,digest(target)),"build")

    for reverse in (0,1):
        verify()
        log=command([target,str(reverse)],work,environment,120)
        print(log,flush=True)
        lines=iter(log.splitlines())
        order=list(range(5))
        if not reverse:
            order.reverse()
        for k in (2048,512):
            for mode in (order+order[::-1])*3:
                a,b,c,d=next(lines).split()
                check((a,int(b),int(c))==("ns",k,mode) and 0<float(d)<1e8,"sample")
        check(list(lines)==["PASS"],"receipt")
    verify()
    target.unlink()
    work.rmdir()


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
