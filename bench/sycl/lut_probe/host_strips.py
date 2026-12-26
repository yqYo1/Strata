"""Check and time compact decode Gate/Up loop choices on the six Zen 3 cores."""
import fcntl
import os
from pathlib import Path
import statistics
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_mixed as packed
from run import ROOT, LOCK, IC, check, command, digest, env


def report(out):
    lines=out.splitlines()
    check(lines.pop(0)=="lanes -4 -3 -4 -4","lane witness")
    check(len(lines)==302 and lines[0]=="parity 192 11 112" and lines[-1]=="complete","coverage")
    check(all(line.startswith("host ") for line in lines[1:-1]),"unexpected text")
    data=[tuple(map(int,line.split()[1:])) for line in lines[1:-1]]
    arms=[(i+j)%5 for i in range(5) for j in range(5)]
    order=arms+arms[::-1]
    for cols,stream in ((80,0),(512,0),(512,1)):
        for m in (1,2):
            values=[[] for _ in range(5)]
            use=[[] for _ in range(5)]
            for s,arm in enumerate(order):
                a,b,c,d,e,n,ns,cpu=data.pop(0)
                check((a,b,c,d,e,n)==(m,cols,stream,arm,s,192*(32 if cols==80 else 6))
                      and ns>0 and cpu>0,"host case")
                values[arm].append(ns/n/1000)
                use[arm].append(cpu/ns)
            for arm,items in enumerate(values):
                med=statistics.median(items)
                medcpu=statistics.median(use[arm])
                wins=[sum(a<b for a,b in zip(items,other)) for other in values]
                print(m,cols,stream,arm,",".join("%.4f"%v for v in items),
                      "median %.4f cpu %.3f"%(med,medcpu),wins,flush=True)
    check(not data,"extra data")


def main():
    packed.verify()
    cores=range(6)
    siblings=[(Path(f"/sys/devices/system/cpu/cpu{i}/topology")/"thread_siblings_list")
              .read_text().strip() for i in cores]
    check(set(cores)<=os.sched_getaffinity(0) and len(set(siblings))==6,"six distinct cores")
    print("worker sibling sets",siblings,flush=True)
    stamps=packed.inputs()

    def validate():
        packed.verify()
        check(all(packed.stamp(p)==s for p,s in stamps.items()),"input drift")

    with tempfile.TemporaryDirectory(prefix="strata-row-host-") as tmp:
        path=Path(tmp)/"component"
        flags=[IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
               "-ffp-contract=off","-pthread","-I",ROOT/"include/strata/sycl"]
        environment=env()
        validate()
        print(command(flags+[HERE/"host_strips.cpp","-o",path],tmp,environment,120))
        record=path.stat().st_size,digest(path)
        print(sys.argv[1],record,flush=True)
        validate()
        check(record==(path.stat().st_size,digest(path)),"component changed")
        out=command([path,packed.MIXED/"experts.bin",packed.ORIGINAL/"experts.bin"],
                    tmp,environment,240)
        print(out,flush=True)
        validate()
        check(record==(path.stat().st_size,digest(path)),"component changed")
        report(out)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
