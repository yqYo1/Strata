"""Measure the Zen 3 serial decode Down kernels with fixed six-core ownership."""
import fcntl
import os
from pathlib import Path
import statistics
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"lut_probe"))
import run_mixed as packed
from run import ROOT, LOCK, IC, check, command, digest, env, git

SOURCES=("decode_down.hpp","host_down.cpp","host_down.py")
SHAPES=[(m,mode,96 if mode==0 else 16) for mode in (0,1,2) for m in (1,2)] + [(2,2,48),(1,2,48)]


def report(out):
    lines=out.splitlines()
    check(len(lines)==2+33*len(SHAPES) and lines.pop(0)=="verified 192 385 56"
          and lines.pop()=="complete","shape count")
    order=[(i+j)%4 for i in range(4) for j in range(4)]
    failed=[]
    for rows,mode,passes in SHAPES:
        tag,m,x,loops,*control=lines.pop(0).split()
        check((tag,int(m),int(x),int(loops))==("empty",rows,mode,passes),"calibration order")
        empty=sorted(map(int,control))
        check(len(empty)==32 and min(empty)>0,"calibration samples")
        minimum=max(5_000_000,100*statistics.median(empty))
        print("empty ns",rows,mode,passes,statistics.median(empty),empty[30],"floor",minimum,flush=True)
        samples=[[] for arm in range(4)]
        for index,arm in enumerate(order+order[::-1]):
            tag,*numbers=lines.pop(0).split()
            m,x,loops,i,k,wall,cpu,*per_worker=map(int,numbers)
            check((tag,m,x,loops,i,k)==("down",rows,mode,passes,index,arm) and
                  len(per_worker)==30 and min(wall,cpu)>0, "sequence")
            workers=[per_worker[j:j+5] for j in range(0,30,5)]
            if wall<minimum:
                failed.append((rows,mode,passes,index,arm,wall,minimum))
            check(all(0<=begin<end<=wall and c>0 and r>=0 and d>=0 for begin,end,c,r,d in workers),
                  "per-thread clocks")
            starts,stops,thread,run,delay=zip(*workers)
            active=max(stops)-min(starts)
            busy=sum(stops)-sum(starts)
            barrier=6*(wall-active)
            skew=6*active-busy
            unaccounted=busy-sum(run)-sum(delay)
            # schedstat updates at scheduler ticks and switch-out. Keep a signed
            # residual. Negative values are not a measure of sleeping.
            check(barrier+skew+sum(delay)+unaccounted == 6*wall-sum(run),"accounting")
            samples[arm].append((wall/(192*passes/(6 if mode==0 else 1))/1000,
                                 cpu/wall, sum(thread)/wall, barrier/wall, skew/wall,
                                 sum(delay)/wall, unaccounted/wall))
        for arm,group in enumerate(samples):
            values=list(zip(*group))
            paired=[sum(a[0]<b[0] for a,b in zip(group,other)) for other in samples]
            print("down",rows,mode,passes,arm,",".join("%.5f"%v for v in values[0]),
                  "median"," ".join("%.5f"%statistics.median(col) for col in values),
                  "wins",paired,flush=True)
    check(not lines,"extra samples")
    check(not failed,("ineligible timing batches",failed))


def main():
    def verify():
        packed.verify()
        for name in SOURCES:
            path=HERE/name
            check(path.read_bytes()==git(ROOT,"show",sys.argv[1]+":"+str(path.relative_to(ROOT))),name)
        check(set(HERE.iterdir())=={HERE/name for name in SOURCES},"directory entries")

    verify()
    siblings=[(Path(f"/sys/devices/system/cpu/cpu{i}/topology")/"thread_siblings_list").read_text().strip()
              for i in range(7)]
    check(set(range(7))<=os.sched_getaffinity(0) and len(set(siblings[:6]))==6 and
          siblings[0]==siblings[6],"physical core set")
    print("CPU sibling lists",siblings,flush=True)
    stamps=packed.inputs()
    def validate():
        verify()
        check(all(packed.stamp(path)==stamp for path,stamp in stamps.items()),"overlay drift")

    with tempfile.TemporaryDirectory(prefix="strata-row-down-") as tmp:
        path=Path(tmp)/"component"
        environment=env()
        flags=[IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
               "-ffp-contract=off","-pthread","-I",ROOT/"include/strata/sycl"]
        validate()
        print(command(flags+[HERE/"host_down.cpp","-o",path],tmp,environment,120))
        record=path.stat().st_size,digest(path)
        print(sys.argv[1],record,flush=True)
        validate()
        check(record==(path.stat().st_size,digest(path)),"component changed")
        out=command([path,packed.MIXED/"experts.bin"],tmp,environment,360)
        validate()
        check(record==(path.stat().st_size,digest(path)),"component changed")
        report(out)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
