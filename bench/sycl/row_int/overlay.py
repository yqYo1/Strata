"""Assemble and check one immutable Unbound expert export under the measurement lock."""
import fcntl
import json
import re
import subprocess
import time
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, IC, LOCK, ROOT, check, command, digest, env, git, guard

SOURCE = "17c6ec605a7bebe1b1275d23c89cce317780d645"
MANIFEST = "87d0ae32fbfcbb02bd07a8e18f0da4d514465b6a3ee68a6814455f1807fc128e"


BANKS = [
    "61ee4804834b558b6eac65b7b0bbcca9e9d7dfa3226223794890d005e78a8eea",
    "5500c4c4239b16807f306be1ce2cb00fee6fe0fe8184f38f44aac5ff9434878c",
    "80133254a6c4f8d96e468f54abfbc2dc967a50aac724869054a1b441e9292d5a"
]


def main():
    panel = os.environ.get("STRATA_ROW_PANEL")=="1"
    live = os.environ.get("STRATA_ROW_PANEL")=="live"
    stem = "live" if live else "panel" if panel else "overlay"
    banks = Path(os.environ.get("STRATA_ROW_BANKS",".")).resolve()
    oracle = {}
    def check_banks():
        if live:
            for layer,sha in zip((0,5,39),BANKS,strict=True):
                check(digest(banks/f"layer{layer}")==sha,layer)
            for path,sha in oracle.items():
                check(digest(path)==sha,"CPU reference")
    check_banks()
    guard(overlay=True)
    git(ROOT,"merge-base","--is-ancestor",SOURCE,sys.argv[1])
    source = Path(os.environ["STRATA_ROW_EXPORT"]).resolve()
    check(digest(source/"manifest.json")==MANIFEST, "export identity")
    environment = env()
    if "STRATA_ROW_OVERLAY" in os.environ:
        out = Path(os.environ["STRATA_ROW_OVERLAY"]).resolve()
        check(digest(out/"ready.json")==os.environ["STRATA_ROW_READY"],"prior overlay")
    else:
        log = command([sys.executable, "-IB", ROOT/"tools/sycl/qwen4_row_pack.py",
                       source, MANIFEST, SOURCE], ROOT, environment, 1800)
        print(log, flush=True)
        out = Path(log.splitlines()[0].removeprefix("output "))
    check(out.parent==source.parent and out.name.startswith("row-mmap-"), "overlay location")
    receipt = (out/"ready.json").read_bytes()
    record = json.loads(receipt)
    check(record["source"]==MANIFEST and record["revision"]==SOURCE, "conversion")
    check(set(record["files"])=={"experts.bin","row-signs.bin","native_experts.txt"}, "payload")
    # Check content before launch and compare identity and timestamps after.
    def stamps():
        return {p.name: (s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for p in out.iterdir() for s in (p.stat(),)}
    before = stamps()
    for name, sha in record["files"].items():
        check(digest(out/name)==sha, name)
    check((out/"ready.json").read_bytes()==receipt, "receipt")
    guard(overlay=True)
    tmp = Path(tempfile.mkdtemp(prefix="strata-row-overlay-"))
    print("build directory",tmp,flush=True)
    target = tmp/"component"
    obj = tmp/"host.o"
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-c",HERE/(stem+".cpp"),"-o",obj],tmp,environment,180)
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-fsycl","-fsycl-targets=spir64_gen","-fsycl-device-code-split=per_kernel",
             "-Xsycl-target-backend=spir64_gen","-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
             HERE/(stem+"_gpu.cpp"),obj,"-o",target],tmp,environment,240)
    def identity():
        return [(p.stat().st_size,digest(p)) for p in (obj,target)]
    binary = identity()
    print("component", *binary, flush=True)
    def verify():
        guard(overlay=True)
        check_banks()
        check(identity()==binary and stamps()==before,"source or artifact changed")
    for order in (-1,2,0,1):
        verify()
        print("order",order,flush=True)
        child=environment.copy()
        if order in (0,1):
            child.pop("UR_ENABLE_LAYERS")
        start=int(time.time())
        try:
            args=[target,out,str(order)]
            if live:
                args.extend([banks,tmp])
            log=command(args,tmp,child,900 if live else 300)
        finally:
            journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
            check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        if live:
            lines=iter(log.splitlines())
            for layer in (0,5,39):
                row=next(lines).split()
                check(row[:3]==["layer",str(layer),"groups"] and row[4]=="padded"
                      and 16<=int(row[3])<=512 and 262144<=int(row[5])<=272000
                      and len(row)==(6 if order<0 else 18)
                      and all(0<float(v)<1.e7 for v in row[6:]), "live samples")
                if order<0:
                    path=tmp/f"oracle{layer}"
                    check(path.stat().st_size==32768*2048*4,"CPU oracle")
                    oracle[path]=digest(path)
                    print("oracle",layer,oracle[path],flush=True)
            check(list(lines)==["PASS"],"live coverage")
        elif panel:
            lines=iter(log.splitlines())
            if order>=0:
                for layer in (0,5):
                    for shape in (32,512):
                        row=next(lines).split()
                        check(row[:3]==["us",str(layer),str(shape)] and len(row)==19
                              and all(0<float(v)<1.e6 for v in row[3:]),"panel samples")
            check(list(lines)==["PASS"],"panel coverage")
        elif order>=0:
            lines=iter(log.splitlines())
            for layer in (0,5):
                for groups,hits in ((8,36),(8,64),(64,64),(8,8)):
                    row=next(lines).split()
                    check(row[:4]==["us",str(layer),str(groups),str(hits)] and len(row)==12
                          and all(0<float(v)<1.e6 for v in row[4:]),"samples")
            check(list(lines)==["PASS"],"end")
        else:
            check(log.strip()=="PASS 10240 records 80 jobs 655360 outputs 163840 scalar 10 rejects 45 plans 1548 hits","coverage")
        print(log,flush=True)
        verify()
    for path in oracle:
        path.unlink()
    obj.unlink()
    target.unlink()
    tmp.rmdir()
    print("closed",flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
