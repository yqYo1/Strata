"""Assemble and check one immutable Unbound expert export under the measurement lock."""
import fcntl
import json
import re
import shlex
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


EXTRA = [
    "51e2ca3d9694c979a34cbfa4c04d10aa1229283da75332247e44e98b9718857d",
    "5acd8c93f6e935fb568029f7b19986939d111ee4b7514805672a050de030008e",
    "701c5266aaaab1223cdb6003791061d8d6ee7d0b39ebb78f7f201e3bcd659303"
]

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
    extra = Path(os.environ["STRATA_ROW_EXTRA"]).resolve() if live else None
    routes = os.environ.get("STRATA_ROW_ROUTES")
    if routes:
        check(stem=="overlay","decode only")
        routes = Path(routes).resolve(strict=True)
    native = os.environ.get("STRATA_ROW_NATIVE")=="1"
    check(not native or routes,"native requires routes")
    oracle = {}
    legacy = {}
    if live or native:
        from capture import BUILD, PREFILL, inputs
        inputs()
        trunk = Path.home()/".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
        for f,h in [(trunk/"pack/native_experts.txt","db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8"),
                    (trunk/"trunk40.gguf","2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd")]:
            legacy[f]=f.stat()
            check(digest(f)==h,f)
    def check_banks():
        if routes:
            check(digest(routes)=="0723855e14971322041bd835d05e5892706dedec4478a59e356ba0c3f20d2ebb","decode replay")
        if live or native:
            inputs()
            for f,st in legacy.items():
                now=f.stat()
                check(now.st_ino==st.st_ino and now.st_size==st.st_size and now.st_ctime_ns==st.st_ctime_ns,f)
            if native:
                return
            for layer,sha in zip((0,5,39),BANKS,strict=True):
                check(digest(banks/f"layer{layer}")==sha,layer)
            for layer,sha in zip((10,24,31),EXTRA,strict=True):
                check(digest(extra/f"layer{layer}")==sha,layer)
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
    flags=[]
    libraries=[]
    if live or native:
        commands=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
        unit,=[s for s in commands if s.endswith(" -c "+str(PREFILL))]
        flags=[s for s in shlex.split(unit) if s.startswith(("-I","-D"))]
        flags.extend(["-qmkl=sequential","-fsycl-max-parallel-link-jobs=5","-fsycl-default-sub-group-size=32"])
        link=shlex.split(commands[-1])
        libraries=[BUILD/s for s in link[link.index("-o")+2:-2]]
        check(all(p.is_file() for p in libraries) and len(libraries)==9,"G25 libraries")
    host_flags=[]
    if native:
        unit,=[s for s in commands if " -c " in s and s.endswith("/src/kernels/cpu/pool.cpp")]
        host_flags=["-DROW_NATIVE"]+[s for s in shlex.split(unit) if s.startswith(("-I","-D"))]
        flags.append("-DROW_NATIVE")
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             *host_flags,"-ffp-contract=off","-c",HERE/(stem+".cpp"),"-o",obj],tmp,environment,180)
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",*flags,
             "-ffp-contract=off","-fsycl","-fsycl-targets=spir64_gen","-fsycl-device-code-split=per_kernel",
             "-Xsycl-target-backend=spir64_gen","-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
             HERE/(stem+"_gpu.cpp"),obj,*libraries,"-o",target],tmp,environment,900 if live or native else 240)
    def identity():
        return [(p.stat().st_size,digest(p)) for p in (obj,target)]
    binary = identity()
    print("component", *binary, flush=True)
    def verify():
        guard(overlay=True)
        check_banks()
        check(identity()==binary and stamps()==before,"source or artifact changed")
    orders = (-1,2,0,1)
    if stem=="overlay":
        if routes or os.environ.get("STRATA_ROW_PARITY")=="1":
            orders = (-1,6,7) if routes else (-1,)
        elif os.environ.get("STRATA_ROW_MIX")=="1":
            orders = (-1,5,3,4)
    for order in orders:
        verify()
        print("order",order,flush=True)
        child=environment.copy()
        if order in (0,1,3,4,6,7):
            child.pop("UR_ENABLE_LAYERS")
        start=int(time.time())
        try:
            args=[target,out,str(order)]
            if routes:
                args.append(routes)
            if live:
                args.extend([banks,tmp,trunk,extra])
            log=command(args,tmp,child,900 if live or native else 300)
        finally:
            journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
            check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        if live:
            lines=iter(log.splitlines())
            for layer in (0,5,39,10,24,31):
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
                    path=tmp/f"g25-{layer}"
                    check(path.stat().st_size==32768*2048*4,"G25 repeat")
                    oracle[path]=digest(path)
                    print("stock",layer,oracle[path],flush=True)
            check(list(lines)==["PASS"],"live coverage")
        elif routes and order>=6:
            rows=iter(log.splitlines())
            check(next(rows)=="resident 1139","GPU placement")
            if native:
                for arm in (3,2,1,0,0,1,2,3):
                    row=next(rows).split()
                    check(row[:2]==["cost",str(arm if order==6 else 3-arm)] and len(row)==4
                          and all(0<float(v)<1e7 for v in row[2:]),"process cost")
            for mode in range(4):
                row=next(rows).split()
                check(row[:2]==["concurrent",str(mode)] and len(row)==4 and
                      all(0<float(v)<300000 for v in row[2:]),"mixed timing")
            check(list(rows)==["PASS"],"concurrent coverage")
        elif routes:
            check(log.splitlines()==["replay 0 480 46","replay 1 480 46","PASS"],"decode replay coverage")
        elif panel:
            lines=iter(log.splitlines())
            if order>=0:
                for layer in (0,5):
                    for shape in (32,512):
                        row=next(lines).split()
                        check(row[:3]==["us",str(layer),str(shape)] and len(row)==19
                              and all(0<float(v)<1.e6 for v in row[3:]),"panel samples")
            check(list(lines)==["PASS"],"panel coverage")
        elif order>=3:
            lines=iter(log.splitlines())
            for batch in (1,2,8):
                for cpu in (0,1,2,4,8):
                    row=next(lines).split()
                    check(row[:3]==["mix",str(batch),str(cpu)] and len(row)==11
                          and all(0<float(v)<1.e6 for v in row[3:]),"combine samples")
            check(list(lines)==["PASS"],"combine end")
        elif order>=0:
            lines=iter(log.splitlines())
            for layer in (0,5):
                for groups,hits in ((8,36),(8,64),(64,64),(8,8)):
                    row=next(lines).split()
                    check(row[:4]==["us",str(layer),str(groups),str(hits)] and len(row)==12
                          and all(0<float(v)<1.e6 for v in row[4:]),"samples")
            check(list(lines)==["PASS"],"end")
        else:
            check(log.strip()=="PASS 10240 records 80 jobs 655360 outputs 163840 scalar 10 rejects 165 plans 2268 hits 263 mixes","coverage")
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
