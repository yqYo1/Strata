"""Build isolated projection checks from pinned row arithmetic sources and verify every run."""
import fcntl
import hashlib
from pathlib import Path
import re
import os
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOME = Path.home()
LOCK = HOME/".local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
PACKET = Path(os.environ.get("STRATA_ROW_PACKET","")).resolve()
GENERATOR = "e051a4bbeb4ae583d4f5b2240d4f3a3fc40704c1"
IC = "/opt/intel/oneapi/compiler/2026.2"


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, timeout=30)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard(*, overlay=False):
    rev = git(ROOT, "rev-parse", "HEAD").decode().strip()
    check(sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:]==[rev], "revision")
    paths = git(ROOT,"ls-files",str(HERE.relative_to(ROOT))).decode().splitlines()
    check({ROOT/p for p in paths}==set(HERE.iterdir()),"unexpected input")
    paths.extend("include/strata/sycl/qwen4_row_"+name+".hpp" for name in ("layout","handoff","decode","device","prefill"))
    for path in paths:
        check(git(ROOT,"show",f"{rev}:{path}")== (ROOT/path).read_bytes(),path)
    check(rev==git(ROOT,"rev-parse","@{u}").decode().strip(), "unpublished source")
    if overlay:
        path = "tools/sycl/qwen4_row_pack.py"
        check(git(ROOT,"show",f"{rev}:{path}")== (ROOT/path).read_bytes(),path)
    else:
        check(PACKET.stat().st_size == 19284736 and digest(PACKET) ==
              "4f18b64f26e6c0db3ddc10ba08f5091c984470cc0a6f493319c8330c1ee62e95", "packet")
        git(ROOT,"merge-base","--is-ancestor",GENERATOR,rev)
        # The packet is generated at GENERATOR, never by the current quality driver.
        check(git(ROOT,"rev-parse",GENERATOR+":bench/sycl/unbound_quant",
                  GENERATOR+":tools/gguf_reader.py").splitlines() ==
              [b"1c5276d751add2a968fca0f0e5e9cafc81cfa272",
               b"af0153a359d209a967f925b56414b9836e409136"], "packet generator")
    for line in (HERE/"tools.sha256").read_text().splitlines():
        sha, path = line.split()
        check(digest(Path(path))==sha,path)
    check(Path(sys.executable).samefile("/usr/bin/python3"),"Python")
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = p.read_text().strip()
        except OSError:
            continue
        check(name not in ("strata","q4_context_gate","q4_dflash2_pari","component"),name)


def env():
    base = dict(HOME=str(HOME),PATH="/usr/bin:/bin",LANG="C.UTF-8",LC_ALL="C.UTF-8")
    data = subprocess.check_output(["/bin/bash","-c",
        "source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null && env -0"],env=base)
    result = dict(pair.split("=",1) for pair in data.decode().split("\0") if pair)
    result.update(ONEAPI_DEVICE_SELECTOR="level_zero:gpu",UR_ADAPTERS_FORCE_LOAD=IC+"/lib/libur_adapter_level_zero_v2.so.0",
        UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",NEOReadDebugKeys="1",EnableDirectSubmission="0",
        STRATA_SYCL_PREFILL_SAME_QUEUE="1",STRATA_SYCL_VERIFY_NATIVE_CAPTURE="0",SYCL_CACHE_PERSISTENT="0",
        ZES_ENABLE_SYSMAN="0",STRATA_COPY_ENGINE="0",STRATA_ESIMD_LV="2",STRATA_PREFILL_MMQ="0",
        UR_LOG_LEVEL_ZERO="level:warning;flush:warning;output:stderr",
        UR_ENABLE_LAYERS="UR_LAYER_PARAMETER_VALIDATION",UR_LOG_VALIDATION="level:warning;flush:warning;output:stderr")
    return result


def command(cmd, cwd, environment, seconds):
    r=subprocess.run(cmd, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     timeout=seconds, text=True)
    check(len(r.stdout)<32<<20,"output limit")
    if r.returncode:
        print(r.stdout[:16000], flush=True)
        raise RuntimeError((cmd[0],r.returncode))
    return r.stdout


def main():
    guard()
    tmp = Path(tempfile.mkdtemp(prefix="strata-row-int-"))
    print(sys.argv[1],tmp,flush=True)
    environment=env()
    common=[IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise","-ffp-contract=off"]
    obj=tmp/"decode.o"
    target=tmp/"component"
    command(common+["-c",HERE/"decode.cpp","-o",obj],tmp,environment,120)
    cpu = os.environ.get("STRATA_ROW_CPU") == "1"
    if cpu:
        command(common+["-pthread",HERE/"stream.cpp",obj,"-o",target],tmp,environment,120)
    else:
        command(common+["-fsycl","-fsycl-targets=spir64_gen","-fsycl-device-code-split=per_kernel",
                    "-Xsycl-target-backend=spir64_gen","-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
                    HERE/"prefill.cpp",obj,"-o",target],tmp,environment,240)
    record={p.name:(p.stat().st_size,digest(p)) for p in (obj,target)}
    print("build",record,flush=True)
    def verify():
        guard()
        check({p.name:(p.stat().st_size,digest(p)) for p in tmp.iterdir()}==record,"identity")
    if cpu:
        for reverse in (0,1):
            verify()
            log=command([target,PACKET,str(reverse)],tmp,environment,180)
            print("order",reverse,flush=True)
            print(log,flush=True)
            lines=iter(log.splitlines())
            for layer in (0,5):
                for part in (0,1,2):
                    for threads in (1,6):
                        values=next(lines).split()
                        check(values[:4] == ["us",str(layer),str(part),str(threads)]
                              and len(values)==12 and all(0<float(v)<1.e6 for v in values[4:]),"samples")
            check(list(lines)==["PASS"],"cpu end")
    previous = None
    for phase,order in (() if cpu else ((0,-1),(1,-1),(1,2),(1,0),(1,1))):
        verify()
        start=int(time.time())
        print("start",phase,order,start,flush=True)
        child=environment.copy()
        if order in (0,1):
            child.pop("UR_ENABLE_LAYERS")
        try:
            log=command([target,str(order),str(phase),PACKET],tmp,child,240)
        finally:
            journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
            check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        print(log[:20000],flush=True)
        lines=iter(log.splitlines())
        check("B570" in next(lines), "device")
        if order>=0:
            for down in (4,6):
                for k,bits in ((2048,4),(2048,4),(512,down)):
                    if order!=2:
                        for rows in (1,2,4):
                            for mode in (0,1,1,0)*2:
                                prefix,value=next(lines).rsplit(" ",1)
                                reuse=4 if mode^order else 1
                                check(prefix==f"batch {rows} {k} {bits} {reuse}" and 0<float(value)<1e6,"sample")
                    check(next(lines)==f"checked {k} {bits} {33554432//k}","batch")
            check(list(lines)==["PASS"],"batch end")
            continue
        for k in (2048,512)*2:
            for bits in (4,6):
                check(next(lines)==f"checked {k} {bits} {33554432//k}","coverage")
        results = []
        for i,down in enumerate((4,6,4,6)):
            for k,bits in ((2048,4),(2048,4),(512,down)):
                check(next(lines)==f"checked {k} {bits} {33554432//k}","routed coverage")
            if i >= 2:
                report = next(lines)
                check(report.startswith("handoff ") and len(report.split()) == 8, "handoff")
                results.append(report)
        check(previous is None or results == previous,"phase mismatch")
        previous = results
        check(list(lines)==["PASS"],"end")
    verify()
    for p in (obj,target):
        p.unlink()
    tmp.rmdir()
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
