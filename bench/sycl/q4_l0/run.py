"""Check both launch paths against a single OpenCL C module."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOME = Path.home()
LOCK = HOME/".local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
IC = "/opt/intel/oneapi/compiler/2026.2"


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, timeout=30)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard():
    rev = git(ROOT, "rev-parse", "HEAD").decode().strip()
    check(sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:] in ([rev],[rev,"route"],[rev,"group"]), "revision")
    paths = git(ROOT,"ls-files",str(HERE.relative_to(ROOT))).decode().splitlines()
    check({ROOT/p for p in paths}==set(HERE.iterdir()),"unexpected input")
    for path in paths:
        check(git(ROOT,"show",f"{rev}:{path}")== (ROOT/path).read_bytes(),path)
    for line in (HERE/"toolchain.sha256").read_text().splitlines():
        sha, path = line.split()
        check(digest(Path(path))==sha,path)
    check(Path(sys.executable).samefile("/usr/bin/python3"),"Python")
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = p.read_text().strip()
        except OSError:
            continue
        check(name not in ("strata","q4_context_gate","q4_dflash2_pari","component","q4_submit"),name)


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
        print(r.stdout[-3500:], flush=True)
        raise RuntimeError((cmd[0],r.returncode))
    return r.stdout


def main():
    guard()
    tmp=Path(tempfile.mkdtemp(prefix="strata-q4-submit-"))
    print(sys.argv[1],tmp,flush=True)
    environment=env()
    target=tmp/"q4_submit"
    route=sys.argv[2:]==["route"]
    group=sys.argv[2:]==["group"]
    if group:
        command([IC+"/bin/icpx","-O3","-std=c++20","-fsycl","-fsycl-targets=spir64_gen",
                 "-Xsycl-target-backend=spir64_gen","-device bmg-g21","-march=znver3",
                 HERE/"group.cpp","-o",target],tmp,environment,240)
        products=(target,)
    else:
        bc=tmp/"activation.bc"
        module=tmp/"activation.spv"
        command([IC+"/bin/compiler/clang-23","-target","spir64","-x","cl","-cl-std=CL2.0",
                 "-O2","-emit-llvm","-c",HERE/("route.cl" if route else "activation.cl"),"-o",bc],tmp,environment,60)
        command([IC+"/bin/compiler/llvm-spirv",bc,"-o",module],tmp,environment,60)
        command([IC+"/bin/icpx","-O3","-std=c++20","-fsycl","-march=znver3",HERE/("route.cpp" if route else "submit.cpp"),
                 "-lze_loader","-o",target],tmp,environment,180)
        products=(target,bc,module)
    def identity():
        return [(p.name,p.stat().st_size,digest(p)) for p in products]
    stamp=identity()
    print("build",stamp,flush=True)
    def verify():
        guard()
        check(stamp==identity(),"fixture changed")
    for order in (-1,0,1):
        verify()
        child=environment.copy()
        if order<0:
            child.update(ZE_ENABLE_VALIDATION_LAYER="1",ZE_ENABLE_PARAMETER_VALIDATION="1")
        else:
            del child["UR_ENABLE_LAYERS"]
        start=int(time.time())
        print("start",order,start,flush=True)
        log=command([target,str(order)] if group else [target,module,str(order)],tmp,child,90)
        journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        print(log[:20000],flush=True)
        check("B570" in log and log.endswith("PASS\n") and not re.search("UR_RESULT_ERROR|exception|device lost",log,re.I),order)
        check(log.count("\ntime ")==(0 if order<0 else (36 if route else 48)), "batch count")
        if group:
            check(log.count("bounds PASS")==int(order<0),"bounds checks")
            check(log.count("\ngroup PASS ")==(32 if order<0 else 12),"group checks")
        elif route:
            check(log.count("\nroute PASS ")==3,"route checks")
        else:
            check(log.count("\ndevice_ns ")==(15 if order<0 else 0),"device samples")
        check(not re.search("error|invalid|warning",log,re.I),"runtime diagnostics")
    verify()
    shutil.rmtree(tmp)
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
