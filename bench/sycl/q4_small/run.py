"""Build one isolated prefill component from pinned G8 sources and verify every run."""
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
SOURCE = HOME/"ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel"
MODEL = HOME/".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229/trunk40.gguf"
LOCK = HOME/".local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
G8 = "47209e2402bac6bcaf00214537781fbb4960b928"
NIKO = "3c18849d1ec6a9d737c05a691b0f339f502da6e5"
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
    check(sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:]==[rev], "revision")
    paths = git(ROOT,"ls-files",str(HERE.relative_to(ROOT))).decode().splitlines()
    check({ROOT/p for p in paths}==set(HERE.iterdir()),"unexpected input")
    for path in paths:
        check(git(ROOT,"show",f"{rev}:{path}")== (ROOT/path).read_bytes(),path)
    git(ROOT,"merge-base","--is-ancestor",G8,rev)
    check(git(SOURCE,"rev-parse","HEAD").decode().strip()==NIKO,"base")
    check(not git(SOURCE,"ls-files","--others"),"untracked upstream input")
    patch = git(SOURCE,"diff","--no-ext-diff","--binary","HEAD")
    check(hashlib.sha256(patch).hexdigest()=="587a88bea891b8c7be154c7d43df4339d6fe525f7be084171f387de290660a6a",
          "G8 source diff")
    for line in (HERE/"toolchain.sha256").read_text().splitlines():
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
        print(r.stdout[-3500:], flush=True)
        raise RuntimeError((cmd[0],r.returncode))
    return r.stdout


def main():
    guard()
    tmp = Path(tempfile.mkdtemp(prefix="strata-q4-small-"))
    print(sys.argv[1],tmp,flush=True)
    environment=env()
    cmake="/usr/bin/cmake"
    command([cmake,"-S",SOURCE/"engine/sycl","-B",tmp,"-G","Ninja",
             "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja","-DCMAKE_BUILD_TYPE=Release",
             "-DCMAKE_C_COMPILER="+IC+"/bin/icx","-DCMAKE_CXX_COMPILER="+IC+"/bin/icpx",
             "-DSTRATA_GEOMETRY=q4_lite","-DSTRATA_SYCL_AOT=bmg-g21","-DSTRATA_CPU_ARCH=znver3",
             "-DSTRATA_Q4_DF2_FIXTURE="+str(HERE/"compare.cpp"),"-DSTRATA_Q4_TAIL_SOURCE="+str(HERE/"compare.cpp"),
             "-DCMAKE_EXE_LINKER_FLAGS=-fsycl-max-parallel-link-jobs=5",
             "-DSTRATA_SYCL_PARITY=OFF","-DSTRATA_SYCL_IQ_DECODE_FAST=ON"],tmp,environment,180)
    target=tmp/"q4_dflash2_parity"
    command([cmake,"--build",tmp,"--target",target.name,"--parallel","6"],tmp,environment,3600)
    stamp=(target.stat().st_size,digest(target))
    print("build",stamp,flush=True)
    guard()
    model=MODEL.stat()
    check(model.st_size==24792358656 and digest(MODEL)=="2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd",
          "trunk")
    def verify():
        guard()
        now=MODEL.stat()
        check((model.st_size,model.st_ino,model.st_mtime_ns)==(now.st_size,now.st_ino,now.st_mtime_ns),"changed model")
        check(stamp==(target.stat().st_size,digest(target)),"binary")
    for order in (-1,0,1):
        verify()
        start=int(time.time())
        print("start",order,start,flush=True)
        log=command([target,str(order),MODEL],tmp,environment,240)
        journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        print(log[:20000],flush=True)
        check("B570" in log and log.endswith("PASS\n") and not re.search("UR_RESULT_ERROR|exception|device lost",log,re.I),order)
        check(log.count("\ntime ")==(0 if order<0 else 144) and log.count("\nerror ")==(84 if order<0 else 228),"counts")
    verify()
    shutil.rmtree(tmp)
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
