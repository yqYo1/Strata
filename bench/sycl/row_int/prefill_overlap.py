"""Gate a direct copy list under independent B570 compute before model testing."""
import fcntl
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import HERE, ROOT, IC, LOCK, check, command, digest, env, git, guard


def inputs():
    guard(overlay=True)
    for name in ("native_copy_list","checked_cleanup"):
        rel="include/strata/sycl/"+name+".hpp"
        check(git(ROOT,"show",sys.argv[1]+":"+rel)==(ROOT/rel).read_bytes(),rel)
    check(digest(Path("/usr/include/level_zero/ze_api.h"))==
          "91735cf4add345459ea48ddd3db60c87d3febf561699ae58945cb92173755c9b","ZE header")


def main(fixture="prefill_overlap",validate=None):
    inputs()
    environment=env()
    tmp=Path(tempfile.mkdtemp(prefix="strata-row-copy-"))
    target=tmp/"component"
    print("build",sys.argv[1],tmp,flush=True)
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fsycl",
             "-fsycl-targets=spir64_gen","-fsycl-device-code-split=per_kernel",
             "-Xsycl-target-backend=spir64_gen","-device bmg-g21",
             "-I"+str(ROOT/"include"),HERE/(fixture+".cpp"),
             "/usr/lib/x86_64-linux-gnu/libze_loader.so.1","-o",target],tmp,environment,240)
    record=(target.stat().st_size,digest(target))
    print("product",record,flush=True)
    for mode,order in enumerate(("","","012120201","102021210")):
        inputs()
        check(list(tmp.iterdir())==[target] and (target.stat().st_size,digest(target))==record,"product")
        child=environment.copy()
        if mode==0:
            child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                         UR_LOG_TRACING="level:info;flush:info;output:stderr")
        elif mode>=2:
            child.pop("UR_ENABLE_LAYERS")
        start=int(time.time())
        print("phase",mode,start,flush=True)
        try:
            log=command([target,str(mode)],tmp,child,120)
        finally:
            journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],
                                            text=True,timeout=30)
            check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
        if validate is not None:
            validate(log,mode,order)
            continue
        rows=re.findall(r"^batch (\d+) (\d) ([.\d]+)$",log,re.M)
        print(mode,len(log),re.findall(r"^(?:queues|clock) .+$",log,re.M),rows,flush=True)
        check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR",log,re.I),"validation")
        check(mode or ("urEnqueueUSMMemcpy" in log and "urEnqueueKernelLaunch" in log),"trace")
        check(re.findall("^PASS$",log,re.M)==["PASS"] and
              [(int(i),arm) for i,arm,_ in rows]==list(enumerate("012"+order)) and
              all(0<float(v)<120000 and (int(i)<3 or float(v)>=100) for i,_,v in rows),"samples")
    print("OVERLAP PASS" if validate is None else "SPANS PASS")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
