"""Separate device and host memory traffic for one independent row-v1 prefill layer."""
import fcntl
from pathlib import Path
import re
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefill_overlap import main
from run import LOCK, check


def validate(log,mode,order):
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR",log,re.I),"validation")
    check(mode or "urEnqueueUSMMemcpy" in log,"trace")
    check(mode or "urEnqueueKernelLaunch" in log, "kernel trace")
    rows = re.findall(r"^path (\d+) (\d+) (\S+) (\S+) (\d+) (\d+) (\d+) (\d+)$",log,re.M)
    print(mode, len(log), rows, flush=True)
    expected = "012345" + ("012345234501450123" if mode == 2 else "321054105432543210" if mode == 3 else "")
    check(re.findall("^PASS$",log,re.M)==["PASS"] and "".join(row[0] for row in rows)==expected,
          "transfer order")
    for _, n, issue, wall, *_ in rows:
        check(int(n)==240*(1920*1024 if mode else 256) and math.isfinite(float(issue))
              and 0<float(issue)/1000<=float(wall)+0.005<10000, "transfer receipt")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main("prefill_spans",validate)
