"""Host USM span cost for one independent row-v1 prefill layer."""
import fcntl
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefill_overlap import main
from run import LOCK, check


def validate(log,mode,order):
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR",log,re.I),"validation")
    check(mode or "urEnqueueUSMMemcpy" in log,"trace")
    rows=re.findall(r"^span ([01]) ([012]) ([.\d]+) ([.\d]+)$",log,re.M)
    check(re.findall("^PASS$",log,re.M)==["PASS"] and
          [(int(q),arm) for q,arm,_,_ in rows]==[(q,a) for q in (0,1) for a in "012"+order]
          and all(0<float(issue)<=1000*float(wall)<10000 for _,_,issue,wall in rows),"span samples")
    print(mode,len(log),rows,flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main("prefill_spans",validate)
