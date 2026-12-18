"""Cold process prefill sweep with all 40 layers and native slot restoration."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import shutil
import tempfile
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import SOURCE, HERE, LOCK, inputs, sweep_source
from observe import assets, request, launch, WORK, MODEL
from run import check, digest, git, ROOT

BUILD_REV = "e9e423f11f5d454fc1ac573974a94e3146ffa553"
PRODUCTS = {"prefill.cpp": [498597, "7296eb3a7bb057fd45ad946ccafaa6e4054e3a4fddcba5860b29b57a5c78863a"], "prefill.cpp.o": [1377632, "74988a49e62689373712bba6cb153f97c8d20ad9a4a0d49569be7bc6c6bafea6"], "libstrata_prefill.a": [7806130, "29ff71379ca1637dd215b9d6fb30d159acaf7f84fc0d3280324257e56b7c94a4"], "strata": [165784456, "e99b87198e36136137b5e28220bfdcbee520c67b56b9dcbb16e4ba21d98ff3be"], "sweep.o": [380168, "8830fec7b5646a701e838e1e587da7db03e0b122bf610ff0e589f505861d5307"]}
OVERLAY = Path(os.environ["STRATA_ROW_OVERLAY"]).resolve()
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"


def verify():
    inputs()
    git(ROOT,"merge-base","--is-ancestor",BUILD_REV,sys.argv[1])
    for name in ("capture.py","run.py","sweep.hpp","sweep.cpp","capture.sha256","tools.sha256"):
        path=HERE/name
        check(git(ROOT,"show",BUILD_REV+":"+str(path.relative_to(ROOT)))==path.read_bytes(),name)
    git(ROOT,"diff","--exit-code",BUILD_REV,sys.argv[1],"--","include/strata/sycl")
    check((WORK/"prefill.cpp").read_text()==sweep_source(),"source")
    for name,(size,sha) in PRODUCTS.items():
        path=WORK/name
        check(path.stat().st_size==size and digest(path)==sha,path)


def stamp(paths):
    return {p:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
            for p in paths for s in (p.stat(),)}


def trial(mode,phase,wire,ram):
    args,child=launch()
    child.update(STRATA_ROW_SWEEP=str(mode),STRATA_ROW_OVERLAY=str(ram))
    if phase=="audit":
        child["STRATA_ROW_CHECK_COPY"]="1"
    else:
        if phase=="profile":
            child["STRATA_ROW_CLOCK"]="1"
        del child["UR_ENABLE_LAYERS"]
    print("start",mode,phase,flush=True)
    start=int(time.time())
    try:
        r=subprocess.run(args,input=wire,env=child,cwd=SOURCE/"terminal",capture_output=True,timeout=540)
    finally:
        log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",log,re.I),"driver")
    if r.returncode or b"ERR " in r.stdout:
        print(r.stdout[-500:],r.stderr[-1600:],flush=True)
    check(r.returncode==0 and len(r.stderr)<1<<24 and b"READY " in r.stdout and b"ERR " not in r.stdout,"GEN")
    done,=re.findall(rb"^DONE .+$",r.stdout,re.M)
    route,=re.findall(rb"^Q4 prefill calls=.+$",r.stderr,re.M)
    receipt=re.findall(rb"^ROWSWEEP .+$",r.stderr,re.M)
    print(done.decode(),route.decode(),receipt,flush=True)
    checked=re.findall(rb"^ROWCOPY .+$",r.stderr,re.M)
    clocks=re.findall(rb"^ROWCLOCK .+$",r.stderr,re.M)
    check(checked==([b"ROWCOPY checked=19524485120"] if phase=="audit" else []),"readback")
    check(len(clocks)==int(phase=="profile"),"observer")
    if clocks:
        print(clocks[0].decode(),flush=True)
        parsed=re.fullmatch(rb"ROWCLOCK prep_ms=([0-9.]+) h2d_ms=([0-9.]+) work_ms=([0-9.]+)",clocks[0])
        check(parsed and sum(map(float,parsed.groups()))<float(done.split()[3])
              and all(float(x)>0 for x in parsed.groups()[1:]),"phases")
    if checked:
        print(checked[0].decode(),flush=True)
    fields=done.split()
    check(fields[1:3]==[b"1",b"32769"] and 0<float(fields[3])<540000 and
          fields[5] in (b"length",b"stop") and fields[8]==b"0" and fields[14]==b"32769","read")
    check(route==b"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk=2048 "
                 b"slots=957 capacity=2035343360 refilled=957","route")
    if mode:
        check(len(receipt)==1 and re.fullmatch(
            fr"ROWSWEEP mode={mode} layers=40 sent=19524485120 allocated=[1-9][0-9]+ valid=1",
            receipt[0].decode()),"sweep")
    else:
        check(not receipt,"stock")
    return float(fields[3])


def main(ram):
    verify()
    check(OVERLAY.parent==MODEL and digest(OVERLAY/"ready.json")==READY,"overlay")
    hashes=json.loads((OVERLAY/"ready.json").read_text())["files"]
    paths=[OVERLAY/name for name in hashes]+[OVERLAY/"ready.json"]
    paths+=assets(check_only=True)
    baseline=stamp(paths)
    assets()
    for name,sha in hashes.items():
        check(digest(OVERLAY/name)==sha,name)
    # Give the overlay the same pre-request host residency as the native
    # arena. Read sequentially, avoiding demand faults in individual copies.
    check(shutil.disk_usage(ram).free>21_000_000_000,"stage space")
    start=time.monotonic()
    for name,sha in hashes.items():
        target=ram/name
        with (OVERLAY/name).open("rb") as src,target.open("xb") as dst:
            shutil.copyfileobj(src,dst,8<<20)
        target.chmod(0o400)
        check(digest(target)==sha,target)
    check(stamp(paths)==baseline,"staging inputs")
    paths.extend(ram/name for name in hashes)
    baseline=stamp(paths)
    print("staged",ram,"copy and verify seconds",time.monotonic()-start,flush=True)
    original=request()
    check(hashlib.sha256(original).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d","input")
    wire=original.replace(b"GEN 8 ",b"GEN 1 ",1)
    check(wire.startswith(b"GEN 1 "),"one generation")
    print("request",hashlib.sha256(wire).hexdigest(),flush=True)
    orders=[]
    for phase,sequence in [("audit",[4,5]),("profile",[2,4,5]),
                           ("clean",[0,2,4,5]),("clean",[5,4,2,0])]:
        times={}
        for mode in sequence:
            verify()
            check(stamp(paths)==baseline,"inputs")
            times[mode]=trial(mode,phase,wire,ram)
            check(stamp(paths)==baseline,"inputs")
        if phase=="clean":
            orders.append(times)
    verify()
    for a,b in [(4,2),(5,4),(5,2),(2,0),(4,0),(5,0)]:
        print("contrast",a,b,all(t[a]<t[b] for t in orders))
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix="row-sweep-",dir="/dev/shm") as temporary:
            main(Path(temporary))
