"""Placement invariance smoke test of the private row-v1 engine."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import HERE, LOCK, SOURCE, check, digest, inputs, manifest, sources
from observe import MODEL, PROFILE, WORK, assets, launch, request
from run import ROOT, git
from sweep import OVERLAY, READY, stamp

REV="c4705092570cd68f447e9582509f5cae4c14300a"
PRODUCTS={
  "engine_device.o": [
    188488,
    "f9790ef22ada49c14d8c3fb08a35950fb4f92a3c380b74b70d481045ac03cfa3"
  ],
  "engine_host.o": [
    64424,
    "6bf9380a52900e641bfd395caee4d10905b351c8d76510c4ce88c607cc16ff82"
  ],
  "expert_layout.cpp": [
    29801,
    "b40639278b3be7cb5bc24e157fb3d1da08f51323b8a245d74f1bc51462437370"
  ],
  "expert_layout.o": [
    90616,
    "c93c69ed5b4a9ba9875a1a766190b37dce40ebcb2618f0c97cd67b9dac20628f"
  ],
  "expert_source.cpp": [
    192295,
    "0c7b66fe229a74e5cbdac97d10478869e7628ba8b9495a8abd92563e46d0d90b"
  ],
  "expert_source.o": [
    477416,
    "389e12d6575e2ce2bda113fe61c7c7e79853a79bdeb42bdccac32a204928494f"
  ],
  "prefill.cpp": [
    500172,
    "d2598a4a2eabbe3b821934c2dfeca80d50fc6d5db845190d7c7c54a1acd2d31b"
  ],
  "prefill.o": [
    1381232,
    "3fbd25a69725c4bd0f50d6e0f931f4685d3f47229fb7ba30f898dbbfa7e69048"
  ],
  "strata": [
    166102352,
    "e326108b2596284b5a4a830e26787b7613535be43a75d0450786d96dedf1c87f"
  ],
  "sweep.o": [
    409504,
    "1a3e175034ea8fd01d128c5ac82c6ee31ef43aeb38ad5e8268b316f0c43ec11f"
  ],
  "verify.cpp": [
    276660,
    "d6fcd9d56523f5116b471f2566c0fd315e13cfcb88c19645432674c9f253fb57"
  ],
  "verify.o": [
    945000,
    "5107e4c780853535a7f47b9074b8b9f10ba4489023cfd0c4830813f7be622437"
  ]
}

def verify():
    inputs()
    for name in [HERE.relative_to(ROOT),Path("include/strata/sycl")]:
        changes=git(ROOT,"diff","--name-only",REV,"HEAD","--",str(name)).decode().splitlines()
        check(all(p=="bench/sycl/row_int/placement.py" for p in changes),changes)
    check(manifest(WORK)==PRODUCTS,"build products")
    for path,text in sources().items():
        check((WORK/path.name).read_text()==text,path)



def timed(args,child,wire):
    import signal
    def timeout(*_):
        raise TimeoutError("direct GEN")
    prior=signal.signal(signal.SIGALRM,timeout)
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen(args,env=child,cwd=SOURCE/"terminal",stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,stderr=log)
        data=bytearray()
        begin=first=end=None
        emitted=0
        checkpoints=[]
        try:
            signal.alarm(540)
            for line in p.stdout:
                now=time.monotonic()
                data.extend(line)
                check(len(data)<1<<22 and log.tell()<1<<24,"output bound")
                if line.startswith(b"READY "):
                    check(begin is None,"extra READY")
                    begin=time.monotonic()
                    p.stdin.write(wire)
                    p.stdin.close()
                elif line.startswith(b"T "):
                    if first is None:
                        first=now
                    emitted+=1
                    if emitted in (256,1024,2048,2892):
                        checkpoints.append(round(now-first,6))
                elif line.startswith(b"DONE "):
                    end=now
            p.wait(timeout=30)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,prior)
            if p.poll() is None:
                p.kill()
                p.wait(timeout=30)
            p.stdout.close()
            p.stdin.close()
        log.seek(0)
        err=log.read(1<<24)
    if p.returncode or not end:
        print(data[-600:],err[-1500:],flush=True)
    check(begin and first and end and begin<first<=end,"direct timing")
    print("direct first and done seconds",round(first-begin,6),round(end-begin,6),flush=True)
    print("elapsed from first",*checkpoints,flush=True)
    return subprocess.CompletedProcess(args,p.returncode,bytes(data),err)


def crossover(paths,baseline,wire):
    from capture import BUILD
    wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
    check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","input")
    expected={}
    for arm in ("native","row","row","native"):
        verify()
        check(stamp(paths)==baseline and (BUILD/"strata").stat().st_size==165243984 and
              digest(BUILD/"strata")=="5c9a603db8634e2b93b137be4bb4f51dff6a2abd85e30fdaad3af897cb19cbf0","panel")
        print("launch",arm,flush=True)
        native=arm=="native"
        (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,1420 if native else 2447,4,native=native,swaps=16)
        data=hashlib.sha256(b",".join(tokens)).hexdigest()
        print("sample",arm,len(tokens),data,drafts,count,total,len(gpu),flush=True)
        check(stamp(paths)==baseline and slots==(2244 if native else 2488),"slots")
        check(tokens.count(b"248069")==1 and 0<tokens.index(b"248069")<len(tokens)-2,"thinking")
        print("reasoning boundary",tokens.index(b"248069"),flush=True)
        if not native:
            check(len(tokens)==2892 and data=="f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415"
                  and drafts==[b"1617",b"1977"] and count==785770 and total==b"1040960"
                  and gpu==list(range(1,1277)),"row work")
        record=(data,drafts,count,total)
        check(expected.setdefault(arm,record)==record,"repeat")
    verify()
    print("CROSSOVER PASS",flush=True)


def trial(profile,wire,cache=None,adapt=0,audit=False,native=False,swaps=96,profile_swaps=False,trace=None,
          reuse=False,early=False,settle=False,confidence="0.6"):
    args,child=launch()
    args[args.index("--draft-conf")+1]=confidence
    args[args.index("--kv")+1]="int8"
    args[args.index("--expert-profile")+1]=profile
    args+=["--pcie-frac","0"]
    child.update(STRATA_ROW_SWEEP="5",STRATA_ROW_OVERLAY=str(OVERLAY),
                 STRATA_ROW_CHECK_COPY="1",STRATA_DOORBELL_CHECK="1")
    if cache:
        args[args.index("--expert-cache")+1]=str(cache)
        del child["STRATA_ROW_CHECK_COPY"],child["STRATA_DOORBELL_CHECK"],child["UR_ENABLE_LAYERS"]
    if os.getenv("STRATA_ROW_CAPACITY") in ("reuse","confidence"):
        child.update(STRATA_ROW_REUSE=str(int(reuse)),STRATA_ROW_EARLY=str(int(early)),
                     STRATA_ROW_SETTLE=str(int(settle)))
        if audit:
            child.update(STRATA_ROW_CHECK_COPY="1",STRATA_DOORBELL_CHECK="1",UR_ENABLE_LAYERS="UR_LAYER_PARAMETER_VALIDATION")
    if adapt:
        args[args.index("--adapt-every")+1]=str(adapt)
        args+=["--adapt-swaps",str(swaps),"--adapt-async","0"]
    if trace:
        check(native and audit and not profile_swaps,"trace mode")
        child.update(STRATA_QWEN4_DECODE_ROUTES="1",STRATA_LAYER_HASH_FILE=str(trace),
                     STRATA_DOORBELL_CHECK="1")
    if profile_swaps:
        child.update(STRATA_QWEN4_DECODE_ROUTES="1",STRATA_DECODE_TIMING="1",
                     STRATA_QWEN4_DECODE_EXCHANGE="1")
    if audit:
        child["STRATA_QWEN4_RES_CHECK"]="1"
    if native:
        from capture import BUILD
        args[0]=BUILD/"strata"
        del child["STRATA_ROW_SWEEP"],child["STRATA_ROW_OVERLAY"]
    start=int(time.time())
    try:
        r=timed(args,child,wire)
    finally:
        log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",log,re.I),"driver")
    print(r.returncode,r.stdout[-800:],r.stderr[-1400:],flush=True)
    check(r.returncode==0 and b"READY " in r.stdout and b"ERR " not in r.stdout and
          not re.search(rb"validation.*error|checksum mismatch|device lost",r.stderr,re.I),"engine")
    if profile_swaps:
        exchange,=re.findall(rb"^Q4 decode exchange slots=(\d+).+$",r.stderr,re.M)
        batches=list(map(int,re.findall(rb"^Q4 swaps (\d+)$",r.stderr,re.M)))
        moves=re.findall(rb"^Q4 swap (\d+) (\d+) (\d+) (\d+) (\d+)$",r.stderr,re.M)
        check(batches and max(batches)<=swaps and sum(batches)==len(moves)>0,"batches")
        requested=0
        for entry in moves:
            layer,src,dst,slot,size=map(int,entry)
            check(layer<40 and src<256 and dst<256 and src!=dst and slot<2488 and
                  size==(1677312 if layer<5 else 1939456),"move")
            requested+=size
        print("moves",len(batches),len(moves),requested,"applied",exchange,flush=True)
        check(0<=len(moves)-int(exchange)<=swaps,"pending tail")
        for line in r.stderr.splitlines():
            if line.startswith((b"Q4 decode exchange ",b"strata decode timing:")):
                print(line.decode(),flush=True)
    info,=re.findall(rb"^INFO .+$",r.stdout,re.M)
    check(b" kv=int8 " in info and b" kv_resident=0 " in info,"kv")
    slots=int(re.search(rb" expert_slots=(\d+) ",info)[1])
    check(0<slots<10240 and int(re.search(rb" vram_free_mib=(\d+) ",info)[1])>0,"placement")
    route,=re.findall(rb"^Q4 prefill calls=.+$",r.stderr,re.M)
    print(slots,route,flush=True)
    check(route.startswith(b"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk=2048 "),"prefill")
    if native:
        check(b"ROWSWEEP" not in r.stderr and b"ROWGPU" not in r.stderr and
              route.endswith(b" slots=957 capacity=2035343360 refilled=957"),"native route")
        gpu=[]
    else:
        check((b"ROWCOPY checked=19524485120\n" in r.stderr)==
              (cache is None or (audit and os.getenv("STRATA_ROW_CAPACITY")=="reuse")),"readback")
        receipt,=re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=697454596 valid=1$",r.stderr,re.M)
        sent,kept=map(int,receipt)
        print("requested",sent,"retained",kept,flush=True)
        check(sent+kept==19524485120 and
              kept==(2721257472 if reuse else 0),"weights")
        idle=re.findall(rb"^ROWSETTLE ms=([0-9.]+)$",r.stderr,re.M)
        check((len(idle)==1 and 1000<=float(idle[0])<1050) if settle else not idle,"idle")
        if idle:
            print("idle ms",idle[0].decode(),flush=True)
        gpu=[int(x) for x in re.findall(rb"^ROWGPU visits=(\d+) groups=\d+$",r.stderr,re.M)]
        check(len(gpu)>=2 and all(a<b for a,b in zip(gpu,gpu[1:])) and b"ROWCPU layer=" in r.stderr,"mixed")
    if os.getenv("STRATA_ROW_CAPACITY") in ("reuse","confidence"):
        check(route.endswith(b" slots=1063 capacity=2023368704 refilled=1063"),"loan")
        tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",r.stderr,re.M)
        check((len(tables)==318 and set(tables)=={(b"10240",b"2488")}) if audit else not tables,"table")
    if os.getenv("STRATA_ROW_CAPACITY")=="swaps":
        check(route.endswith(b" slots=1063 capacity=2023368704 refilled=1063"),"swap loan")
    if os.getenv("STRATA_ROW_CAPACITY")=="adapt":
        tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",r.stderr,re.M)
        groups=int(re.findall(rb"^ROWGPU visits=1276 groups=(\d+)$",r.stderr,re.M)[-1])
        print("residency",len(tables),"groups",groups,flush=True)
        check(route.endswith(b" slots=1063 capacity=2023368704 refilled=1063"),"loan")
        check((len(tables)==318 and set(tables)=={(b"10240",b"2488")}) if audit else not tables,"table")
        check(groups==(51026 if adapt else 49776),"nonempty")
    done,=re.findall(rb"^DONE .+$",r.stdout,re.M)
    d=done.split()
    tokens=re.findall(rb"^T (\d+)$",r.stdout,re.M)
    long=wire.startswith(b"GEN 4096 ")
    complete=(32<=len(tokens)<=4096 and d[5] in (b"length",b"stop")) if long else (len(tokens)==32 and d[5]==b"length")
    check(int(d[1])==len(tokens) and d[2]==b"32769" and complete and d[8]==b"0" and d[14]==b"32769" and
          0<int(d[9])<int(d[10]) and int(d[7])>0,"generation")
    result=(slots,tokens,d[6:8],d[10],gpu),int(d[9])
    return (*result,r.stderr) if trace else result


def main():
    verify()
    check(OVERLAY.parent==MODEL and digest(OVERLAY/"ready.json")==READY,"overlay")
    files=json.loads((OVERLAY/"ready.json").read_text())["files"]
    paths=assets(True)+[OVERLAY/name for name in files]+[OVERLAY/"ready.json"]
    baseline=stamp(paths)
    assets()
    for name,h in files.items():
        check(digest(OVERLAY/name)==h,name)
    wire=request().replace(b"GEN 8 ",b"GEN 32 ",1)
    check(hashlib.sha256(wire).hexdigest()=="749e6136d21226a053376d6488c7a803123c2609f814995edc1bd4386bfc5b7f","wire")
    if os.getenv("STRATA_ROW_CAPACITY")=="confidence":
        wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
        check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","long")
        expected={}
        reference=None
        for c in "65477456":
            verify()
            check(stamp(paths)==baseline,"assets")
            print("launch confidence",c,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,2447,4,swaps=16,confidence="0."+c)
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            if reference is None:
                reference=tokens
            common=next((i for i,(x,y) in enumerate(zip(tokens,reference)) if x!=y),
                        min(len(tokens),len(reference)))
            print("sample",len(tokens),data,*[int(v) for v in drafts],count,int(total),len(gpu),
                  common,tokens.index(b"248069") if b"248069" in tokens else -1,flush=True)
            check(stamp(paths)==baseline and slots==2488 and gpu==list(range(1,len(gpu)+1)) and
                  int(total)%320==0 and 0<=int(drafts[0])<=int(drafts[1]),"work")
            record=(data,drafts,count,total,len(gpu))
            check(expected.setdefault(c,record)==record,"within-arm drift")
            if c=="6":
                check(record==("f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415",
                               [b"1617",b"1977"],785770,b"1040960",1276),"control")
        verify()
        print("CONFIDENCE PASS",flush=True)
        return
    if os.getenv("STRATA_ROW_CAPACITY")=="reuse":
        wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
        check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","long")
        for phase,arm in [(p,int(a)) for p,order in (
                ("audit","0123"),("idle","0110"),("clean","01233210")) for a in order]:
            verify()
            check(stamp(paths)==baseline,"assets")
            print("launch",phase,arm,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,2447,4,phase=="audit",swaps=16,
                reuse=bool(arm&1),early=bool(arm&2),settle=phase=="idle")
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            print("sample",len(tokens),data,drafts,count,total,len(gpu),flush=True)
            check(stamp(paths)==baseline and slots==2488 and len(tokens)==2892 and
                  data=="f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415" and
                  drafts==[b"1617",b"1977"] and count==785770 and total==b"1040960" and
                  gpu==list(range(1,1277)) and tokens.index(b"248069")==1707,"row work")
        verify()
        print("REUSE PASS",flush=True)
        return
    if os.getenv("STRATA_ROW_CAPACITY")=="cross":
        return crossover(paths,baseline,wire)
    p=PROFILE.read_bytes()
    ranks=struct.iter_unpack("<HH",p[24:40984])
    alt=p[:24]+b"".join(struct.pack("<HH",l,e^128) for l,e in ranks)+p[40984:]
    if os.getenv("STRATA_ROW_CAPACITY")=="swaps":
        wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
        check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","long")
        hits={}
        for cap in (16,12,-24,-16,-12,-12,-16,-24):
            verify()
            check(stamp(paths)==baseline,"assets")
            print("cap",cap,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,2447,4,swaps=abs(cap),profile_swaps=cap>0)
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            print("sample",len(tokens),data,drafts,count,total,len(gpu),flush=True)
            check(stamp(paths)==baseline and slots==2488 and len(tokens)==2892 and
                  data=="f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415" and
                  drafts==[b"1617",b"1977"] and count==hits.setdefault(abs(cap),count) and
                  (abs(cap)!=24 or count==800998) and total==b"1040960" and
                  gpu==list(range(1,1277)),"fixed work")
        verify()
        print("SWAPS PASS",flush=True)
        return
    if os.getenv("STRATA_ROW_CAPACITY")=="adapt":
        wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
        check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","long")
        hits={}
        for mode,audit in ((4,True),(0,False),(4,False),(4,False),(0,False)):
            verify()
            check(stamp(paths)==baseline,"assets")
            print("adapt",mode,audit,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,2447,mode,audit)
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            print("sample",len(tokens),data,drafts,count,total,len(gpu),flush=True)
            check(stamp(paths)==baseline and slots==2488 and len(tokens)==2892 and
                  data=="f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415" and
                  drafts==[b"1617",b"1977"] and count==hits.setdefault(mode,count) and
                  count==(825517 if mode else 382880) and total==b"1040960" and
                  gpu==list(range(1,1277)),"fixed work")
        verify()
        print("ADAPT PASS",flush=True)
        return
    if os.getenv("STRATA_ROW_CAPACITY")=="long":
        wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
        print("long request",hashlib.sha256(wire).hexdigest(),flush=True)
        reference=None
        for cache in (2447,1420):
            verify()
            check(stamp(paths)==baseline,"assets")
            print("long",cache,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,cache)
            check(slots=={1420:1442,2447:2488}[cache] and stamp(paths)==baseline,"slots")
            print("sample",len(tokens),hashlib.sha256(b",".join(tokens)).hexdigest(),
                  drafts,count,total,len(gpu),flush=True)
            if reference is None:
                reference=tokens,drafts,total,gpu,count
            else:
                first=next((i for i,(a,b) in enumerate(zip(tokens,reference[0])) if a!=b),
                           min(len(tokens),len(reference[0])))
                print("common prefix",first,flush=True)
                check((tokens,drafts,total,gpu)==reference[:4] and count<reference[4],"long invariance")
        verify()
        print("LONG PASS",flush=True)
        return
    if os.getenv("STRATA_ROW_CAPACITY")=="1":
        expected=[8160,579,264,7047,1817,25,271,16,13,220,2972,15771,2598,279,38622,64700,
                  561,1156,6587,264,11782,314,279,3766,351,992,42903,1970,27718,3431,14,14475]
        hits={}
        for cache in (1420,2447,2447,1420):
            verify()
            check(stamp(paths)==baseline,"assets")
            print("capacity",cache,flush=True)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,cache)
            check(slots=={1420:1442,2447:2488}[cache] and list(map(int,tokens))==expected
                  and drafts==[b"19",b"38"] and total==b"16640" and gpu==list(range(1,15)),"capacity output")
            check(stamp(paths)==baseline and hits.setdefault(cache,count)==count,"repeat")
            check(count==6351 if cache==1420 else count>6351,"hit change")
        verify()
        print("CAPACITY PASS",hits,flush=True)
        return
    with tempfile.TemporaryDirectory(prefix="strata-row-ranks-") as tmp:
        flipped=Path(tmp)/"ranks.bin"
        flipped.write_bytes(alt)
        results=[]
        for profile in (PROFILE,flipped,PROFILE):
            verify()
            check(digest(flipped)=="36b54d2123907840e0b8ecda2fc75eed0373d91a778e2ec21f6b7faa25029538" and
                  stamp(paths)==baseline,"assets")
            print("start",profile,flush=True)
            results.append(trial(profile,wire))
            check(stamp(paths)==baseline and flipped.read_bytes()==alt,"changed inputs")
            check(results[-1][0]==results[0][0],"invariance")
        check(results[0]==results[2] and results[0][1]!=results[1][1],"placement intervention")
        verify()
        print("PASS",results[0],results[1][1],flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
