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

REV="4294d670502754743429a0b8cc740c0a12523bfe"
PRODUCTS={
  "elementwise.dp.cpp": [
    56917,
    "bbe8ca9c853e78f0bcfc625c0c7d51ffa27584b06509037ba804af6a7e87eeae"
  ],
  "elementwise.dp.o": [
    345216,
    "70367a1f2c3ec481d5aa85c10e749859aa6469e75733745d38b78bed7a92ba88"
  ],
  "engine_device.o": [
    330368,
    "b900e8ae989d825e1ed7c2a6835969df791935b493801efa1f113114834a3a94"
  ],
  "engine_host.o": [
    96200,
    "f4df61fc9c8b133a0e0a4ca438851a251048b12c0eb8f8d8f5e6a786e43273b6"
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
    192529,
    "dc4ee502369e4e197ebdbbcaaf1c2eae80a6e6ba168a71d5abdebd7142002e59"
  ],
  "expert_source.o": [
    477784,
    "d76c485671e777e76d0b954aab13161935e8dc95d4d1512330978acd699206ba"
  ],
  "generate.cpp": [
    1022131,
    "8bdeb95900f4a6e9cad45f1a8c04f8cbc05303077e9c1efa9fd6d3075dd8fc1b"
  ],
  "generate.o": [
    2392568,
    "ccfe4b638a40dc9a611f9afb8bbbfa44d8cee1de3f603e6b3180ad7bbb958a04"
  ],
  "prefill.cpp": [
    509685,
    "9243aae3154cd6ef753c775febeb70bd50929f1166961216a0f4adc0abc0a6f9"
  ],
  "prefill.o": [
    1425696,
    "44edc2308633b883d92ca42c05807d4a1a4f8426b95c827ac3f131d95b8b82f1"
  ],
  "qsa_prompt_attn_esimd.dp.cpp": [
    47880,
    "8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3"
  ],
  "qsa_prompt_attn_esimd.dp.o": [
    724064,
    "e43681181b679f1bad261ab566a05ea3239dc21e2602ba2898d1f279796b711b"
  ],
  "strata": [
    167420360,
    "63056cbd7ffe51e461b8837a0921a78da63cf4d6c8a013f7d6cf1df48193b6fd"
  ],
  "sweep.o": [
    588704,
    "b4969db042f274011529495b1fbffeeab9c85c20ce45407093167f5792a69594"
  ],
  "usage_replay": [
    104120,
    "b0f8f452d96fd68870ab94b7fb34f0cb6a230f0057469892ec18c6e2ec00ae7a"
  ],
  "verify.cpp": [
    278750,
    "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a"
  ],
  "verify.o": [
    949432,
    "39b1439ac27f3eda67c278a26a55ae71a9ebb9cebeb120414278ddc6a72812df"
  ]
}

def verify():
    inputs()
    for name in [HERE.relative_to(ROOT),Path("include/strata/sycl")]:
        changes=git(ROOT,"diff","--name-only",REV,"HEAD","--",str(name)).decode().splitlines()
        check(all(p in ("bench/sycl/row_int/placement.py","bench/sycl/row_int/mixed.py") for p in changes),changes)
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
        reused=None
        seen=0
        marks=[]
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
                elif line.startswith(b"REUSED "):
                    check(reused is None and line.strip()==b"REUSED 0","prompt boundary")
                    reused=now
                elif line.startswith(b"T "):
                    seen+=1
                    if seen==1:
                        first=now
                    if seen in (128,1024):
                        marks.append(now)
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
    if "STRATA_ROW_WORDS" in child:
        check(reused and begin<reused<=first and len(marks)==2,"stream landmarks")
        print("stream ms",*(round(1000*(b-a),4) for a,b in
              zip([reused,first,*marks],[first,*marks,end])),flush=True)
    print("direct first and done seconds",round(first-begin,6),round(end-begin,6),flush=True)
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



def compare_chunks(stderr,case,loans):
    stages={}
    for layer in range(40):
        for half in (0,1):
            names=("previous combined inject residual emb key value".split() if (layer,half)==(1,0) else [])+["R"]
            if layer<4:
                names+="xn lo lo16 gated inj mixed bf".split()
                if half:
                    names+="router ids sg shared".split()
                elif layer<3:
                    names+="qkv z ab gate beta conv yh bo".split()
                else:
                    names.append("bo")
            for name in names:
                stages[layer,half,name]={}
    for line in stderr.splitlines():
        if line.startswith(b"ROWTRACE "):
            _,layer,half,label,row,signature=line.decode().split()
            values=stages[int(layer),int(half),label]
            check(int(row) not in values and re.fullmatch("[0-9a-f]{16}",signature),"digest")
            values[int(row)]=signature
    check(all(sorted(d)==list(range(0,32768,2048)) for d in stages.values()),"trace coverage")
    baseline=loans.setdefault(("trace",case),stages)
    changed=[k for k in stages if stages[k]!=baseline[k]]
    print("within",case,len(stages)*16,len(changed),changed[:4],flush=True)
    check(not changed,"within-shape divergence")
    if case in (2,3):
        other=loans["trace",1]
        changed=[k for k in stages if stages[k]!=other[k]]
        print("across",len(changed),"stages",flush=True)
        for k in changed[:12]:
            rows=sorted(r for r in stages[k] if stages[k][r]!=other[k][r])
            r=rows[0]
            print("different",*k,len(rows),r,other[k][r],stages[k][r],flush=True)
        check((0,1,"ids") not in changed and (0,1,"router") not in changed,"router replay")
        check(all((0,0,k) not in changed for k in ("R","xn","lo","lo16")),"HC replay")


def trial(profile,wire,cache=None,adapt=0,audit=False,native=False,swaps=96,profile_swaps=False,trace=None,
          pool_mode=0,profile_time=False,confidence="0.6",policy=0,
          reuse=False,readback=False,clock=False,kv="int8",spans=False,pv=None,chunk_case=None,loans=None,cap_ple=False,gate=None,report=None,words=None,upload=None,first_stage=None,extension=None,short=None,empty=None,server=None,launch_only=False):
    args,child=launch()
    args[args.index("--draft-conf")+1]=confidence
    args[args.index("--kv")+1]=kv
    args[args.index("--expert-profile")+1]=profile
    args+=["--pcie-frac","0"]
    child.update(STRATA_ROW_SWEEP="5",STRATA_ROW_OVERLAY=str(OVERLAY),
                 STRATA_ROW_CHECK_COPY="1",STRATA_DOORBELL_CHECK="1")
    if report is not None:
        child["STRATA_ROW_REPORT"]=str(report)
        child["STRATA_ROW_WORDS"]=str(words)
        child["STRATA_ROW_UPLOAD"]=str(upload)
        child["STRATA_ROW_FIRST"]=str(first_stage)
    if extension is not None:
        child.update(STRATA_SH_STREAM="0",STRATA_ROW_SKIP_Q8="1")
    if empty is not None:
        child["STRATA_ROW_EMPTY"]=str(empty)
    if short is not None:
        child["STRATA_ROW_SHORT"]=str(short)
    if extension:
        child["STRATA_ROW_KEEP_FIRST"]="1"
    if cache:
        args[args.index("--expert-cache")+1]=str(cache)
        del child["STRATA_ROW_CHECK_COPY"],child["STRATA_DOORBELL_CHECK"],child["UR_ENABLE_LAYERS"]
    if adapt:
        args[args.index("--adapt-every")+1]=str(adapt)
        args+=["--adapt-swaps",str(swaps),"--adapt-async","0"]
    inner=2048
    if chunk_case is not None:
        check(chunk_case in range(3) and reuse and pv==(2 if readback else 1),"chunk settings")
        if os.getenv("STRATA_ROW_REPEAT")=="ple-boundary":
            child["STRATA_ROW_TRACE_CHUNKS"]="1"
            if chunk_case==2:
                child["STRATA_ROW_MATCH_GEMM"]="1"
                if cap_ple:
                    child["STRATA_ROW_MATCH_PLE"]="1"
        if os.getenv("STRATA_ROW_REPEAT")=="matched" and chunk_case==2:
            child.update(STRATA_ROW_MATCH_GEMM="1",STRATA_ROW_MATCH_PLE="1")
        if gate is not None:
            check(chunk_case==2 and gate in (0,1,2),"gate mode")
            child.update(STRATA_ROW_MATCH_GEMM="1",STRATA_ROW_MATCH_PLE="1",STRATA_ROW_GATE=str(gate))
            if readback:
                child["STRATA_ROW_TRACE_CHUNKS"]="1"
        inner=4096 if chunk_case==2 else 2048
        child["STRATA_QWEN4_LM_SUBCHUNK"]="4096" if chunk_case else "2048"
        if chunk_case==1:
            child["STRATA_ROW_MATCH_LOAN"]="1"
        child["STRATA_ROW_PLANES"]="8" if readback else "7"
        child["STRATA_QWEN4_PREFILL_GDN"]="2"
    if pv is not None:
        check(pv in (0,1,2) and kv=="int8" and reuse,"PV settings")
        child["STRATA_ROW_PV"]=str(pv)
        if pv==2:
            child.update(UR_ENABLE_LAYERS="UR_LAYER_PARAMETER_VALIDATION",STRATA_DOORBELL_CHECK="1")
    if reuse:
        child["STRATA_ROW_PREFILL_CACHE"]="1"
    if spans:
        child.update(STRATA_ROW_SPANS=str(spans))
    if readback:
        child.update(STRATA_ROW_CHECK_COPY="1",STRATA_DOORBELL_CHECK="1",
                     UR_ENABLE_LAYERS="UR_LAYER_PARAMETER_VALIDATION")
    if clock:
        child["STRATA_ROW_CLOCK"]="1"
    if policy:
        child["STRATA_ROW_POLICY"]=str(policy)
    if trace:
        check(native and audit and not profile_swaps,"trace mode")
        child.update(STRATA_QWEN4_DECODE_ROUTES="1",STRATA_LAYER_HASH_FILE=str(trace),
                     STRATA_DOORBELL_CHECK="1")
    if profile_swaps:
        child.update(STRATA_QWEN4_DECODE_ROUTES="1",STRATA_DECODE_TIMING="1",
                     STRATA_QWEN4_DECODE_EXCHANGE="1")
    if audit:
        child["STRATA_QWEN4_RES_CHECK"]="1"
    if os.getenv("STRATA_ROW_CAPACITY") in ("summary","regular","common"):
        child["STRATA_ROW_POOL"]=str(pool_mode)
        if report==2 and pool_mode==4:
            child["STRATA_ROW_POOL_CHECK"]="1"
        if profile_time:
            child["STRATA_DECODE_TIMING"]="1"
        if audit:
            child.update(STRATA_ROW_POOL_CHECK="1",STRATA_DOORBELL_CHECK="1",
                         UR_ENABLE_LAYERS="UR_LAYER_PARAMETER_VALIDATION")
    if server is not None:
        arm,configs,alternate,ordinal,record_path,adaptive=server
        if os.getenv("STRATA_ROW_HELD")=="1":
            child["STRATA_ROW_WINDOW_COST"]="1"
        grouped_trial=os.getenv("STRATA_ROW_USAGE_REPLAY")=="1"
        if not (grouped_trial and adaptive):
            child["STRATA_ROW_GROUPED_SLOTS"]="0"
        if launch_only:
            child["STRATA_ROW_MIXED_AUDIT"]="1"
        if grouped_trial and record_path:
            child["STRATA_QWEN4_RES_CHECK"]="1"
        if adaptive is not None:
            check("--adapt-decay" not in args,"override")
            if not adaptive and not grouped_trial:
                args+=["--adapt-decay","0.7"]
        if record_path:
            child["STRATA_ROW_ROUTE_FILE"]=str(record_path)
        if ordinal is not None:
            check((child.get("STRATA_DOORBELL_CHECK")=="1")==(report==2),"doorbell observer")
            child["STRATA_ROW_ORDINAL"]=str(ordinal)
        if alternate:
            args[args.index("--draft-model")+1]=alternate
        child["STRATA_QWEN4_DECODE_BUDGET"]="3" if os.getenv("STRATA_ROW_HELD")=="1" else "2"
        if report==2:
            child.update(STRATA_TRACE="1",STRATA_QWEN4_DECODE_WINDOWS="1",STRATA_ROW_CHECK_POLICY="1")
        if arm>=1:
            i=args.index("--adapt-every")
            del args[i:i+2]
        if arm>=2:
            i=args.index("--adapt-swaps")
            del args[i:i+2]
        command="GEN 12288 temperature=0" if os.getenv("STRATA_ROW_HELD")=="1" else "GEN 4096 temperature=0"
        check(wire.startswith(command.encode()+b" ") and wire.endswith(b"\nQUIT\n") and wire.count(b"\n")==2,"wire settings")
        sig=hashlib.sha256(json.dumps([list(map(str,args)),child,command],sort_keys=True).encode()).hexdigest()
        check(configs.setdefault((arm,ordinal,report,bool(record_path),adaptive),sig)==sig,"inconsistent server settings")
        print("settings",arm,report,sig,flush=True)
    if native:
        from capture import BUILD
        args[0]=BUILD/"strata"
        del child["STRATA_ROW_SWEEP"],child["STRATA_ROW_OVERLAY"]
    if launch_only:
        return args,child
    start=int(time.time())
    try:
        r=timed(args,child,wire)
    finally:
        log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",log,re.I),"driver")
    print(r.returncode,r.stdout[-800:],r.stderr[-1400:],flush=True)
    check(r.returncode==0 and b"READY " in r.stdout and b"ERR " not in r.stdout and
          not re.search(rb"validation.*error|checksum mismatch|device lost",r.stderr,re.I),"engine")
    if server and record_path:
        recorded=decode_route_check(record_path,loans)
        if adaptive is not None:
            loans["span"]=35 if grouped_trial and adaptive else 1
            check_decay(loans,r.stderr)
    if "STRATA_ROW_TRACE_CHUNKS" in child:
        sb=[tuple(map(int,m)) for m in re.findall(rb"^ROWSB (\d+) (\d+) (\d+)$",r.stderr,re.M)]
        print("PLE",inner,cap_ple,len(sb),sb[:4],flush=True)
        capacity,={c for _,_,c in sb}
        check(1910<=capacity<=inner and (inner!=2048 or capacity==1910)
              and loans.setdefault(("capacity",inner),capacity)==capacity,"PLE limit")
        width=2048 if cap_ple else inner
        step=1910 if cap_ple else capacity
        check(sb==[(base+r,min(step,width-r),capacity)
                   for base in range(0,32768,width) for r in range(0,width,step)],"PLE geometry")
        compare_chunks(r.stderr,1 if gate is not None else 3 if cap_ple else chunk_case,loans)
    if gate is not None:
        entry,=re.findall(rb"^ROWGATE (\d+) (\d+) (\d+) (\d+)$",r.stderr,re.M)
        g,used_bytes,capacity_bytes,arena_bytes=map(int,entry)
        print("gate",g,used_bytes,capacity_bytes,arena_bytes,flush=True)
        check(g==gate and used_bytes==2430168320-(8<<20)-(134217984 if gate else 0)
              and arena_bytes>=134217728 and loans.setdefault("arena",arena_bytes)==arena_bytes,"allocation")
        check(readback or (b"ROWTRACE " not in r.stderr and b"ROWSB " not in r.stderr),"no tracing")
    if profile_swaps:
        exchange,=re.findall(rb"^Q4 decode exchange slots=(\d+).+$",r.stderr,re.M)
        batches=list(map(int,re.findall(rb"^Q4 swaps (\d+)$",r.stderr,re.M)))
        moves=re.findall(rb"^Q4 swap (\d+) (\d+) (\d+) (\d+) (\d+)$",r.stderr,re.M)
        check(batches and max(batches)<=swaps and sum(batches)==len(moves)>0,"batches")
        requested=0
        victims=list(map(int,re.findall(rb"^ROWVICTIM (\d+)$",r.stderr,re.M)))
        check(len(victims)==len(moves),"victim coverage")
        for entry,victim in zip(moves,victims):
            layer,src,dst,slot,size=map(int,entry)
            check(victim<40 and (victim<5)==(layer<5),"victim layer")
            check(layer<40 and src<256 and dst<256 and (victim!=layer or src!=dst) and slot<2488 and
                  size==(1677312 if layer<5 else 1939456),"move")
            requested+=size
        print("moves",len(batches),len(moves),requested,"applied",exchange,flush=True)
        check(0<=len(moves)-int(exchange)<=swaps,"pending tail")
        for line in r.stderr.splitlines():
            if line.startswith((b"Q4 decode exchange ",b"strata decode timing:")):
                print(line.decode(),flush=True)
    info,=re.findall(rb"^INFO .+$",r.stdout,re.M)
    check(b" kv="+kv.encode()+b" " in info and b" kv_resident=0 " in info,"kv")
    slots=int(re.search(rb" expert_slots=(\d+) ",info)[1])
    check(0<slots<10240 and int(re.search(rb" vram_free_mib=(\d+) ",info)[1])>0,"placement")
    route,=re.findall(rb"^Q4 prefill calls=.+$",r.stderr,re.M)
    print(slots,route,flush=True)
    check(route.startswith(f"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk={inner} ".encode()),"prefill")
    if native:
        check(b"ROWSWEEP" not in r.stderr and b"ROWGPU" not in r.stderr and
              route.endswith(b" slots=957 capacity=2035343360 refilled=957"),"native route")
        gpu=[]
    else:
        check((b"ROWCOPY checked=19524485120\n" in r.stderr)==(cache is None or readback),"readback")
        used=697454596+(67108864 if chunk_case is not None and readback else 0)
        receipt,=re.findall(fr"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated={used} valid=1$".encode(),r.stderr,re.M)
        prefix=1425
        cap_bytes=2023368704
        if chunk_case is not None:
            check(re.findall(rb"^ROWPLANES .+$",r.stderr,re.M)==
                  [f"ROWPLANES {8 if readback else 7} 10485760".encode()],"plane coverage")
            keep,=re.findall(rb"^ROWKEEP slots=(\d+)$",r.stderr,re.M)
            prefix=int(keep)
            check(128<=prefix<1425 if chunk_case else prefix==1425,"prefix")
        sent,kept=map(int,receipt)
        check(sent+kept==19524485120 and (f"ROWKEEP slots={prefix}\n".encode() in r.stderr)==reuse,"weight totals")
        if reuse:
            small,rem=divmod(prefix*1939456-kept,1939456-1677312)
            check(not rem and 0<=small<=1280,"retained layers")
        else:
            check(kept==0,"full upload")
        clocks=re.findall(rb"^ROWCLOCK prep_ms=([\d.]+) h2d_ms=([\d.]+) work_ms=([\d.]+)$",r.stderr,re.M)
        check(len(clocks)==int(clock),"clock")
        if clock:
            check(all(float(x)>0 for x in clocks[0]),"stage timing")
        if server is not None or os.getenv("STRATA_ROW_SERIES")=="reuse":
            loan,=re.findall(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$",r.stderr,re.M)
            print("transfer",sent,kept,loan,clocks,flush=True)
            if chunk_case is not None:
                cap_bytes=int(loan[3])
                record=(sent,kept,*map(int,loan))
                if gate is not None:
                    check(cap_bytes==capacity_bytes and int(loan[4])==2430168320-(134217984 if gate==2 else 0),"need")
                    check(loans.setdefault(("reserve",gate==2),record)==record,"repeat loan")
                    if gate==2:
                        check(1211<prefix<1425 and cap_bytes<2430547968 and sent<17210406912,"reclamation")
                    else:
                        check((prefix,sent,cap_bytes)==(1211,17210406912,2430547968),"control loan")
                else:
                    check(loans.setdefault(bool(chunk_case),record)==record,"loan consistency")
                check(cap_bytes>2023368704 if chunk_case else
                      (sent,kept,cap_bytes)==(16803227648,2721257472,2023368704),"capacity")
                print("geometry",chunk_case,*record,flush=True)
            expected_slots=prefix+1206 if server and alternate and os.getenv("STRATA_ROW_HELD")!="1" else 2488
            check(list(map(int,loan[:4]))==[prefix,expected_slots,expected_slots,cap_bytes] and 0<int(loan[4])<=int(loan[3]),"loan")
        gpu=[int(x) for x in re.findall(rb"^ROWGPU visits=(\d+) groups=\d+$",r.stderr,re.M)]
        check(len(gpu)>=2 and all(a<b for a,b in zip(gpu,gpu[1:])) and b"ROWCPU layer=" in r.stderr,"mixed")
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
    limit=12288 if os.getenv("STRATA_ROW_HELD")=="1" else 4096
    long=wire.startswith(f"GEN {limit} ".encode())
    complete=(32<=len(tokens)<=limit and d[5] in (b"length",b"stop")) if long else (len(tokens)==32 and d[5]==b"length")
    check(int(d[1])==len(tokens) and d[2]==b"32769" and complete and d[8]==b"0" and d[14]==b"32769" and
          0<int(d[9])<int(d[10]) and int(d[7])>0,"generation")
    if extension is not None:
        # Capture completion evidence before verifier accounting can terminate the series.
        old=loans.setdefault("first_ids",tokens)
        match=next((i for i,(x,y) in enumerate(zip(tokens,old)) if x!=y),min(len(tokens),len(old)))
        boundary=tokens.index(b"248069") if b"248069" in tokens else -1
        print("output",len(tokens),hashlib.sha256(b",".join(tokens)).hexdigest(),match,
              boundary,old[match:match+3],tokens[match:match+3],d[6:8],len(gpu),flush=True)
    if policy:
        receipt,=re.findall(rb"^ROWPOLICY (.+)$",r.stderr,re.M)
        mask,n,accepted,offered,wide,scheduled=map(int,receipt.split())
        print("policy",receipt.decode(),flush=True)
        check((mask,n,accepted,offered)==(policy,len(gpu),int(d[6]),int(d[7])) and
              0<=wide<=n and n//4<=scheduled<=n,"policy totals")
        steps=re.findall(rb"^ROWSTEP (.+)$",r.stderr,re.M)
        if profile_swaps:
            wins=asks=high=0
            limits=[]
            for i,step in enumerate(steps,1):
                k,h,t,limit=map(int,step.split())
                wins+=h
                asks+=t
                fast=i>=8 and wins/i>=4 and wins/asks>=0.85
                high+=fast
                due=i%4==0 or (fast and policy in (1,3))
                cap=96 if fast and policy in (2,3) else 16
                check(k==i and 0<=h<=t<=7 and limit==(cap if due else 0),"decision")
                if due:
                    limits.append(cap)
            check((len(steps),wins,asks,high,len(limits))==(n,accepted,offered,wide,scheduled)
                  and len(batches)==scheduled and all(b<=c for b,c in zip(batches,limits)),"policy replay")
        else:
            check(not steps,"clean policy")
    else:
        check(b"ROWPOLICY " not in r.stderr and b"ROWSTEP " not in r.stderr,"fixed")
    if pv is not None:
        calls=re.findall(fr"^ROWPV mode=(\d+) rows={inner}$".encode(),r.stderr,re.M)
        print("PV",pv,len(calls),flush=True)
        check(calls==[str(pv).encode()]*(327680//inner) and b"ROWDIFF" not in r.stderr,"ESIMD coverage")
    cuts=re.findall(rb"^ROWSPAN (.+)$",r.stderr,re.M)
    check(len(cuts)==int(bool(spans)),"observer presence")
    if spans:
        fields=cuts[0].split()
        count,control,duration=map(int,fields[:3])
        pairs=[tuple(map(int,v.split(b"/"))) for v in fields[3:]]
        calls,ns=map(list,zip(*pairs))
        print("spans",cuts[0].decode(),flush=True)
        check(calls==[142,41,1,80,80,80,80,80,30,30,30,30,
                      80,80,10,40,40,40,40],"coverage")
        check(sum(calls)+33==count and all(v>0 for v in ns) and
              0<control<duration==sum(ns)<=float(d[3])*1e6,"intervals")
    if report is not None:
        receipt,=re.findall(rb"^ROWFIRST (\d+) (\d+) (\d+)$",r.stderr,re.M)
        actual,missing,size=map(int,receipt)
        print("first layer",actual,missing,size,flush=True)
        check(actual==first_stage and 0<missing<=256 and size==missing*1677312
              and loans.setdefault("first_misses",missing)==missing,"first stage")
        if upload and not (server and alternate and os.getenv("STRATA_ROW_HELD")!="1"):
            check(sent==17076375552,"reference upload")
        check(re.findall(rb"^ROWUPLOAD (.+)$",r.stderr,re.M)==[f"{upload} 40 {sent}".encode() if upload else b"0 0 0"],"upload mode")
        check(re.findall(rb"^ROWWORDS (.+)$",r.stderr,re.M)==[str(words).encode()],"word mask")
        rows=list(map(int,re.findall(rb"^ROWPACK (\d+)$",r.stderr,re.M)))
        if report==2:
            check(len(rows)==len(gpu) and rows[-1]==int(d[9]) and
                  loans.setdefault(("rows",extension,arm if server else None),rows)==rows,"word audit")
            print("audit rows",words,len(rows),rows[-1],flush=True)
        else:
            check(not rows,"no oracle")
        receipt=re.findall(rb"^ROWREPORT (.+)$",r.stderr,re.M)
        check(receipt==([b"checked=4"] if report==2 else [])+[str(report).encode()],"report mode")
        groups=tuple(map(int,re.findall(rb"^ROWGPU visits=\d+ groups=(\d+)$",r.stderr,re.M)))
        check(len(groups)==len(gpu)>0 and loans.setdefault(("groups",extension,arm if server else None),groups)==groups,"group totals")
        print("report",report,len(groups),groups[-1],flush=True)
    if extension is not None:
        paths=[tuple(map(int,p)) for p in re.findall(rb"^ROWPATH (\d+) (\d+) (\d+)$",r.stderr,re.M)]
        check(paths and all(1<=t<=8 and skip==1 and fork==0 for t,skip,fork in paths),"graph")
        check(int(d[10])==(int(d[7])+len(gpu))*320 and int(d[6])+len(gpu) in (len(tokens),len(tokens)+1),"verifier work")
        if server is not None:
            check(r.stderr.count(b"strata: Qwen4 serial decode budget "+child["STRATA_QWEN4_DECODE_BUDGET"].encode()+b"\n")==1,"EOS mode")
            windows=[tuple(map(int,m)) for m in re.findall(
                rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) accepted=(\d+) committed=(\d+)$",r.stderr,re.M)]
            if report==2:
                check(len(windows)==len(gpu),"EOS coverage")
                print("EOS",windows[0],windows[-1],flush=True)
                emitted=accepted=offered=0
                for i,(pos,n,w,a,c) in enumerate(windows):
                    check(pos==32768+emitted and n==emitted and 0<=a<w<=8 and
                          1<=c<=w and (c==a+1 or (i+1==len(gpu) and c==a)),"EOS prefix")
                    emitted+=c
                    accepted+=a
                    offered+=w-1
                check((emitted,accepted,offered)==(len(tokens),int(d[6]),int(d[7])),"EOS totals")
            else:
                check(not windows,"unexpected trace")
            verify_policy(r.stderr,windows,arm,len(gpu),report,loans)
            if os.getenv("STRATA_ROW_HELD")=="1":
                loans["path"]=held_metrics(r.stderr,d,windows,report)
            if adaptive is not None:
                expected_decay=[]
                for i,(_,_,w,a,_) in enumerate(windows,1):
                    last=windows[max(0,i-16):i]
                    h=sum(e[3] for e in last)
                    t=sum(e[2]-1 for e in last)
                    high=i>=8 and h>=4*len(last) and 20*h>=17*t
                    if high or i%4==0:
                        expected_decay.append((i,0.98 if (adaptive or grouped_trial) and i>=16 and not high else 0.70))
                events=[(int(i),float(v)) for i,v in re.findall(rb"^ROWDECAY (\d+) ([.\d]+)$",r.stderr,re.M)]
                check(events==expected_decay,"decay decisions")
                check(len(events)==sum(int(line.split()[-2])>0 for line in
                      r.stderr.splitlines() if line.startswith(b"ROWRECENT ")),"decay schedule")
                print("retention",len(events),sum(v>0.7 for i,v in events),flush=True)
        records=re.findall(rb"^ROWKEEP (?!slots=)(.*)$",r.stderr,re.M)
        if extension:
            line,=records
            entry=re.fullmatch(rb"(\d+) (\d+)",line).groups()
            count,hits=map(int,entry)
            print("keep",count,hits,flush=True)
            check(0<count<len(gpu) and 0<=hits<=min(count,int(d[6])) and
                  count<=int(d[7]) and loans.setdefault(("kept",arm if server else None),entry)==entry,"extended")
        else:
            check(not records,"control")
    if short is not None:
        captures=[tuple(map(int,m)) for m in re.findall(rb"^ROWSHORT (\d+) (\d+)$",r.stderr,re.M)]
        if report==2:
            check({2,3} <= {t for t,_ in captures} and
                  all(1<=t<=8 and mask==(short if t in (2,3) else 0) for t,mask in captures),"short capture")
            print("short",sorted(set(captures)),flush=True)
        else:
            check(not captures,"short audit off")
    if empty is not None:
        graphs=[tuple(map(int,m)) for m in re.findall(rb"^ROWEMPTY (\d+) (\d+)$",r.stderr,re.M)]
        check({t for t,m in graphs}=={t for t,skip,fork in paths} and
              all(m==empty for t,m in graphs),"empty graph mask")
        print("empty",empty,sorted(set(t for t,m in graphs)),flush=True)
    if server and record_path:
        check(recorded==(40*len(gpu),int(d[10]),int(d[9])),"route totals")
    if server and ordinal is not None:
        notices=[tuple(map(int,m)) for m in re.findall(rb"^ROWORDINAL (\d+) (\d+)$",r.stderr,re.M)]
        check({t for t,g in notices}==({t for t,m in graphs} if ordinal else set()) and
              all(g in (1,2) for t,g in notices),"ordinal coverage")
        print("ordinal",ordinal,sorted(set(notices)),flush=True)
    result=(slots,tokens,d[6:8],d[10],gpu),int(d[9])
    if os.getenv("STRATA_ROW_CAPACITY") in ("summary","regular","common"):
        expected_slots=prefix+1206 if server and alternate and os.getenv("STRATA_ROW_HELD")!="1" else 2488
        check(route.endswith(f" slots={expected_slots-prefix} capacity={cap_bytes} refilled={expected_slots-prefix}".encode()) and
              slots==expected_slots and gpu==list(range(1,len(gpu)+1)),"placement")
        hist=re.findall(rb"^ROWPOOL (\d+) (\d+) (\d+)$",r.stderr,re.M)
        tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",r.stderr,re.M)
        timings=re.findall(rb"^strata decode timing: .+$",r.stderr,re.M)
        check(len(timings)==int(profile_time),"timing mode")
        if timings and not profile_swaps:
            print(timings[0].decode(),flush=True)
        if report==2 and pool_mode==4:
            work=[tuple(map(int,h)) for h in hist]
            freq=[sum(j==i for j,t,n in work) for i in (1,2,3)]
            if server and grouped_trial and record_path:
                expected=sum(n>0 for n in batches)
                check(expected>0 and set(tables)=={(b"10240",b"2488")} and
                      len(tables) in ({expected,expected-1} if int(exchange)<len(moves) else {expected}),
                      ("resident readbacks",len(tables),expected))
                print("published",len(tables),flush=True)
            else:
                check(not tables,"unexpected residency")
            check(min(freq)>0 and all(1<=j==t<=n<=64 for j,t,n in work) and
                  sum(n for j,t,n in work)==int(d[10])-int(d[9]),"split replay")
            print("split",len(work),*freq,sum(n for j,t,n in work if j<=3),flush=True)
        elif audit:
            check(hist and len(tables)==(58 if len(gpu)==235 else 282) and
                  set(tables)=={(b"10240",b"2488")},"observer")
            work=[tuple(map(int,h)) for h in hist]
            check(all(1<=j<=t<=n<=64 and (pool_mode&1 or j==t) for j,t,n in work),"task count")
            jobs,tasks,rows=map(sum,zip(*work))
            print("pool",len(work),jobs,tasks,rows,"below6",sum(j<6 for j,t,n in work),
                  sum(t<6 for j,t,n in work),"checks",len(tables),flush=True)
            check(rows==int(d[10])-int(d[9]),"CPU coverage")
        else:
            check(not hist and not tables,"clean")
    return (*result,r.stderr) if trace else result


def regular(japanese=False):
    from observe import SITE,PACK
    subprocess.run(["/usr/bin/sha256sum","--quiet","-c",HERE/"regex.sha256"],cwd=SITE,check=True)
    sys.path.extend([str(SITE),str(SOURCE/"terminal/tools")])
    from strata_tokenizer import Tokenizer
    folder=PACK/"pack/tokenizer"
    meta=json.loads((folder/"tokenizer.json").read_text())
    vocab=json.loads((folder/"vocab.json").read_text())
    check(sorted(vocab.values())==list(range(len(vocab))),"vocabulary")
    tok=Tokenizer(sorted(vocab,key=vocab.get),(folder/"merges.txt").read_text().splitlines(),
                  json.loads((folder/"token_type.json").read_text()),meta["pre"],meta["special_ids"])
    content=git(SOURCE,"show","HEAD:engine/sycl/src/program/generate.cpp").decode()
    prefix=tok.encode("<|im_start|>user\nHere is a reference C++ excerpt.\n",parse_special=True)
    suffix=tok.encode('\nEnd of excerpt. For an expert-name debug switch, write exactly 128 C++ case lines, one for each integer from 0 through 127 in ascending order. Use this exact pattern:\ncase 0: return "expert_0";\ncase 1: return "expert_1";\nInclude those first two lines. Write every line explicitly. No markdown, comments, explanation or ellipses.\n<|im_end|>\n<|im_start|>assistant\n<think>\n',parse_special=True)
    if japanese:
        suffix=tok.encode('\n抜粋はここまでです。この推論エンジンを初めて保守する開発者に向けて、日本語で詳しい技術解説を書いてください。初期化、入力の処理、トークン生成、メモリ管理、同期、エラー処理の六つを順に取り上げ、各節で具体的な関数名や変数名を引用し、処理の目的と変更時の注意点を説明してください。抜粋だけでは判断できないことは明示してください。本文は合計1800字以上2200字以内を目安にしてください。\n<|im_end|>\n<|im_start|>assistant\n<think>\n',parse_special=True)
    ids=prefix+tok.encode(content[:180000])[:32769-len(prefix)-len(suffix)]+suffix
    check(len(ids)==32769 and min(ids)>=0 and max(ids)<len(vocab),"tokens")
    return ("GEN 4096 temperature=0 "+",".join(map(str,ids))+"\nQUIT\n").encode(),tok



def verify_policy(log,windows,arm,n,report,loans):
    record,=re.findall(rb"^ROWAUTO (.+)$",log,re.M)
    print("auto",record.decode(),flush=True)
    steps=[tuple(map(int,v.split())) for v in re.findall(rb"^ROWRECENT (.+)$",log,re.M)]
    count,wide,batches,extended,hits=map(int,record.split())
    check(loans.setdefault(("auto",arm),record)==record and count==n and
          0<=hits<=extended<=n and 0<=wide<=n and n//4<=batches<=n,"policy totals")
    if report!=2:
        check(not steps,"unexpected policy trace")
        return
    check(len(steps)==n,"policy coverage")
    history=[]
    high_count=scheduled=0
    for i,((_,_,w,a,_),actual) in enumerate(zip(windows,steps),1):
        history.append((a,w-1))
        h,t=map(sum,zip(*history[-16:]))
        high=i>=8 and h>=4*min(16,i) and h*20>=17*t
        every=1 if arm>=1 and high else 4
        cap=96 if arm>=2 and high else 16
        due=i%every==0
        high_count+=high
        scheduled+=due
        check(actual==(i,a,w-1,int(high),every,cap,cap if due else 0,int(arm<3 or not high)),"decision replay")
    check((high_count,scheduled)==(wide,batches),"replayed totals")
    errors=[]
    h=t=eh=et=0
    for i,(a,b) in enumerate(history,1):
        h+=a
        t+=b
        eh=eh*0.875+a
        et=et*0.875+b
        if i%16==0 and i+16<=n:
            rh,rt=map(sum,zip(*history[i-16:i]))
            nh,nt=map(sum,zip(*history[i:i+16]))
            if rt and nt:
                errors.append([abs(v-nh/nt) for v in (h/t,rh/rt,eh/et)])
    print("forecast",len(errors),*[round(100*sum(col)/len(errors),4) for col in zip(*errors)],flush=True)


def decode_route_check(path,state):
    data=path.read_bytes()
    path.unlink()
    words=memoryview(data).cast("I")
    ref=memoryview(state.setdefault("route_words",data)).cast("I")
    initial=40*256
    check(len(words)>initial and len(words)<=1<<21,"route bounds")
    if words[:initial]!=ref[:initial]:
        i=next(i for i in range(initial) if words[i]!=ref[i])
        raise RuntimeError(("initial slot",i//256,i%256,ref[i],words[i]))
    check(sorted(v for v in words[:initial] if v!=0xffffffff)==list(range(2488)),"initial slots")
    i=initial
    visits=hits=entries=0
    while i<len(words):
        layer,n=divmod(words[i],256)
        check(layer==visits%40 and n in range(8,65,8) and i+n<len(words),"route shape")
        if words[i:i+n+1]!=ref[i:i+n+1]:
            print("route difference",visits//40,layer,list(ref[i:i+n+1]),list(words[i:i+n+1]),flush=True)
            raise RuntimeError("route mismatch")
        for e in words[i+1:i+n+1]:
            check(e>>8<=2488,"slot range")
            hits+=int(e>=256)
        visits+=1
        entries+=n
        i+=1+n
    check(len(ref)==i and visits%40==0,"route length")
    print("routes",visits,entries,hits,hashlib.sha256(data[:initial*4]).hexdigest(),
          hashlib.sha256(data[initial*4:]).hexdigest(),flush=True)
    return visits,entries,hits


def check_decay(state,log):
    words=memoryview(state["route_words"]).cast("I")
    i=40*256
    requests=hashlib.sha256(words[:i])
    misses=jobs=reads=payload=0
    hist=[]
    while i<len(words):
        layer,n=divmod(words[i],256)
        block=words[i+1:i+n+1]
        requests.update(bytes([layer,n]))
        requests.update(bytes(v&255 for v in block))
        freq={}
        for v in block:
            if v<256:
                freq[v]=freq.get(v,0)+1
        if freq:
            hist.append((len(freq),len(freq),sum(freq.values())))
            jobs+=len(freq)
            misses+=sum(freq.values())
            count=sum((r+1)//2 for r in freq.values())
            reads+=count
            payload+=count*(1677312 if layer<5 else 1939456)
        i+=1+n
    observed=[tuple(map(int,m)) for m in re.findall(rb"^ROWPOOL (\d+) (\d+) (\d+)$",log,re.M)]
    check(hist==observed,"grouped CPU work")
    state["demand"]=requests.hexdigest()
    print("demand",state["demand"],misses,jobs,reads,payload,flush=True)
    if os.getenv("STRATA_ROW_USAGE_REPLAY")=="1":
        replay_usage(state,log,jobs,reads,misses,payload)


def replay_usage(state,log,jobs,reads,misses,payload):
    from run import env
    words=memoryview(state["route_words"]).cast("I")
    steps=[tuple(map(int,m.split())) for m in re.findall(rb"^ROWRECENT (.+)$",log,re.M)]
    counts=list(map(int,re.findall(rb"^Q4 swaps (\d+)$",log,re.M)))
    moves=[tuple(map(int,m.split())) for m in re.findall(rb"^Q4 swap (.+)$",log,re.M)]
    p=40*256
    victims=list(map(int,re.findall(rb"^ROWVICTIM (\d+)$",log,re.M)))
    check(len(victims)==len(moves),"victim trace")
    data=bytearray(struct.pack("i",state["span"]))
    data.extend(words[:p].cast("B"))
    data.extend(struct.pack("i",len(steps)))
    group=index=0
    for i,(_,_,_,high,_,_,limit,_) in enumerate(steps):
        count=0
        if limit:
            count=counts[group]
            group+=1
        data.extend(struct.pack("iii",high,limit,count))
        for j,(layer,source,victim,slot,size) in enumerate(moves[index:index+count],index):
            data.extend(struct.pack("iiii",layer,source,victims[j]*256+victim,slot))
        index+=count
        start=p
        for layer in range(40):
            check(words[p]//256==layer,"replay layer")
            p+=1+words[p]%256
        data.extend(words[start:p].cast("B"))
    check(p==len(words) and index==len(moves) and group==len(counts),"replay coverage")
    verify()
    environment=env()
    if "scores" in state:
        environment["STRATA_ROW_MIXED_AUDIT"]="1"
        data.extend(state["scores"])
    result=subprocess.run([WORK/"usage_replay"],input=data,cwd=WORK,env=environment,
                          stdout=subprocess.PIPE,timeout=120,check=True)
    verify()
    if "scores" in state:
        line,raw=result.stdout.split(b"\n",1)
        fields=list(map(int,line.split()))
        check(len(raw)==81920 and len(fields)==14 and fields[:8]==[
            state["span"],0,misses,jobs,reads,payload,len(moves),sum(m[4] for m in moves)],"mixed replay")
        state["after"],state["scores"]=raw[:40960],raw[40960:]
        print("replayed",fields,"next",hashlib.sha256(raw).hexdigest(),flush=True)
        return
    rows=result.stdout.decode().splitlines()
    settings=[(state["span"],0)]
    check(len(rows)==len(settings),"replay settings")
    prior={
        "cc176cfce80861c0af97f23b48bdc5fcfbf2a7ddf2bca727da0d1efe8f729856":(51804,42101,44284,84070473728,5140,9784778752,"8124e3a34f979638643ad1e23a5c086067ba44343bf4518eb9aed9f6b6b23b39"),
        "b554faf3904e22575bc8c622f9405a4df1e363856bc06d4ef37a76096615247f":(298877,234261,246597,466486949888,4204,8015060992,"4c465800689176cd676c10be9ee24be354dd5c4aae76a59379aa0e6dc4274153"),
        "dcde19588f6a38217f436e2c42bc075d5b5f62291d7f2c794dd23fbdca44f272":(292933,229018,241218,457485660160,4288,8176140288,"b2a3cb084b37e0e653eeebeb183126d6087f1d8a54718ca461daa583780b38eb"),
    }[state["demand"]]
    if state["span"]==1: check(hashlib.sha256(words[40*256:].cast("B")).hexdigest()==prior[-1],"prior ordered slots")
    for setting,row in zip(settings,rows):
        span,delay,*fields=map(int,row.split())
        check((span,delay)==setting and len(fields)==12 and min(fields)>=0,"replay row")
        check(fields[6]<=fields[4] and fields[7]+fields[8]<=40*len(steps),"replay counters")
        if span==1:
            check(fields[:6]==[misses,jobs,reads,payload,len(moves),sum(m[4] for m in moves)]
                  and tuple(fields[:6])==prior[:-1] and fields[6]==0,"baseline")
        predicted={
            (51804, 1): [51804, 42101, 44284, 84070473728, 5140, 9784778752, 0, 4365, 3976, 11383, 5899128832, 5432416256],
            (51804, 35): [47347, 38332, 40394, 76719714304, 4556, 8637456384, 4299, 4976, 3397, 10886, 4333346816, 2465048576],
            (298877, 1): [298877, 234261, 246597, 466486949888, 4204, 8015060992, 0, 16037, 24806, 58791, 27505862656, 22972856320],
            (298877, 35): [291428, 227790, 240131, 453939873792, 4107, 7827982336, 3887, 16937, 24452, 58100, 24763105280, 19867760640],
            (292933, 1): [292933, 229018, 241218, 457485660160, 4288, 8176140288, 0, 17424, 24162, 58489, 25579642880, 20794847232],
            (292933, 35): [285449, 223564, 235398, 446240493568, 4270, 8141230080, 4080, 18543, 23517, 58069, 23405486080, 16609501184],
        }
        check(fields[:6]==[misses,jobs,reads,payload,len(moves),sum(m[4] for m in moves)]
              and fields==predicted[prior[0],span],"live work and size-group simulation")
        state["misses"]=misses
        print("cost",row,flush=True)


def held_requests():
    _,tok=regular()
    source=git(SOURCE,"show","HEAD:engine/sycl/src/prefill/prefill.cpp").decode()
    for label,begin,task in (
        ("cases",0,'Design a table of 80 distinct boundary tests for this C++ code. Write C++ initializer rows in the form {0, "short name", "expected result"}, numbered 0 through 79, in order. Give each test a concrete input condition. Include all rows.'),
        ("handoff",190000,'このコードを保守するチーム向けに、メモリの確保と解放、非同期処理、境界条件、障害時の挙動を調査する手順書を日本語で作成してください。各項目で確認する変数、想定される失敗、切り分けの方法を具体的に示してください。本文は2000字程度とし、抜粋から断定できない点を明記してください。')):
        start=tok.encode("<|im_start|>user\nReview this partial implementation.\n",parse_special=True)
        end=tok.encode("\nEnd of source.\n"+task+"\n<|im_end|>\n<|im_start|>assistant\n<think>\n",parse_special=True)
        ids=start+tok.encode(source[begin:begin+180000])[:32769-len(start)-len(end)]+end
        check(len(ids)==32769 and min(ids)>=0 and max(ids)<248320,"held prompt")
        wire=("GEN 12288 temperature=0 "+",".join(map(str,ids))+"\nQUIT\n").encode()
        yield label,wire


def held_metrics(log,d,windows,report):
    import math
    samples=[]
    for line in re.findall(rb"^ROWCOST (.+)$",log,re.M):
        t,h,a,b,c,delta=line.split()
        t,h=int(t),int(h)
        a,b,c,delta=map(float,(a,b,c,delta))
        check(1<=t<=8 and 0<=h<t and all(math.isfinite(x) and x>=0 for x in (a,b,c,delta))
              and 0<delta and a+b+c<=delta+0.00001,"clock fields")
        samples.append((t,h,delta))
    path=[(w,a) for w,a,_ in samples]
    total=sum(x[2] for x in samples)
    print("span",report,len(samples),round(total,4),d[4].decode(),hashlib.sha256(bytes(v for pair in path for v in pair)).hexdigest(),flush=True)
    check(len(samples)==int(d[10])//320-int(d[7]) and sum(a for w,a in path)==int(d[6]) and
          sum(w-1 for w,a in path)==int(d[7]) and abs(total/float(d[4])-1)<0.01,"clock totals")
    if report==2:
        check(path==[(w,a) for _,_,w,a,_ in windows],"clock replay")
    # Exclude the partial final window, even when it ends a full block.
    losses=[[],[]]
    cost=[]
    for i in range(16,len(samples)-16,16):
        def block(seq):
            return sum(t-1 for t,h,x in seq),sum(h for t,h,x in seq),sum(x for t,h,x in seq)
        t,h,_=block(samples[:i])
        rt,rh,elapsed=block(samples[i-16:i])
        nt,nh,actual=block(samples[i:i+16])
        check(min(t,rt,nt)>0,"empty history")
        for past,values,target in ((losses[0],(h/t,rh/rt),nh/nt),(losses[1],(h/i,rh/16),nh/16)):
            recent=sum(r[1]-r[0] for r in past[-8:])<0
            predicted=values[recent]
            past.append((abs(values[0]-target),abs(values[1]-target),abs(predicted-target),int(recent)))
        # Hold the service estimate fixed so only progress forecasts vary.
        cost.append(tuple(abs(elapsed/(16*(1+x))-actual/(16+nh)) for x in (h/i,rh/16,predicted)))
    for j,rows in enumerate([*losses,cost]):
        check(len(rows)>=4,"scored history")
        print("held",report,j,len(rows),sum(r[3] for r in rows) if j<2 else -1,
              *[round(sum(col)/len(rows),7) for col in list(zip(*rows))[:3]],flush=True)
    return path


def held_series(paths,baseline):
    from observe import DRAFT
    alt=DRAFT.with_name("incoai-c5a9152602.q4_0-selq4.pack")
    check(stamp(paths)==baseline,"existing assets")
    paths=[*paths,alt]
    baseline=stamp(paths)
    check(alt.stat().st_size==222655488 and digest(alt)=="a47a7908e320d86e8b3541710ffd02cb5bbde9e89783925cc45d2bc64049dbb2","IncoAI")
    requests=list(held_requests())
    check([hashlib.sha256(w).hexdigest() for _,w in requests]==[
        "77ef8a7c29d33b614f2b8f16eda9f89f6d02e4d3df24f40906b36a25097309c9",
        "f92b7015603ec63e2612bec15c4c79e3f30623b87eee3c9c502419368b774fad"],"held requests")
    configs={}
    outputs={}
    traces={}
    signatures={}
    for report,model in ((2,0),(2,2),(1,2),(1,0)):
        audit=report==2
        for label,wire in requests:
            verify()
            check(stamp(paths)==baseline,"held assets")
            print("held launch",report,model,label,hashlib.sha256(wire).hexdigest(),flush=True)
            state=dict(traces.get(label,{}))
            (_,tokens,drafts,total,gpu),hits=trial(PROFILE,wire,2447,4,swaps=16,pool_mode=4,
                confidence="0.4",reuse=True,readback=audit,pv=2 if audit else 1,chunk_case=2,
                loans=state,cap_ple=True,gate=2,report=report,words=2,upload=2,
                first_stage=2,extension=0,short=3,empty=7,server=(3,configs.setdefault(model,{}),alt if model else None,None,None,None))
            if audit:
                traces[label]={("trace",1):state["trace",1]}
            sha=hashlib.sha256(b",".join(tokens)).hexdigest()
            print("held result",report,model,label,len(tokens),sha,*map(int,drafts),hits,int(total),len(gpu),flush=True)
            if os.getenv("STRATA_ROW_CAP_CHECK")=="1":
                check((report,model,label)==(2,0,"cases") and len(tokens)==12288 and
                      sha=="5281e3aeabf1cf30b63afa73605b728e5cdd2791f2215c3e981c84f1d5745bdc","cap IDs")
                check(int(drafts[0])+len(gpu)==12288 and state["path"][-1]==(4,3),"cap work")
                verify()
                check(stamp(paths)==baseline,"cap assets")
                print("CAP PASS",flush=True)
                return
            check(b"248069" in tokens and 0<tokens.index(b"248069")<len(tokens)-1 and 1024<=len(tokens)<=12288,"thinking and answer")
            if label=="cases":
                check(hashlib.sha256(b",".join(tokens[:4096])).hexdigest()==
                      "5a3e16379937a1a49ad1c9df21c3b4095c0bee6d5fca74d0b142efce1cd0f6c2","prior prefix")
            check(outputs.setdefault(label,sha)==sha,"held token equality")
            sig=(state["path"],drafts,total,hits,len(gpu))
            check(signatures.setdefault((label,model),sig)==sig,"held repeated work")
    verify()
    check(stamp(paths)==baseline and all(len(c)==2 for c in configs.values()),"held settings")
    print("HELD PASS",flush=True)


def common_series(paths,baseline,summary,folder):
    config={}
    tasks=[("regular",regular()[0],"9b3a1eb322ee68b23b719413ead6962de3a8a4da319722b23886a732eba34f6a"),
           ("summary",summary.replace(b"GEN 32 ",b"GEN 4096 ",1),"f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415"),
           ("ja",regular(True)[0],"b98bd25e5f9f159a0fecc443df0be647ae337c2ad569f24b6a3791e4c3585d09")]
    hashes=["564fecb6c233ffb92588d1a977bf5f0e1ceb17817dcc044f626609b0c948a9de",
            "a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88",
            "885007b15ef04db56edf2119347a2395c8e3ffff94b251e82667cfa6c9aef256"]
    check([hashlib.sha256(w).hexdigest() for _,w,_ in tasks]==hashes,"common inputs")
    if os.getenv("STRATA_ROW_MIXED_AUDIT")=="1":
        import mixed
        check(os.getenv("STRATA_ROW_USAGE_REPLAY")=="1","mixed replay enabled")
        return mixed.run(sys.modules[__name__],tasks,paths,baseline,folder)
    states={label:{} for label,_,_ in tasks}
    alternate=None
    selector=os.getenv("STRATA_ROW_ALT")
    if selector=="1":
        from observe import DRAFT
        alternate=DRAFT.with_name("qwen4-35b-a3b-dflash2.q4_0.pack")
        check(alternate.stat().st_size==405419008 and
              digest(alternate)=="0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29","alternate")
        check(stamp(paths)==baseline,"prior assets")
        paths=[*paths,alternate]
        baseline=stamp(paths)
    compare_ordinal=os.getenv("STRATA_ROW_COMPARE_ORDINAL")=="1"
    compare_routes=os.getenv("STRATA_ROW_RECORD_ROUTES")=="1"
    check(not (compare_ordinal and compare_routes) and
          (not (compare_ordinal or compare_routes) or selector is None),"fixed selector")
    screen=os.getenv("STRATA_ROW_COMPARE_DECAY")=="1"
    check(not screen or (not compare_routes and not compare_ordinal and selector is None),"decay selector")
    demand={}
    replay=os.getenv("STRATA_ROW_USAGE_REPLAY")=="1"
    check(not replay or screen,"common replay")
    for code in ("89011010011001" if screen else "8C" if compare_routes else "8901101001" if compare_ordinal else "B" if selector in ("1","0") else "89AB0132120323103021"):
        label_id=int(code,16)
        adaptive=label_id%2 if screen else None
        arm=3 if screen or compare_ordinal or compare_routes else label_id%8
        trace=compare_routes and label_id>=12
        record_path=folder/"decisions" if (screen or compare_routes) and label_id>=8 else None
        # Keep the alternate-selector portability replay on its original path.
        ordinal=label_id%8 if compare_ordinal else (None if selector in ("1","0") else 1)
        audit=label_id>=8 and not trace
        for label,wire,expected in tasks:
            state=states[label].setdefault(adaptive,{}) if screen else states[label]
            verify()
            check(stamp(paths)==baseline,"assets")
            print("launch",label,label_id,"trace" if trace else "audit" if audit else "clean",flush=True)
            (_,tokens,drafts,total,gpu),hits=trial(PROFILE,wire,2447,4,swaps=96 if screen else 16,profile_swaps=screen and audit,profile_time=screen and audit,pool_mode=4,
                confidence="0.4",reuse=True,readback=audit,pv=2 if audit else 1,chunk_case=2,
                loans=state,cap_ple=True,gate=2,report=2 if audit else 1,words=2,upload=2,
                first_stage=2,extension=int(arm<3),short=3,empty=7,server=(arm,config,alternate,ordinal,record_path,adaptive))
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            print("sample",len(tokens),data,*map(int,drafts),hits,int(total),len(gpu),flush=True)
            if screen:
                current=(data,drafts,total,len(gpu),state["demand"])
                check(demand.setdefault(label,current)==current,"changed expert demand")
                if replay:
                    check(int(total)-hits==state["misses"],"repeated hits")
                elif not adaptive:
                    check(hits=={"regular":530276,"summary":917363,"ja":898685}[label],"reference hits")
            record=(data,drafts,hits,total,len(gpu))
            check(data==expected and state.setdefault(("record",arm),record)==record and
                  stamp(paths)==baseline,"prior IDs and repeated work")
    verify()
    check(len(config)==(4 if screen else 2 if compare_routes else 4 if compare_ordinal else 1 if selector in ("1","0") else 8),"arms")
    print("COMMON PASS",flush=True)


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
    mode=os.getenv("STRATA_ROW_CAPACITY")
    if mode=="common" and os.getenv("STRATA_ROW_HELD")=="1":
        return held_series(paths,baseline)
    if mode=="common":
        with tempfile.TemporaryDirectory(prefix="row-routes-") as folder:
            return common_series(paths,baseline,wire,Path(folder))
    reuse_series=os.getenv("STRATA_ROW_SERIES")=="reuse"
    pv_series=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="pv"
    if pv_series and mode=="check":
        verify()
        check(stamp(paths)==baseline,"audit assets")
        (slots,tokens,drafts,total,gpu),hits=trial(PROFILE,wire,2447,4,swaps=16,
            confidence="0.4",reuse=True,pv=2)
        data=hashlib.sha256(b",".join(tokens)).hexdigest()
        print("pv audit",slots,data,drafts,total,hits,len(gpu),flush=True)
        check(slots==2488 and data=="ffefb2b0a29d379c8a331efe2e2d47600b28891918f53c73f57367bacf588761"
              and drafts==[b"20",b"47"] and total==b"19200" and hits==10676 and gpu==list(range(1,14))
              and stamp(paths)==baseline,"audit parity")
        verify()
        print("PV PASS",flush=True)
        return
    if reuse_series and mode=="check":
        for kv in ("nvfp4","int8"):
            reference=None
            for reuse in (False,True):
                verify()
                check(stamp(paths)==baseline,"assets")
                print("checking",kv,reuse,flush=True)
                (slots,tokens,drafts,total,gpu),hits=trial(PROFILE,wire,2447,4,swaps=16,
                    confidence="0.4",reuse=reuse,readback=True,kv=kv)
                result=(hashlib.sha256(b",".join(tokens)).hexdigest(),drafts,total,hits,len(gpu))
                print("audit",result,flush=True)
                check(slots==2488 and gpu==list(range(1,len(gpu)+1)) and stamp(paths)==baseline,"audit")
                if not reuse:
                    reference=result
                check(reference==result,"readback parity")
        verify()
        print("READBACK PASS",flush=True)
        return
    if mode in ("summary","regular"):
        if mode=="summary":
            wire=wire.replace(b"GEN 32 ",b"GEN 4096 ",1)
            check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","long")
            order=[(int(a),"0.4",i<3,3<=i<7) for i,a in enumerate("123012301233210")]
        else:
            wire,tok=regular()
            check(hashlib.sha256(wire).hexdigest()=="564fecb6c233ffb92588d1a977bf5f0e1ceb17817dcc044f626609b0c948a9de","regular")
            intervals=[4,3,2,1]
            order=[(v,"0.4",False,i<len(intervals)) for i,v in enumerate(intervals+intervals+intervals[::-1])]
        dynamic=os.getenv("STRATA_ROW_SERIES")=="policy"
        if reuse_series:
            order=[(int(v),"0.4",False,i<2) for i,v in enumerate("010110")]
        repeat=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="decode"
        if repeat:
            check(mode=="regular","repeat workload")
            order=[(int(v),"0.4",False,i<2) for i,v in enumerate("1010010110")]
        tagging=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="spans"
        if tagging or pv_series:
            check(mode=="regular" or pv_series,"tag workload")
            order=[(int(v),"0.4",False,i<4) for i,v in enumerate("01100110")]
        localize=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="ple-boundary"
        keep=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="keep"
        short=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="short"
        column_test=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="column-recheck"
        empty_test=reuse_series and os.getenv("STRATA_ROW_REPEAT")=="empty"
        short=short or column_test or empty_test
        reports=short or keep or (reuse_series and os.getenv("STRATA_ROW_REPEAT")=="first")
        gate_trial=reports or (reuse_series and os.getenv("STRATA_ROW_REPEAT")=="gate")
        chunks=gate_trial or localize or (reuse_series and os.getenv("STRATA_ROW_REPEAT") in ("chunks","matched"))
        if chunks:
            loans={}
            order=[(int(v),"0.4",False,False) for v in "345"+"012120201210102021"]
            if localize:
                check(mode=="regular" and not dynamic,"localization workload")
                order=[(int(v),"0.4",False,False) for v in "458854"]
            if os.getenv("STRATA_ROW_REPEAT")=="matched":
                order=[(int(v),"0.4",False,False) for v in (("345" if mode=="summary" else "")+"012120201210102021")]
            if gate_trial:
                order=[(int(v),"0.4",False,False) for v in "345012120201210102021"]
            if reports:
                order=[(int(v),"0.4",False,False) for v in "456"+"012120201210102021"]
            if keep:
                order=[(int(v),"0.4",False,False) for v in "45"+"01101001"]
            if short:
                order=[(int(v),"0.4",False,4<=i<12) for i,v in enumerate("4567"+"01233210"+"0132120323103021")]
            if column_test:
                order=[(int(v),"0.4",False,2<=i<6) for i,v in enumerate("45"+"0110"+"011010011001")]
            if empty_test:
                clean="01726354"+"45362710"+"43562017"+"71026534"
                order=[(v,"0.4",False,8<=i<12) for i,v in enumerate(
                    list(range(8,16))+list(map(int,"0770"+clean)))]
        if dynamic:
            arms=[0,1,2,3,4]
            order=[(arm,"0.4",False,i<len(arms)) for i,arm in enumerate(arms+arms+arms[::-1])]
        expected={}
        reference=None
        for ordinal,(arm,conf,audit,profile_time) in enumerate(order):
            verify()
            check(stamp(paths)==baseline,"assets")
            print("launch",mode,arm,"audit" if audit or (chunks and arm>=(8 if empty_test else 4 if reports else 3)) else "profile" if profile_time else "clean",flush=True)
            cap=96 if mode=="regular" else 16
            interval=arm if mode=="regular" else 4
            if dynamic:
                interval,cap=(4,16) if arm==0 else (1,96)
            if reuse_series:
                interval,cap=(1,96) if mode=="regular" else (4,16)
            (slots,tokens,drafts,total,gpu),count=trial(PROFILE,wire,2447,interval,audit,swaps=cap,
                pool_mode=4 if empty_test else 4*(arm%2) if column_test else 0 if reuse_series or dynamic or mode=="regular" else arm,
                policy=arm if dynamic and arm in (1,2,3) else 0,
                profile_swaps=not reuse_series and (dynamic or mode=="regular") and profile_time,
                profile_time=profile_time and (short or repeat or not reuse_series),confidence=conf,
                reuse=chunks or pv_series or (reuse_series and arm==1),readback=chunks and arm>=(8 if empty_test else 4 if reports else 3),
                clock=reuse_series and not short and not repeat and not tagging and not pv_series and profile_time,
                spans=1+ordinal//2 if (tagging or pv_series) and profile_time else 0,
                pv=(2 if arm>=(8 if empty_test else 4 if reports else 3) else 1) if chunks else arm if pv_series else None,
                chunk_case=2 if gate_trial else arm%3 if chunks else None,loans=loans if chunks else None,
                cap_ple=gate_trial or (localize and arm==8),gate=2 if reports else arm%3 if gate_trial else None,
                report=(2 if arm>=(8 if empty_test else 4) else 1) if reports else None,
                words=2 if reports else None,upload=2 if reports else None,
                first_stage=2 if short or keep else arm%4 if reports else None,
                extension=int(mode=="summary") if short else arm%4 if keep else None,
                empty=arm%8 if empty_test else None,short=3 if empty_test or column_test else arm%4 if short else None)
            data=hashlib.sha256(b",".join(tokens)).hexdigest()
            if reference is None:
                reference=tokens
            common=next((i for i,(x,y) in enumerate(zip(tokens,reference)) if x!=y),
                        min(len(tokens),len(reference)))
            boundary=tokens.index(b"248069") if b"248069" in tokens else -1
            print("sample",len(tokens),data,*map(int,drafts),count,int(total),len(gpu),common,boundary,flush=True)
            record=(data,drafts,count,total,len(gpu))
            check(stamp(paths)==baseline and expected.setdefault((conf,cap,interval,arm%4 if keep else arm if dynamic or localize else 0),record)==record,"repeat or assets")
            if localize and arm in (5,8):
                check(0<count<int(total) and len(gpu)>1,"replay work")
                if arm==5:
                    check(record==("2d3b171ede54a6a996df1e2f087a4d0dc420db1c4d88c90445c95baad683935c",
                                   [b"1569",b"1591"],536955,b"585280",238),"prior router result")
            elif short and mode=="summary":
                check(record==("f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415",
                               [b"1784",b"2718"],917363,b"1224640",1109),"summary keep")
                continue
            elif keep and arm%4:
                check(tokens==reference and (mode=="summary" or len(tokens)==1805),"keep IDs")
                continue
            elif reuse_series:
                check(count==(534992 if mode=="regular" else 894297),"fixed placement")
            if dynamic:
                if arm==0:
                    check(count==(894297 if mode=="summary" else 367600),"fixed slow")
                if mode=="regular" and arm==4:
                    check(count==534992,"fixed fast")
            if mode=="summary":
                check(record==("f48aa02018febb951c8ca7ded301b94a3f2237f16e49bf77be519a21e90c8415",
                               [b"1764",b"2600"],count if dynamic else 894297,b"1193280",1129),"workload")
            else:
                check(len(tokens)>=1024 and tokens.count(b"248069")==1 and 0<boundary<len(tokens)-2,"thinking")
                check((localize and arm in (5,8)) or record==("9b3a1eb322ee68b23b719413ead6962de3a8a4da319722b23886a732eba34f6a",
                               [b"1570",b"1584"],509070 if not dynamic and interval==4 else count,b"582080",235),"regular work")
                end,=tok.encode("<|im_end|>",parse_special=True)
                check(int(tokens[-1])==end and tokens.count(str(end).encode())==1,"terminal marker")
                answer=tok.decode(list(map(int,tokens[boundary+1:-1]))).strip()
                rows=[s.strip() for s in answer.splitlines()]
                good=rows==[f'case {i}: return "expert_{i}";' for i in range(128)]
                print("answer",good,len(rows),hashlib.sha256(answer.encode()).hexdigest(),flush=True)
                check(good and hashlib.sha256(answer.encode()).hexdigest()==
                      "741ef90607688b2c4f53a7c4fc42cfeea4ae219256f3e15f18049618bb185957","exact answer")
        verify()
        print("POOL SERIES PASS",flush=True)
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
