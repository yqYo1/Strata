"""Validate serial row-v1 request transitions in one persistent server."""
import hashlib
import os
import re
import signal
import subprocess
import tempfile
import time
from capture import SOURCE, check
from sweep import stamp


def audit(api, state, route, label, expected, data, log, reference):
    done,=re.findall(rb"^DONE .+$",data,re.M)
    d=done.split()
    tokens=re.findall(rb"^T (\d+)$",data,re.M)
    ids=hashlib.sha256(b",".join(tokens)).hexdigest()
    windows=[tuple(map(int,m)) for m in re.findall(
        rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) accepted=(\d+) committed=(\d+)$",log,re.M)]
    print("reply",label,ids,done,len(windows),flush=True)
    check(int(d[1])==len(tokens) and d[2]==d[14]==b"32769" and d[8]==b"0"
          and d[5] in (b"stop",b"length") and re.findall(rb"^REUSED .+$",data,re.M)==[b"REUSED 0"],"prompt")
    check(b"ROWCOPY checked=19524485120\n" in log and
          b"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk=4096 slots=1206 capacity=2296516608 refilled=1206\n" in log,
          "prompt loan and byte check")
    api.compare_chunks(log,1,reference)
    first,changed=map(int,re.findall(rb"^ROWOWNERS (\d+) (\d+)$",log,re.M)[0])
    check(first==1282 and 0<=changed<=first,"owner range")
    visits,total,hits=api.decode_route_check(route,state)
    check((visits,total,hits)==(40*len(windows),int(d[10]),int(d[9])),"decoded route")
    initial=state["route_words"][:40960]
    startup=state.setdefault("startup",initial)
    owners=lambda raw:{slot:i for i,slot in enumerate(memoryview(raw).cast("i")) if 0<=slot<first}
    old,current=owners(startup),owners(initial)
    check(changed==sum(old[i]!=current[i] for i in range(first)),"changed owners")
    print("ownership",first,changed,flush=True)
    emitted=accepted=offered=0
    for i,(pos,n,width,a,c) in enumerate(windows):
        check(pos==32768+emitted and n==emitted and 0<=a<width<=8 and
              (c==a+1 or (i+1==len(windows) and c==a)),"committed prefix")
        emitted+=c
        accepted+=a
        offered+=width-1
    check((emitted,accepted,offered)==(len(tokens),int(d[6]),int(d[7])),"draft totals")
    api.verify_policy(log,windows,3,len(windows),2,{})
    steps=[tuple(map(int,v.split())) for v in re.findall(rb"^ROWRECENT (.+)$",log,re.M)]
    decay=[(int(i),float(v)) for i,v in re.findall(rb"^ROWDECAY (\d+) ([.\d]+)$",log,re.M)]
    check(decay==[(i,0.98 if i>=16 and not high else 0.7)
                  for i,_,_,high,_,_,limit,_ in steps if limit],"usage policy")
    counts=list(map(int,re.findall(rb"^Q4 swaps (\d+)$",log,re.M)))
    applied=int(re.findall(rb"^Q4 decode exchange slots=(\d+).+$",log,re.M)[0])
    pending=sum(counts)-applied
    check(pending==0 or pending==counts[-1]>0,"pending tail")
    tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",log,re.M)
    print("publication",applied,pending,len(tables),flush=True)
    check(set(tables)=={(b"10240",b"2488")} and
          len(tables)==sum(c>0 for c in counts)-(pending>0)+state.get("tail",0),"publication coverage")
    state["tail"]=int(pending>0)
    gpu=list(map(int,re.findall(rb"^ROWGPU visits=(\d+) groups=\d+$",log,re.M)))
    rows=list(map(int,re.findall(rb"^ROWPACK (\d+)$",log,re.M)))
    base=state.get("visits",0)
    check(gpu==list(range(base+1,base+len(windows)+1)) and len(rows)==len(gpu)
          and rows[-1]==state.get("hits",0)+hits,"device counters")
    state.update(visits=gpu[-1],hits=rows[-1])
    state["captures"].append((state.pop("route_words"),log))
    check(ids==expected and reference.setdefault("drafts",windows)==windows,"IDs and draft decisions")


def measure(arm,position,label,expected,data,log,begin,first,done):
    line,=re.findall(rb"^DONE .+$",data,re.M)
    d=line.split()
    tokens=re.findall(rb"^T (\d+)$",data,re.M)
    hits=((530276,881228,957492,524499),(534733,889586,964722,528966))
    if os.getenv("STRATA_ROW_PAIRED_TRIAL")=="1": hits=(hits[1],hits[1])
    drafts={"regular":(1570,1584,582080),"summary":(1784,2718,1224640),"ja":(1653,2608,1199040)}
    digest=hashlib.sha256(b",".join(tokens)).hexdigest()
    check(digest==expected and len(tokens)==int(d[1]) and d[5]==b"stop" and
          d[2]==d[14]==b"32769" and d[8]==b"0" and int(d[9])==hits[arm][position] and
          tuple(int(d[j]) for j in (6,7,10))==drafts[label],"prior reply and work")
    check(re.findall(rb"^REUSED .+$",data,re.M)==[b"REUSED 0"] and
          b"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk=4096 slots=1206 capacity=2296516608 refilled=1206\n" in log,
          "fresh loan")
    check(not re.search(rb"^(ROWTRACE |ROWCOPY |ROWRECENT |ROWPOOL |Q4 residency checked |ROWPACK |ROWVICTIM )",log,re.M),"audit leakage")
    check(begin<first<done and float(d[3])>0 and float(d[4])>0,"timing")
    print("clean",arm,position,label,float(d[3]),float(d[4]),round(first-begin,6),
          round(done-first,6),int(d[9]),flush=True)


def check_first(api,ref,route,data):
    raw=route.read_bytes()
    check(40960<len(raw)<=4*(1<<21),"record size")
    init=hashlib.sha256(raw[:40960]).hexdigest()
    decisions=hashlib.sha256(raw[40960:]).hexdigest()
    tokens=re.findall(rb"^T (\d+)$",data,re.M)
    digest=hashlib.sha256(b",".join(tokens)).hexdigest()
    print("first",digest,init,decisions,re.findall(rb"^DONE .+$",data,re.M),flush=True)
    if (init!="49ce31d7a9e77001c34cb7310d5232382689fbbb1e984425d375b521fe25ef61" or
        decisions!="e0b0054cae8fe051d188098a416fb8bbf5f5d6f19e55b32c249f182fd55aa613"):
        from pathlib import Path
        saved=Path(tempfile.mkdtemp(prefix="strata-row-divergence-"))
        print("difference",saved,flush=True)
        for name,content in (("original",ref.get("route_words",b"")),("observed",raw)):
            if content:
                (saved/name).write_bytes(content)
                print(name,len(content),hashlib.sha256(content).hexdigest(),flush=True)
        if "route_words" in ref:
            old=memoryview(ref["route_words"]).cast("I")
            new=memoryview(raw).cast("I")
            print("initial changes",sum(a!=b for a,b in zip(old[:10240],new[:10240])))
            i=10240
            for visit in range(9400):
                if i>=min(len(old),len(new)) or old[i]!=new[i]:
                    print("width change",visit,flush=True)
                    break
                n=old[i]%256
                a,b=old[i+1:i+1+n],new[i+1:i+1+n]
                if a!=b:
                    print("first changed IDs or slots",visit//40,visit%40,list(a),list(b),flush=True)
                    break
                i+=n+1
        raise RuntimeError("ordered routes changed")
    check(api.decode_route_check(route,ref)==(9400,582080,534733),"baseline work")


def run(api,tasks,paths,baseline,folder):
    def timeout(*_):
        raise TimeoutError("mixed request")
    prior=signal.signal(signal.SIGALRM,timeout)
    references={label:{} for label,_,_ in tasks}
    captures=set()
    trial=os.getenv("STRATA_ROW_PAIRED_TRIAL")=="1"
    try:
        clean=os.getenv("STRATA_ROW_MIXED_SPEED")=="1"
        configs={}
        replay={}
        check(clean and trial,'first route audit')
        for arm in ((0,1,1,0,1,0,0,1) if clean else (0,1)):
            api.verify()
            check(stamp(paths)==baseline,"assets")
            route=folder/"decisions"
            state={"span":35 if trial or arm else 1,"scores":bytes(40960),"captures":[]}
            args,child=api.trial(api.PROFILE,tasks[0][1],2447,4,swaps=96,profile_swaps=not clean,
                profile_time=not clean,pool_mode=4,confidence="0.4",reuse=True,readback=not clean,pv=1 if clean else 2,
                chunk_case=2,loans={},cap_ple=True,gate=2,report=1 if clean else 2,words=2,upload=2,
                first_stage=2,extension=0,short=3,empty=7,server=(3,configs,None,1,None,arm),launch_only=True)
            check(child.get("STRATA_ROW_GROUPED_SLOTS")== (None if trial or arm else "0"),"selector")
            check(child.get("STRATA_ROW_PAIRED_GATE")==("1" if trial and arm else None),"gate selector")
            child["STRATA_ROW_ROUTE_FILE"]=str(route)
            start=int(time.time())
            with tempfile.TemporaryFile() as log:
                p=subprocess.Popen(args,env=child,cwd=SOURCE/"terminal",stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,stderr=log)
                offset=0
                try:
                    signal.alarm(540)
                    for line in p.stdout:
                        if line.startswith(b"READY "): break
                    else: raise RuntimeError("no READY")
                    for position,index in enumerate((0,)):
                        label,wire,expected=tasks[index]
                        print("launch",arm,label,p.pid,flush=True)
                        signal.alarm(540)
                        first=done=None
                        begin=time.monotonic()
                        p.stdin.write(wire.removesuffix(b"QUIT\n"))
                        p.stdin.flush()
                        data=bytearray()
                        for line in p.stdout:
                            if line==b"ROWEND\n": break
                            if line.startswith(b"T ") and first is None: first=time.monotonic()
                            if line.startswith(b"DONE "): done=time.monotonic()
                            data.extend(line)
                            check(not line.startswith(b"ERR ") and len(data)<1<<22,"response")
                        else: raise RuntimeError(("no ROWEND",data[-300:]))
                        end=log.tell()
                        check(0<end-offset<1<<24,"log size")
                        err=os.pread(log.fileno(),end-offset,offset)
                        offset=end
                        check(not re.search(rb"validation.*error|checksum mismatch|device lost",err,re.I),"engine")
                        paired=set(map(int,re.findall(rb"^ROWPAIRED (\d+)$",err,re.M)))
                        if trial and arm and not clean:
                            captures.update(paired)
                        else:
                            check(not paired,"unexpected pairing trace")
                        if clean:
                            check_first(api,replay,route,data)
                            measure(arm,position,label,expected,data,err,begin,first,done)
                        else:
                            audit(api,state,route,label,expected,data,err,references[label])
                    p.stdin.write(b"QUIT\n")
                    p.stdin.close()
                    check(p.wait(timeout=60)==0,"server exit")
                except BaseException:
                    print("failure",os.pread(log.fileno(),2000,max(0,log.tell()-2000)),flush=True)
                    raise
                finally:
                    signal.alarm(0)
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=30)
                    p.stdout.close()
                    p.stdin.close()
                    journal=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
                    check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",journal,re.I),"driver")
            api.verify()
            check(stamp(paths)==baseline,"assets")
            for words,err in state.pop("captures"):
                check(words[:40960]==state.get("after",state["startup"]),"prior pending exchanges and prompt refill")
                state["route_words"]=words
                api.check_decay(state,err)
            api.verify()
    finally:
        signal.signal(signal.SIGALRM,prior)
    if trial and not clean:
        check(captures=={2,3},"paired gate captures")
    print("MIXED PASS",flush=True)
