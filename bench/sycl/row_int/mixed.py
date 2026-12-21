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


def cost_report(position,data,log,observe,series):
    d=re.findall(rb"^DONE .+$",data,re.M)[0].split()
    rows=re.findall(rb"^ROWCOST (.+)$",log,re.M)
    if not observe:
        check(not rows,"cost observer leak")
        return
    n=int(re.findall(rb"^ROWAUTO (\d+) ",log,re.M)[0])
    check(len(rows)==n,"cost coverage")
    history=[]
    work=[]
    bins={}
    elapsed=0.
    tail=n+int(d[6])-int(d[1])
    check(tail in (0,1),"terminal correction")
    for i,line in enumerate(rows):
        t,h,*parts=line.split()
        t,h=int(t),int(h)
        run,commit,post,total,wait,pool,plan,act,jobs,cpu,first,spin=map(float,parts[:-4])
        misses,entries,hits,signals=map(int,parts[-4:])
        check(0<=h<t<=8 and run>0 and commit>=0 and post>=0 and
              total+0.000003>=run+commit+post,"time decomposition")
        check(0<=first<=wait and wait+pool<=run+0.000003 and
              min(plan,act,jobs,cpu,spin)>=0 and plan+act+jobs+cpu<=pool+0.000003,
              ("nested clocks",line))
        check(0<=misses<=entries<=320*t and entries+hits==320*t and
              signals in (40,80),("layer work",line))
        elapsed+=total
        progress=1+h-(tail if i+1==n else 0)
        check(0<=progress<=t,"progress")
        history.append((h,t-1))
        work.append((t,h,misses,entries,hits,signals))
        values=(1,progress,misses,entries,hits,signals,run,wait,pool,plan,act,jobs,cpu,first,spin,total)
        sums=bins.setdefault(t,[0]*len(values))
        for j,value in enumerate(values):
            sums[j]+=value
    residual=float(d[4])-elapsed
    check(-0.06<=residual<=0.01*float(d[4]) and
          tuple(map(sum,zip(*history)))==(int(d[6]),int(d[7])) and
          sum(v[4] for v in work)==int(d[9]) and
          series.setdefault(position,work)==work,"cost accounting")
    print("residual",position,round(residual,4))
    for key,sums in sorted(bins.items()):
        print("wall",position,key,*(round(x,4) for x in sums),flush=True)


def measure(arm,position,label,expected,data,log,begin,first,done):
    line,=re.findall(rb"^DONE .+$",data,re.M)
    d=line.split()
    tokens=re.findall(rb"^T (\d+)$",data,re.M)
    hits=((530276,881228,957492,524499),(534733,889586,964722,528966))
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
    print("clean",int(b"ROWCOST " in log),position,label,float(d[3]),float(d[4]),round(first-begin,6),
          round(done-first,6),int(d[9]),flush=True)


def run(api,tasks,paths,baseline,folder):
    def timeout(*_):
        raise TimeoutError("mixed request")
    prior=signal.signal(signal.SIGALRM,timeout)
    references={label:{} for label,_,_ in tasks}
    try:
        clean=os.getenv("STRATA_ROW_MIXED_SPEED")=="1"
        configs={}
        series={}
        for arm in ((0,1,1,0) if clean else (0,1)):
            api.verify()
            check(stamp(paths)==baseline,"assets")
            route=None if clean else folder/"decisions"
            state={"span":35 if arm else 1,"scores":bytes(40960),"captures":[]}
            args,child=api.trial(api.PROFILE,tasks[0][1],2447,4,swaps=96,profile_swaps=not clean,
                profile_time=not clean,pool_mode=4,confidence="0.4",reuse=True,readback=not clean,pv=1 if clean else 2,
                chunk_case=2,loans={},cap_ple=True,gate=2,report=1 if clean else 2,words=2,upload=2,
                first_stage=2,extension=0,short=3,empty=7,server=(3,configs,None,1,route,arm),launch_only=True)
            check(child.get("STRATA_ROW_GROUPED_SLOTS")== (None if arm or clean else "0"),"selector")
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
                    for position,index in enumerate((0,1,2,0)):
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
                        if clean:
                            measure(1,position,label,expected,data,err,begin,first,done)
                            cost_report(position,data,err,arm,series)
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
    print("MIXED PASS",flush=True)
