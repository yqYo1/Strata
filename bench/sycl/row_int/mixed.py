"""Validate serial row-v1 request transitions in one persistent server."""
import hashlib
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from capture import SOURCE, check
from sweep import stamp


def marginal(log,windows,reference):
    rows=[tuple(map(int,m.split())) for m in re.findall(rb"^ROWSECOND (.+)$",log,re.M)]
    check([r[0] for r in rows]==[i for i,(_,n,w,a,c) in enumerate(windows,1)
                                if w>=2 and n<=4093 and (a==0 or c>=2)],"bonus coverage")
    check(reference.setdefault("bonus",rows)==rows,"bonus repeat")
    groups=[[],[],[]]
    for i,w,h,forced,second in rows:
        check((w,h)==windows[i-1][2:4] and forced in (0,1) and (not forced or w==2)
              and 0<=second<=int(h>0) and (w==2 or second==int(h>=2)),"second hit")
        groups[2 if w>2 else forced].append((int(h>0),second))
    for j,group in enumerate(groups):
        if not group:
            print("bonus",j,0,flush=True)
            continue
        first,second=zip(*group)
        print("bonus",j,len(group),sum(first),sum(second),flush=True)
        if len(group)<=20:
            continue
        for k,values in enumerate((first,second)):
            errors=[0.]*3
            ema=sum(values[:20])/20
            total=sum(values[:20])
            for i in range(20,len(values)):
                recent=sum(values[i-20:i])/20
                ema=0.7*ema+0.3*recent
                for r,prob in enumerate((total/i,recent,ema)):
                    errors[r]+=(prob-values[i])**2
                total+=values[i]
            print("brier",j,k,len(values)-20,*[round(e/(len(values)-20),6) for e in errors],flush=True)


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
    marginal(log,windows,reference)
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


def host_snapshot(pid):
    """Read Linux counters without stopping the engine or touching its affinity."""
    started=time.monotonic_ns()
    proc=Path("/proc")/str(pid)
    # Fields after comm begin at state (3). minflt and majflt are 10 and 12.
    fields=(proc/"stat").read_text().rsplit(")",1)[1].split()
    faults=(int(fields[7]),int(fields[9]))
    counters={}
    for directory in (proc/"task").iterdir():
        try:
            name=(directory/"comm").read_text().strip()
        except FileNotFoundError:
            continue  # transient exchange thread
        if directory.name==str(pid):
            name="request"
        elif not name.startswith("strata-pool-"):
            continue
        check(name not in counters,"duplicate pool name")
        run,delay,slices=map(int,(directory/"schedstat").read_text().split())
        counters[name]=(directory.name,run,delay,slices)
    check(set(counters)=={"request",*(f"strata-pool-{i}" for i in range(5))},"pool coverage")
    return faults,counters,time.monotonic_ns()-started


def host_report(position,before,after,seconds):
    faults=[b-a for a,b in zip(before[0],after[0])]
    check(min(faults)>=0,"process counter regression")
    print("host",position,*faults,before[2],after[2],flush=True)
    check(before[2]+after[2]<seconds*1e7,"host read cost above 1%")
    for name,old in sorted(before[1].items()):
        new=after[1][name]
        delta=[b-a for a,b in zip(old[1:],new[1:])]
        check(old[0]==new[0] and min(delta)>=0,"thread identity or counter regression")
        print("sched",position,name,*delta,flush=True)


def probe_check(api,record,route,data,log,position,full,arm):
    """Compare one post-selection readback against the original greedy trace."""
    ids=re.findall(rb"^T (\d+)$",data,re.M)
    check(len(ids)>99,"prefix length")
    raw=route.read_bytes()
    if full:
        windows=[tuple(map(int,m)) for m in re.findall(
            rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) accepted=(\d+) committed=(\d+)$",log,re.M)]
        lp=re.findall(rb"^LP (.+)$",data,re.M)
        check(len(lp)==len(ids)==sum(w[4] for w in windows),"logit coverage")
        j,=[i for i,w in enumerate(windows) if w[1]<=99<w[1]+w[4]]
        end=40960+160*sum(1+8*w[2] for w in windows[:j+1])
        _,first,other=lp[99].split()
        best,x=first.split(b":")
        runner,y=other.split(b":")
        check(best==ids[99] and best!=runner and float(x)>float(y),"rank")
        expected=(windows[j][2],99-windows[j][1],best,runner)
        check(record.setdefault("expected",expected)==expected and
              record.setdefault("lp",lp[99])==lp[99],"LP repeat")
        record["gap"]=float(x)-float(y)
        if not arm:
            check(b"ROWPREFIX " not in log,"unexpected probe")
            visits,entries,hits=api.decode_route_check(route,{})
            check(visits==40*len(windows) and entries==sum(w[2]*320 for w in windows),"full routes")
            record["prefix"]=raw[:end]
            return
        check(end==len(raw),"bounded length")
    row,=re.findall(rb"^ROWPREFIX (.+)$",log,re.M)
    width,index,chosen,best,x,runner,y=row.split()
    gap=float.fromhex(x.decode())-float.fromhex(y.decode())
    print("capture",position,len(raw),hashlib.sha256(raw).hexdigest(),row.decode(),
          hashlib.sha256(b",".join(ids[:100])).hexdigest(),flush=True)
    check(chosen==best==ids[99] and runner!=best and gap>0,"greedy winner")
    if full:
        check(expected==(int(width),int(index),best,runner) and
              abs(gap-record["gap"])<=1.01e-6,"reference scores")
        check(record["prefix"]==raw,"reference routes")
    api.decode_route_check(route,record)


def diagnose(arm,expected,data,log,reference):
    ids=re.findall(rb"^T (\d+)$",data,re.M)
    d,=re.findall(rb"^DONE .+$",data,re.M)
    print("diagnostic",arm,hashlib.sha256(b",".join(ids)).hexdigest(),d,flush=True)
    d=d.split()
    check(hashlib.sha256(b",".join(ids)).hexdigest()==expected and len(ids)==int(d[1])
          and d[2]==d[14]==b"32769" and d[8]==b"0" and d[5]==b"stop","reply")
    tokens=list(map(int,ids))
    raw=re.findall(rb"^ROWDECISION (.+)$",log,re.M)
    check(raw and b"ROWRECENT " not in log and b"ROWTHREE " not in log,"capture")
    offered=accepted=0
    history=[]
    closest=[]
    for i,line in enumerate(raw):
        fields=line.split()
        w,start,high,chosen,width,hits,forced=map(int,fields[:7])
        proposals=list(map(int,fields[7::2]))
        probs=[float.fromhex(v.decode()) for v in fields[8::2]]
        check(len(fields)==21 and w==i and start==i+accepted and 0<=hits<width<=8
              and all(0<=p<=1 for p in probs),("record",i,line))
        recent=history[-16:]
        h=sum(v[4] for v in recent)
        a=sum(v[3]-1 for v in recent)
        check(high==int(i>=8 and h>=4*len(recent) and 20*h>=17*a),"high")
        if not i:
            check((width,hits,forced)==(1,0,0),"first")
        else:
            chain=1.
            predicted=1
            for j,p in enumerate(probs):
                chain*=p
                closest.append((abs(chain-0.4),i,j,chain))
                if chain<0.4:
                    break
                predicted+=1
            check(chosen==predicted and forced==int(not high and predicted==1)
                  and width==chosen+forced,("decision",i,line,predicted))
        check(proposals[:hits]==tokens[start:start+hits],"accepted prefix")
        if hits<width-1 and start+hits<len(tokens):
            check(proposals[hits]!=tokens[start+hits],("rejected",i))
        history.append((start,high,chosen,width,hits,forced,proposals,probs))
        offered+=width-1
        accepted+=hits
    check((accepted,offered,320*(offered+len(raw)))==(int(d[6]),int(d[7]),int(d[10]))
          and len(raw)+accepted in (len(ids),len(ids)+1),"totals")
    # Value of a hypothetical second proposal. Use future IDs only
    # for retrospective scoring. Features use verified prefixes only.
    counts=[[0,0] for _ in range(9)]
    score=[[0,0,0.,0,0] for _ in counts]
    run=0
    for start,high,chosen,width,hits,forced,proposals,_ in history[1:-1]:
        if chosen==2 and start+1<len(tokens):
            label=int(proposals[:2]==tokens[start:start+2])
            check((proposals[0]==tokens[start])==(hits==1),"first label")
            for j,c in enumerate(counts):
                if counts[0][0]>=20:
                    use=c if run>=j and c[0]>=12 else counts[0]
                    pred=use[1]/use[0]
                    r=score[j]
                    r[0]+=1
                    r[1]+=label
                    r[2]+=(pred-label)**2
                    if pred>=0.34:
                        r[3]+=1
                        r[4]+=label
            for j,c in enumerate(counts):
                if run>=j:
                    c[0]+=1
                    c[1]+=label
        run=run+1 if hits>=1 else 0
    for j,(c,r) in enumerate(zip(counts,score)):
        print("streak",j,*c,r[0],r[1],round(r[2]/max(1,r[0]),6),r[3],r[4],flush=True)
    prev=reference.setdefault("history",history)
    print("boundary",arm,len(raw),hashlib.sha256(b"\n".join(raw)).hexdigest(),min(closest),flush=True)
    for label,sub in (("prob",slice(7,8)),("ids",slice(6,7)),("work",slice(0,6))):
        diff=[i for i,(x,y) in enumerate(zip(prev,history)) if x[sub]!=y[sub]]
        if diff:
            k=diff[0]
            print("diff",label,len(diff),k,prev[k],history[k],flush=True)


def measure(selector,position,label,expected,data,log,begin,first,done,arm):
    line,=re.findall(rb"^DONE .+$",data,re.M)
    d=line.split()
    tokens=re.findall(rb"^T (\d+)$",data,re.M)
    hits=((530276,881228,957492,524499),(534733,889586,964722,528966))
    drafts={"regular":(1570,1584,582080),"summary":(1784,2718,1224640),"ja":(1653,2608,1199040)}
    digest=hashlib.sha256(b",".join(tokens)).hexdigest()
    print("result",arm,position,digest,line,flush=True)
    check(digest==expected and len(tokens)==int(d[1]) and d[5]==b"stop" and
          d[2]==d[14]==b"32769" and d[8]==b"0" and int(d[9])==hits[selector][position] and
          tuple(int(d[j]) for j in (6,7,10))==drafts[label],"prior reply and work")
    check(re.findall(rb"^REUSED .+$",data,re.M)==[b"REUSED 0"] and
          b"Q4 prefill calls=1 begin=0 count=32768 route=layer width=32768 chunk=4096 slots=1206 capacity=2296516608 refilled=1206\n" in log,
          "fresh loan")
    check(not re.search(rb"^(ROWTHREE |ROWTRACE |ROWCOPY |ROWRECENT |ROWPOOL |Q4 residency checked |ROWPACK |ROWVICTIM )",log,re.M),"audit leakage")
    check(begin<first<done and float(d[3])>0 and float(d[4])>0,"timing")
    print("clean",arm,position,label,float(d[3]),float(d[4]),round(first-begin,6),
          round(done-first,6),int(d[9]),flush=True)


def run(api,tasks,paths,baseline,folder):
    def timeout(*_):
        raise TimeoutError("mixed request")
    prior=signal.signal(signal.SIGALRM,timeout)
    references={label:{} for label,_,_ in tasks}
    try:
        clean=os.getenv("STRATA_ROW_MIXED_SPEED")=="1"
        host=os.getenv("STRATA_ROW_HOST_DIAGNOSTIC")=="1"
        check(not host or clean,"use clean engine settings for host diagnostics")
        probe=os.getenv("STRATA_ROW_PREFIX_TEST")
        full=probe=="full"
        if probe is not None:
            check(probe in ("full","cost") and clean and not host,"prefix settings")
        captures=[{} for _ in range(4)]
        configs={}
        check(clean and not probe and not host,"diagnostic only")
        references=[{} for _ in range(4)]
        for arm in (0,1):
            api.verify()
            check(stamp(paths)==baseline,"assets")
            route=None if clean else folder/"decisions"
            state={"triple":arm,"span":35,"scores":bytes(40960),"captures":[]}
            args,child=api.trial(api.PROFILE,tasks[0][1],2447,4,swaps=96,profile_swaps=not clean,
                profile_time=not clean,pool_mode=4,confidence="0.4",reuse=True,readback=not clean,pv=1 if clean else 2,
                chunk_case=2,loans={},cap_ple=True,gate=2,report=1 if clean else 2,words=2,upload=2,
                first_stage=2,extension=0,short=3,empty=7,server=(3,configs,None,1,route,1 if probe else arm),launch_only=True)
            check(not probe and not host and child.get("STRATA_ROW_GROUPED_SLOTS") is None,"selector")
            check(child.get("STRATA_ROW_BUSY_THREE")==("1" if arm else None),"busy triples")
            if probe and (arm or full):
                route=folder/"prefix"
                child["STRATA_ROW_ROUTE_FILE"]=str(route)
                if arm:
                    child["STRATA_ROW_PREFIX_PROBE"]="1"
                if full:
                    child.update(STRATA_TRACE="1",STRATA_QWEN4_DECODE_WINDOWS="1")
            check(child.get("STRATA_ROW_DECISIONS")=="1" and "STRATA_ROW_ROUTE_FILE" not in child,"buffer")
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
                        before=after=None
                        if full:
                            check(wire.startswith(b"GEN 4096 temperature=0 "),"prefix wire")
                            wire=wire.replace(b"temperature=0 ",b"temperature=0 logprobs=2 ",1)
                        begin=time.monotonic()
                        p.stdin.write(wire.removesuffix(b"QUIT\n"))
                        p.stdin.flush()
                        data=bytearray()
                        for line in p.stdout:
                            if line==b"ROWEND\n": break
                            if line.startswith(b"T ") and first is None:
                                first=time.monotonic()
                                if host: before=host_snapshot(p.pid)
                            if line.startswith(b"DONE "):
                                done=time.monotonic()
                                if host: after=host_snapshot(p.pid)
                            data.extend(line)
                            check(not line.startswith(b"ERR ") and len(data)<1<<22,"response")
                        else: raise RuntimeError(("no ROWEND",data[-300:]))
                        if probe:
                            print("tail",arm,position,round((time.monotonic()-done)*1e6),flush=True)
                        end=log.tell()
                        check(0<end-offset<1<<24,"log size")
                        err=os.pread(log.fileno(),end-offset,offset)
                        offset=end
                        check(not re.search(rb"validation.*error|checksum mismatch|device lost",err,re.I),"engine")
                        if clean:
                            if host:
                                host_report(position,before,after,done-first)
                            if probe and (arm or full):
                                probe_check(api,captures[position],route,data,err,position,full,arm)
                            else:
                                check(b"ROWPREFIX " not in err,"probe leakage")
                            diagnose(arm,expected,data,err,references[position])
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
