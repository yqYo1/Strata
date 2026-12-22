"""Validate serial row-v1 request transitions in one persistent server."""
import csv, datetime, json, math, statistics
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


SMI = Path("/usr/bin/xpu-smi")
SHA = "69f232bdabc7c786464103f5217d30ceea5b24a8a3cd11bdc116095b90cf0cc5"
BDF = "0000:05:00.0"
FIELDS = ["clocks.current.graphics","clocks.current.memory","memory.read.bandwidth",
          "memory.write.bandwidth","utilization.gpu","power.draw","clocks.throttle.reason"]
REASON = FIELDS[-1]
COUNT = 220
NS = 1_000_000_000


def identity():
    check(os.geteuid() != 0 and SMI.stat().st_size == 1965472 and hashlib.sha256(SMI.read_bytes()).hexdigest() == SHA,
            "unexpected user or sampler")


def offset():
    a = time.monotonic_ns()
    epoch = time.time_ns()
    b = time.monotonic_ns()
    check(b - a < 20_000_000, "clock pairing latency")
    return epoch - (a + b) // 2


def parse(text, start, end, delta, count, fields=FIELDS):
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    check(len(rows) == count + 1 and rows[0][:2] == ["Timestamp", "DeviceId"], "sampling count")
    labels = rows[0][2:]
    check([field.split()[0] for field in labels] == fields, "metric order")
    values = []
    # xpu-smi 2.4 reports UTC time of day. Resolve the day relative to
    # launch and validate every point against the sampler lifetime.
    day = (start + delta) // (86400 * NS) * 86400 * NS
    previous = None
    for row in rows[1:]:
        check(len(row) == len(labels) + 2 and row[1] == "0", "device or columns")
        t = datetime.datetime.strptime(row[0], "%H:%M:%S.%f")
        stamp = day + ((t.hour * 60 + t.minute) * 60 + t.second) * NS + t.microsecond * 1000 - delta
        if stamp < start - NS:
            stamp += 86400 * NS
        check(start - NS <= stamp <= end + NS, "sample outside run")
        if previous is not None:
            check(.75 * NS <= stamp - previous <= 2 * NS, "sample interval")
        previous = stamp
        data = []
        for label, item in zip(labels, row[2:], strict=True):
            if label == REASON:
                check(item.strip() and len(item) <= 128, "empty or invalid clock reason")
                data.append(None if item == "N/A" else item)
                continue
            value = None if item == "N/A" else float(item)
            if value is not None:
                check(math.isfinite(value) and value >= 0, (label, item))
                if "(%)" in label:
                    check(value <= 100, (label, item))
                if label.startswith("temperature.") and value == 0:
                    value = None
            data.append(value)
        values.append((stamp, data))
    return labels, values


def start_device():
    identity()
    device,=json.loads(subprocess.check_output([SMI,"discovery","-j"],timeout=20))["device_list"]
    check(device["pci_bdf_address"]==BDF and device["device_id"]==0 and "B570" in device["device_name"],"GPU")
    delta=offset()
    start=time.monotonic_ns()
    output=tempfile.TemporaryFile(mode='w+t')
    proc=subprocess.Popen([SMI,"dump","--device","0","--metrics",",".join(FIELDS),
                           "--interval","1","--number",str(COUNT)],
                          env={"PATH":"/usr/bin:/bin","LANG":"C","TZ":"UTC"},
                          stdout=output,stderr=subprocess.PIPE,text=True)
    return proc,start,delta,output


def finish_device(device,ranges):
    proc,start,delta,output=device
    out,err=proc.communicate(timeout=max(1,260-(time.monotonic_ns()-start)/NS))
    end=time.monotonic_ns()
    identity()
    check(proc.returncode==0 and not err and abs(offset()-delta)<=50_000_000,"device timing")
    output.seek(0)
    out=output.read(262145)
    check(len(out)<=262144,'sampler output')
    labels,samples=parse(out,start,end,delta,COUNT)
    print("metrics",labels,round((end-start)/NS,3),flush=True)
    for position,points in enumerate(ranges):
        first,last=points[0][0],points[-1][0]
        inside=[(t,d) for (a,_),(t,d) in zip(samples,samples[1:]) if first+NS<a and t<last-NS]
        check(len(inside)>=5 and samples[0][0]<first and samples[-1][0]>=last-NS,"GT coverage")
        check(all(d[0] is not None for _,d in inside),"missing graphics clock")
        for j,label in enumerate(labels):
            col=[d[j] for _,d in inside if d[j] is not None]
            print("gt",position,j,len(inside),len(col),
                  (sorted(set(col)) if j==len(labels)-1 else
                   [min(col),statistics.median(col),max(col)]) if col else None)
        check(sum(p[2][2] for p in points)<(last-first)*0.01,"observer overhead")
        for (a,i,old),(b,k,new) in zip(points,points[1:]):
            delays=[]
            for name,prior in sorted(old[1].items()):
                now=new[1][name]
                check(now[0]==prior[0] and all(y>=x for x,y in zip(prior[1:],now[1:])),"thread consistency")
                delays.append((now[2]-prior[2])/1e6)
            clocks=[d[0] for t,d in inside if a<=t<b]
            print("span",position,i,k,round((b-a)/1e6,3),round(delays[0],3),
                  round(max(delays[1:]),3),delays.index(max(delays[1:]),1)-1,
                  min(clocks) if clocks else "-",flush=True)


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
    check(not re.search(rb"^(ROWTRACE |ROWCOPY |ROWRECENT |ROWPOOL |Q4 residency checked |ROWPACK |ROWVICTIM )",log,re.M),"audit leakage")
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
        check(clean and not host and probe is None,"variance mode")
        arm=1
        for host in (False,True,True,False):
            print("observed",int(host),flush=True)
            device=None
            ranges=[]
            api.verify()
            check(stamp(paths)==baseline,"assets")
            route=None if clean else folder/"decisions"
            state={"span":35 if arm else 1,"scores":bytes(40960),"captures":[]}
            args,child=api.trial(api.PROFILE,tasks[0][1],2447,4,swaps=96,profile_swaps=not clean,
                profile_time=not clean,pool_mode=4,confidence="0.4",reuse=True,readback=not clean,pv=1 if clean else 2,
                chunk_case=2,loans={},cap_ple=True,gate=2,report=1 if clean else 2,words=2,upload=2,
                first_stage=2,extension=0,short=3,empty=7,server=(3,configs,None,1,route,1 if probe else arm),launch_only=True)
            check(child.get("STRATA_ROW_GROUPED_SLOTS")== (None if arm or probe else "0"),"selector")
            if probe and (arm or full):
                route=folder/"prefix"
                child["STRATA_ROW_ROUTE_FILE"]=str(route)
                if arm:
                    child["STRATA_ROW_PREFIX_PROBE"]="1"
                if full:
                    child.update(STRATA_TRACE="1",STRATA_QWEN4_DECODE_WINDOWS="1")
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
                    if host: device=start_device()
                    for position,index in enumerate((0,1,2,0)):
                        label,wire,expected=tasks[index]
                        print("launch",arm,label,p.pid,flush=True)
                        signal.alarm(540)
                        first=done=None
                        before=after=None
                        points=[]
                        tokens=0
                        if full:
                            check(wire.startswith(b"GEN 4096 temperature=0 "),"prefix wire")
                            wire=wire.replace(b"temperature=0 ",b"temperature=0 logprobs=2 ",1)
                        begin=time.monotonic()
                        p.stdin.write(wire.removesuffix(b"QUIT\n"))
                        p.stdin.flush()
                        data=bytearray()
                        for line in p.stdout:
                            if line==b"ROWEND\n": break
                            if host and line.startswith(b"T "):
                                tokens+=1
                                if tokens>1 and (tokens-1)%128==0:
                                    points.append((time.monotonic_ns(),tokens,host_snapshot(p.pid)))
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
                                ranges.append([(round(first*NS),1,before),*points,(round(done*NS),tokens,after)])
                            if probe and (arm or full):
                                probe_check(api,captures[position],route,data,err,position,full,arm)
                            else:
                                check(b"ROWPREFIX " not in err,"probe leakage")
                            measure(1 if probe else arm,position,label,expected,data,err,begin,first,done,arm)
                        else:
                            audit(api,state,route,label,expected,data,err,references[label])
                    p.stdin.write(b"QUIT\n")
                    p.stdin.close()
                    check(p.wait(timeout=60)==0,"server exit")
                    if host: finish_device(device,ranges)
                except BaseException:
                    print("failure",os.pread(log.fileno(),2000,max(0,log.tell()-2000)),flush=True)
                    raise
                finally:
                    signal.alarm(0)
                    if device and device[0].poll() is None:
                        device[0].kill()
                        device[0].communicate(timeout=20)
                    if device: device[3].close()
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
