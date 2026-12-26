"""Reach every physical row of a mixed Unbound cache and replay in a fresh process."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import extent_build as build
import live_mixed as live
from run import ROOT,LOCK,check,digest,git
from row_pp.residency import ColdProfile

REVISION = "59a2ab7d72b27728ebbb419fa24171bc635625e0"
PRODUCTS = {
    "generate.cpp": [1029251,"537324cdbd9dbcf4bf1e8f70e553667749d5a86a2d56018012c67fb201f33ecc"],
    "generate.o": [2415368,"efc4909c511e01403abf965d67d0f6229611cc1396d7d4144b7fcb79e847ac5c"],
    "q4_context_gate": [167966904,"e61e8327ba5feea37413231e8c9968822768cbf3f7a3d6f933317b1118271e05"],
}
STRIPE=8192
SIZES=(32768,262144,live.CONTEXT)


def options(work,overlay,size):
    args,child=live.options(build.BASE,overlay,False,True)
    args[0]=work/"q4_context_gate"
    args[args.index("--max-context")+1]=str(size)
    # The short slot audit reads all expert bytes back on every sweep.
    # Keep owner checks, PP traffic and state checks without that observer.
    for key in ("STRATA_ROW_CHECK_COPY","STRATA_ROW_CHECK_SLOTS"):
        del child[key]
    child.update(STRATA_QWEN4_LM_MAX_W=str(STRIPE),STRATA_WATCHDOG_S="150",
                 STRATA_QWEN4_PREFILL_REPORT="1")
    check(child["STRATA_QWEN4_DECODE_BUDGET"]=="3" and "STRATA_ROW_CHECK_LOGITS_FD" not in child,
          "serial limits")
    return args,child


def snapshot_reply(session,expected,cmd):
    lines,reply=session.read(expected,cmd)
    length=int(reply[2])
    save=expected==b"SAVED"
    phases=[]
    moved=[]
    for raw in lines:
        tag,key,value=raw.split()
        if tag==b"SWAIT":
            check(int(value)>0,"session timeout")
            phases.append((key,len(moved)))
        else:
            check(tag==b"SESSION" and int(value)==length,"session progress")
            moved.append(int(key))
    # The first identity request announces one synchronous operation per
    # unique input file plus the initial callback. Later requests reuse it.
    seen=0
    while phases and phases[0]==(b"fingerprint",0):
        phases.pop(0)
        seen+=1
    check(seen==0 if getattr(session,"identified",False) else seen>=8,"file identity coverage")
    session.identified=True
    blocks=list(range(0 if save else 16<<20,length,16<<20))+[length]
    expected_phases=([(b"capture",0),(b"flush",len(blocks)),(b"publish",len(blocks))] if save
                     else [(b"validate",len(blocks)),(b"transfer",len(blocks))])
    check(length>0 and moved==blocks and phases==expected_phases,
          ("session coverage",phases,len(moved),len(blocks)))
    return reply


def audit_visits(session,frame,widths):
    # The status buffer belongs to the verifier, not the saved conversation.
    start,total=getattr(session,"counters",(0,0))
    routes=re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$",frame,re.M)
    check(len(routes)==len(widths)*40,("expert visits",len(routes),widths))
    expected=[]
    for k,width in enumerate(widths):
        for layer,(l,t,items) in enumerate(routes[40*k:40*(k+1)]):
            values=[int(x,16) for x in items.split()]
            check(int(l)==layer and int(t)==width and len(values)==8*width and max(values)<512,
                  ("route placement",k,layer,l,t))
            total+=int(any(v>=256 for v in values))
        expected.append((start+k+1,total))
    visits=live.numbers(frame,rb"^ROWGPU visits=(\d+) groups=(\d+)$")
    # A single capture returns bytes, not a tuple of byte strings.
    words=re.findall(rb"^ROWWORDS (.*)$",frame,re.M)
    reports=re.findall(rb"^ROWREPORT (.*)$",frame,re.M)
    check(visits==expected and words==([b"2"] if not start else [])
          and reports==([b"1"] if not start else []),
          ("verifier coverage",expected,visits,words,reports))
    session.counters=visits[-1]
    tables=live.numbers(frame,rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
    check(all(t==(10240,2048) for t in tables),"placement table")
    return len(tables)


def audit_pp(frame,profile,count):
    sizes=[min(STRIPE,count-i) for i in range(0,count,STRIPE)]
    slots=profile.slots(live.BUDGET)
    boundary,=live.numbers(frame,rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    bridge=live.numbers(frame,rb"^ROWBRIDGE (\d+) (\d+)$")
    spans=live.numbers(frame,rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    traffic=live.numbers(frame,rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    layout=profile.audit(live.BUDGET,boundary,bridge,spans,traffic)
    check(boundary[2]==slots==2048 and len(traffic)==len(sizes),"physical layout")
    check(live.numbers(frame,rb"^ROWOWNERS (\d+) (\d+)$")==[(layout["first"],0)]*len(sizes)
          and live.numbers(frame,rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")==[(2,40,layout["sent"])]*len(sizes),
          "mixed PP dispatch")
    check(live.numbers(frame,rb"^ROWPLANES (\d+) (\d+)$")==[(7,n*8*40) for n in sizes],"mixed MoE")
    check(live.numbers(frame,rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")==
          [(5,n,10*n,10*n) for n in sizes],"mixed QSA")
    check(live.numbers(frame,rb"^Q4 prefill calls=1 begin=0 count=(\d+) route=layer width=(\d+) "
          rb"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)$")==
          [(count,STRIPE,2048,layout["loan"],layout["capacity"],layout["loan"])],"workspace return")
    print("physical PP",count,len(sizes),boundary,layout,flush=True)


def collect(session,cmd):
    session.proc.stdin.write(cmd.encode()+b"\n")
    session.proc.stdin.flush()
    lines=[]
    for line in session.proc.stdout:
        check(len(lines)<100000 and session.log.tell()<64<<20 and 0<len(line)<1<<20,"output budget")
        if line==b"ROWEND\n":
            return lines,session.frame()
        tag=line.split(maxsplit=1)[0]
        check(tag not in (b"ERR",b"SERR",b"FATAL",b"RESTORED",b"SAVED"),line[:180])
        if tag==b"PP":
            fields=line.split()
            print("physical progress",int(fields[1]),int(fields[2]),flush=True)
        lines.append(line)
    raise RuntimeError("missing ROWEND")


def step(session,profile,ids,resume,outputs=0):
    n=len(ids)
    verb=f"GEN {outputs} temperature=0 " if outputs else "FILL "
    lines,frame=collect(session,verb+",".join(map(str,ids)))
    for tag in (b"RESUME ",b"REUSED "):
        check([int(row.split()[1]) for row in lines if row.startswith(tag)]==[resume],tag)
    reads=re.findall(rb"^ROWREAD (.*)$",frame,re.M)
    fresh=n-1-resume
    check(0<=fresh<=8 or not resume and fresh>2048,"unexpected suffix")
    expected=[f"{resume} {n-1} ".encode()+(b"verify" if fresh<=8 else b"layer")] if fresh else []
    check(reads==expected and
          not any(k in frame for k in (b"ROWCOPY ",b"ROWCHECK ",b"ROWREFILL ")),
          ("physical read coverage",reads,expected))
    progress=[tuple(map(int,line.split()[1:3])) for line in lines if line.startswith(b"PP ")]
    check(progress==[(min(i+2048,n-1),n) for i in range(resume,n-1,2048)],"PP progress")
    if not resume:
        audit_pp(frame,profile,n-1)
    else:
        check(not any(k in frame for k in (b"ROWSWEEP ",b"Q4 loan ",b"Q4QSA ",b"ROWUPLOAD ")) and
              re.findall(rb"^Q4 prefill (.*)$",frame,re.M)==[
              b"calls=0 begin=0 count=0 route=none width=0 chunk=0 slots=0 capacity=0 refilled=0"],
              "unexpected reread")
    done=[line.split() for line in lines if line.startswith(b"DONE ")]
    fills=[line.split() for line in lines if line.startswith(b"FILLED ")]
    tokens=[int(line.split()[1]) for line in lines if line.startswith(b"T ")]
    windows=live.numbers(frame,rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) "
                               rb"width=(\d+) accepted=(\d+) committed=(\d+)$")
    auto,=live.numbers(frame,rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(auto[0]==len(windows)>0 and auto[1]==0 and auto[2]==len(windows)//4,
          ("exchange policy",auto,len(windows)))
    published=audit_visits(session,frame,([fresh] if 0<fresh<=8 else [])+[w[2] for w in windows])
    phases=re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$",frame,re.M)
    check([phase for phase,*_ in phases]==[b"pp",b"refill",b"gap",b"tg"],"process accounting")
    print("physical process us",n,[(int(w),int(u)+int(s),int(vol),int(inv))
          for _,w,u,s,vol,inv in phases],"policy",auto,"tables",published,flush=True)
    if outputs<=1:
        # The only audited table upload is apply_pending after an actual
        # exchange. All one-token calls precede GEN 8 in each process.
        check(windows==[(n-1,0,1,0,1)] and auto==(1,0,0,0,0) and not published,
              ("single target step",windows,auto,published))
    if outputs:
        row,=done
        check(not fills and lines[-1].split()==row and int(row[1])==len(tokens)==outputs
              and int(row[2])==n and int(row[8])==resume and int(row[14])==n-resume
              and all(0<=v<248320 for v in tokens),("GEN",row[:9]))
        if outputs>1:
            produced=0
            for pos,generated,width,accepted,take in windows:
                check(pos==n-1+produced and generated==produced and
                      1<=take==accepted+1<=width<=min(8,outputs-produced),"draft budget")
                produced+=take
            check(produced==outputs and sum(w[2]-1 for w in windows)==int(row[7]) and
                  sum(w[3] for w in windows)==int(row[6]) and row[5]==b"length","tail coverage")
            print("continuation",tokens,windows,flush=True)
    else:
        fill,=fills
        check(not done and not tokens and lines[-1].split()==fill
              and list(map(int,fill[1:]))==[n,resume,n-resume],"FILL extent")
    (extent,words),=re.findall(rb"^strata serve: STATE_HASH L=(\d+) (.*)$",frame,re.M)
    gdn,=re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$",frame,re.M)
    check(int(extent)==n+max(0,outputs-1) and len(gdn.split())==30,"committed target extent")
    fields=dict(w.split(b"=",1) for w in words.split())
    target=tuple(fields[k] for k in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev",b"dead"))
    # FILL never speculates beyond n. Its spare index row must be identical
    # too. GEN may leave unrelated speculative rows after the committed end.
    if not outputs:
        target+=(fields[b"pooled_full"],)
    print("state",n,resume,int(extent),b" ".join(target).decode(),hashlib.sha256(gdn).hexdigest(),
          "spare",fields[b"pooled_full"].decode(),
          "visits",session.counters,flush=True)
    return tokens,(target,gdn)


def verify(work):
    controller=Path(__file__).resolve()
    check(git(ROOT,"show",sys.argv[1]+":"+str(controller.relative_to(ROOT)))==controller.read_bytes(),
          "physical controller")
    build.identity(work,REVISION,PRODUCTS)


def fixture(size):
    _,ids=next(live.context.route.prompts(True))
    ids[live.context.route.TURN]=101
    ids=(ids+[102]*16)[:size]
    check(len(ids)==size and min(ids)>=0 and max(ids)<248045,"causal fixture")
    return ids


def replay(exercise):
    size=int(os.environ["STRATA_ROW_EXTENT"])
    check(size in SIZES,"unplanned extent")
    gate=Path(os.environ["STRATA_ROW_GATE"]).resolve(strict=True)
    ids=fixture(size)
    cut=size-17
    print("fixture",size,hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest(),flush=True)
    profile=ColdProfile(live.PROFILE,mixed=True)
    state=live.context.STATE
    check(shutil.disk_usage(state).free>=32<<30,"snapshot budget")

    def trial(work,_,overlay,*,saved=None):
        check(work==build.BASE and overlay==live.packed.MIXED,"mixed worker")
        verify(gate)
        args,child=options(gate,overlay,size)
        with live.worker(args,child,size=size) as (session,boot):
            check(live.numbers(boot,rb"pre-filled (\d+) of (\d+) slots from the profile")==
                  [(2048,2048)],"cache admission")
            lines,err=session.read(b"ERR","GEN 1 "+",".join(map(str,ids)))
            check(not lines and b"exceeds the context" in b" ".join(err),"public reserve")
            session.frame()

            def fill():
                states=[]
                last=cut
                for n in range(size-8,size+1):
                    _,target=step(session,profile,ids[:n],last)
                    states.append(target)
                    last=n
                return states

            def restore():
                check((path.stat().st_size,digest(path))==saved,"changed snapshot")
                ack=snapshot_reply(session,b"RESTORED",f"RESTORE {path}")
                check(list(map(int,ack[1:3]))==[cut,saved[0]],"restore extent")
                session.frame()

            if saved is None:
                first,_=step(session,profile,ids[:cut],0,1)
                ids[cut]=first[0]
                reply=snapshot_reply(session,b"SAVED",f"SAVE {path}")
                length=path.stat().st_size
                check(list(map(int,reply[1:3]))==[cut,length] and 0<length<=14<<30,"snapshot extent")
                saved=length,digest(path)
                print("snapshot",cut,*saved,"seed",first[0],flush=True)
                session.frame()
                initial=fill()
            else:
                initial=None
            restore()
            if initial is None:
                # Prove the actual checkpoint was applied before any suffix
                # can overwrite a missing position or a missing state field.
                second=path.with_name("recaptured.bin")
                ack=snapshot_reply(session,b"SAVED",f"SAVE {second}")
                check(list(map(int,ack[1:3]))==[cut,saved[0]] and
                      (second.stat().st_size,digest(second))==saved,"fresh snapshot bytes")
                session.frame()
                print("fresh checkpoint recaptured",cut,saved[0],flush=True)
            states=fill()
            check(initial is None or states==initial,"live/RESTORE target")
            restore()
            reply=step(session,profile,ids[:size-16],cut,8)
        verify(gate)
        return saved,states,reply

    with tempfile.TemporaryDirectory(prefix="mixed-physical-",dir=state) as base:
        path=Path(base)/"tail.bin"
        print("live",size,flush=True)
        baseline=exercise(test=trial)
        print("fresh",size,flush=True)
        check(baseline==exercise(test=trial,saved=baseline[0]),"fresh-process replay")
    print("mixed physical replay complete",size,flush=True)


if __name__=="__main__":
    def expired(_signum,_frame):
        raise TimeoutError("bounded physical replay")
    signal.signal(signal.SIGALRM,expired)
    signal.alarm(dict(zip(SIZES,(1800,5400,21600)))[int(os.environ["STRATA_ROW_EXTENT"])])
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(Path(os.environ["STRATA_ROW_GATE"]).resolve(strict=True))
        live.main(replay)
