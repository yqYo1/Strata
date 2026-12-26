"""Cold, cache-enabled G25 QSA PP replay. No change to TG dispatch."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import qk_build as build
import live_mixed as live
from row_service import exchange_pairs
from run import ROOT, LOCK, check, git
from row_pp.residency import audit_admission, ColdProfile

REVISION=None
PRODUCTS=None
BASE_IDS="e44d41050f9972d447ad548c4aab94026878859cee40218f742f72e70e2b139b"
BASE_STATE=b"6f122b8c1a897d4b dabdf1d8af8f8734 54ae5c1ddad0dbee 2b74bc8d49f2bb33 77caa0664e514017 14520,4716"


def request():
    wire=live.context.route.request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d",
          "summary source")
    ids=wire.splitlines()[0].split()[-1]
    check(len(ids.split(b","))==32769,"input extent")
    return "GEN 128 temperature=0 "+ids.decode()


def arguments(work, tiles, audit):
    args,child=live.options(work,live.packed.ORIGINAL,False,True)
    child.pop("STRATA_ROW_CHECK_SLOTS")
    child["STRATA_WATCHDOG_S"]="150"
    check(not any(k.startswith("STRATA_ROW_PP_QK_") for k in child),"inherited QK")
    if tiles is not None:
        child["STRATA_ROW_PP_QK_TILES"]=str(tiles)
    else:
        check(audit and work in (build.BASE,Path(os.environ["STRATA_ROW_LEGACY"]).resolve(strict=True)),
              "dispatcher control only")
    if audit and tiles:
        child["STRATA_ROW_PP_QK_AUDIT"]="1"
    if not audit:
        for key in ("STRATA_ROW_CHECK_COPY","STRATA_QWEN4_RES_CHECK","STRATA_ROW_CHECK_POLICY",
                    "STRATA_QWEN4_DECODE_ROUTES","STRATA_STATE_HASH","STRATA_STATE_HASH_GDN",
                    "STRATA_TRACE","STRATA_QWEN4_DECODE_WINDOWS","UR_ENABLE_LAYERS","STRATA_DOORBELL_CHECK"):
            del child[key]
    return args,child


def coverage(visits):
    # Count full 32-key ranges per lane before testing gather contiguity.
    # Each chunk runs twice per query (two KV heads), separately at ten
    # layers. Incomplete ranges take the reference path by construction.
    counts=[]
    for start,length,offset in ((0,16384,0),(16384,16380,80)):
        observed=[0]*4
        possible=[0]*4
        for chunk in range(8):
            first=start+2048*chunk
            n=min(2048,start+length-first)
            widths=range(first+1,first+n+1)
            ranges=[2*sum((min(w,2051)//32+3-t)//4 for w in widths) for t in range(4)]
            for layer in range(10):
                _,rows,*hits=visits[offset+layer*8+chunk]
                check(rows==n and len(hits)==4,"QK rows")
                for t,(hit,total) in enumerate(zip(hits,ranges)):
                    check(0<hit<=total and (first or hit==total),("QK count",layer,first,t,hit,total))
                    observed[t]+=hit
                    possible[t]+=total
        print("coverage",start,observed,possible,flush=True)
        check(all(5*h>=p for h,p in zip(observed,possible)),"insufficient full-range reuse")
        counts.extend(observed)
    return tuple(counts),tuple(visits)


def verify_route(profile,frame,tiles,audit):
    check(re.findall(rb"^ROWREAD (.*)$",frame,re.M)==
          [b"0 32764 layer", b"32764 32768 verify"],"prompt segmentation")
    parts=live.numbers(frame,rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    check(parts==[(5,n,10*n,10*n) for n in (16384,16380)],"dispatch")
    check(live.numbers(frame,rb"^ROWPLANES (\d+) (\d+)$")==
          [(7,n*8*40) for n in (16384,16380)],"MoE row coverage")
    records=live.numbers(frame,rb"^ROWQTILES (\d+) (\d+) (\d+)$")
    visits=live.numbers(frame,rb"^ROWQVISITS (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    chunks=[2048]*80+([2048]*7+[2044])*10
    required=[] if tiles is None else [(tiles,n,int(audit and bool(tiles))) for n in chunks]
    check(records==required,"chunks")
    if audit and tiles:
        check([(v,n) for v,n,*_ in visits]==[(tiles,n) for n in chunks] and
              all(all(0<c<=n*2*16 for c in hits) for _,n,*hits in visits),"fast path coverage")
    else:
        check(not visits,"unexpected audit")
    boundary,=live.numbers(frame,rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    bridge=live.numbers(frame,rb"^ROWBRIDGE (\d+) (\d+)$")
    spans=live.numbers(frame,rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    traffic=live.numbers(frame,rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    layout=profile.audit(live.BUDGET,boundary,bridge,spans,traffic)
    check(boundary[2]==2018 and len(traffic)==2 and layout["sent"]==18027282432 and
          layout["first"]==894 and layout["loan"]==1124 and
          live.numbers(frame,rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")==[(2,40,layout["sent"])]*2 and
          live.numbers(frame,rb"^ROWOWNERS (\d+) (\d+)$")==[(layout["first"],0)]*2,"BCS2 placement")
    check(live.numbers(frame,rb"^Q4 prefill calls=1 begin=0 count=32764 route=layer width=16384 "
          rb"chunk=2048 slots=(\d+) capacity=(\d+) refilled=(\d+)$")==
          [(layout["loan"],layout["capacity"],layout["loan"])],"refill")
    return coverage(visits) if visits else ()

def placement(frame):
    windows=live.numbers(frame,rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) "
                               rb"width=(\d+) accepted=(\d+) committed=(\d+)$")
    new=0
    for pos,generated,width,accepted,take in windows:
        check(pos==32768+new and generated==new and 1<=take==accepted+1<=width<=min(8,128-new),
              "window budget")
        new+=take
    check(new==128 and len(windows)==50 and sum(w[2]-1 for w in windows)==151,"window coverage")
    routes=re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$",frame,re.M)
    widths=[4]+[w[2] for w in windows]
    check(len(routes)==len(widths)*40,("actual placements",len(routes)))
    expected=[]
    groups=0
    for i,(layer,w,items) in enumerate(routes):
        values=[int(v,16) for v in items.split()]
        check(int(layer)==i%40 and int(w)==widths[i//40] and len(values)==8*int(w)
              and max(values)<512,("route",i,layer,w))
        groups+=int(any(v>=256 for v in values))
        if i%40==39:
            expected.append((i//40+1,groups))
    check(live.numbers(frame,rb"^ROWGPU visits=(\d+) groups=(\d+)$")==expected and
          frame.count(b"ROWWORDS 2\n")==frame.count(b"ROWREPORT 1\n")==1,"GPU coverage")
    policy,=live.numbers(frame,rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(policy[0]==50 and policy[2]==12,("exchange policy",policy))
    swaps=re.findall(rb"^Q4 swap (.*)$",frame,re.M)
    victims=re.findall(rb"^ROWVICTIM (.*)$",frame,re.M)
    check(len(swaps)==len(victims)==192,"swap trace")
    trace=(windows,routes,victims,swaps,policy)
    print("route hashes",*(hashlib.sha256(repr(part).encode()).hexdigest() for part in trace),flush=True)
    return trace


def sample(work,wire,tiles,audit):
    print("start",work,tiles,int(audit),flush=True)
    args,child=arguments(work,tiles,audit)
    profile=ColdProfile(live.PROFILE)
    with live.worker(args,child) as (session,boot):
        audit_admission(profile,live.BUDGET,boot)
        lines,_=session.read(b"ROWEND",wire)
        frame=session.frame()
        done,=[line.split() for line in lines if line.startswith(b"DONE ")]
        ids=[line.split()[1] for line in lines if line.startswith(b"T ")]
        check(lines[-1].split()==done and int(done[1])==len(ids)==128 and
              int(done[2])==int(done[14])==32769 and int(done[8])==0 and
              done[5:8]==[b"length",b"78",b"151"],"generation")
        check(hashlib.sha256(b",".join(ids)).hexdigest()==BASE_IDS,"target IDs")
        count=verify_route(profile,frame,tiles,audit)
        check(not re.search(rb"Engine reset|GuC error|GPU (hang|reset|fault)|device lost|ZE_RESULT_ERROR",frame,re.I),
              "engine")
        phases=re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$",frame,re.M)
        clocks=[tuple(map(int,r[1:])) for r in phases]
        check([v[0] for v in phases]==[b"pp",b"refill",b"gap",b"tg"],"phase clocks")
        drift=(sum(v[0] for v in clocks[:2])/1000-float(done[3]),clocks[3][0]/1000-float(done[4]))
        print("clock residual ms",drift,flush=True)
        check(max(map(abs,drift))<(10 if audit else 1),"phase clock mismatch")
        state=None
        if audit:
            rows,=re.findall(rb"^strata serve: STATE_HASH L=32896 (.*)$",frame,re.M)
            hashes=dict(field.split(b"=") for field in rows.split())
            state=b" ".join(hashes[key] for key in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev"))
            layers,=re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$",frame,re.M)
            check(state==BASE_STATE and len(layers.split())==30,"audit state")
            check(frame.count(b"ROWCOPY checked=19524485120\n")==2,"sweep readback")
            pairs=exchange_pairs(frame)
            tables=live.numbers(frame,rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
            print("control",state.decode(),hashlib.sha256(layers).hexdigest(),
                  "planned",len(pairs),sum(i!=j for i,j in pairs),"checked",len(tables),flush=True)
            check(len(pairs)==192 and sum(i!=j for i,j in pairs)==180 and len(tables)==12
                  and all(t==(10240,2018) for t in tables),"cache activity")
            state=(state,layers,placement(frame))
        else:
            check(not any(tag in frame for tag in (b"ROWPLE ",b"STATE_HASH",b"ROWCOPY ",
                      b"ROWPACK ",b"ROWPOOL ",b"ROWQVISITS ",b"ROWQDIFF ",b"ROWREFILL ")),
                  "unexpected observer")
        print("trial",tiles,int(audit),count[0] if count else (),clocks,flush=True)
        return state,count,clocks[0][0]+clocks[1][0]


def main():
    control=os.environ.get("STRATA_ROW_DUAL_CHECK")
    if control is not None:
        check(control=="1" and "STRATA_ROW_TILES" not in os.environ,"invalid dispatcher check")
        work=build.BASE
        legacy=Path(os.environ["STRATA_ROW_LEGACY"]).resolve(strict=True)
        check(legacy!=work,"distinct executables required")
    else:
        work=Path(os.environ["STRATA_ROW_TILES"]).resolve(strict=True)
        check(REVISION and PRODUCTS and work!=build.BASE,"unpinned trial")

    def verify():
        path=Path(__file__).resolve()
        check(path.read_bytes()==git(ROOT,"show",sys.argv[1]+":"+str(path.relative_to(ROOT))),"controller")
        if control:
            build.unit.validate((str(Path(build.__file__).relative_to(ROOT)),
                                 str(Path(build.unit.__file__).relative_to(ROOT))))
            old=HERE/"legacy_bcs.py"
            check(old.read_bytes()==git(ROOT,"show",sys.argv[1]+":"+str(old.relative_to(ROOT))),"recovery guard")
            subprocess.run([sys.executable,"-IB",old,sys.argv[1]],check=True,timeout=180)
        else:
            build.identity(work,REVISION,PRODUCTS)

    verify()
    wire=request()
    stamps=live.packed.inputs()
    stamps.update({p:live.packed.stamp(p) for p in live.assets(check_only=True)})
    live.assets()

    def guard():
        verify()
        check(request()==wire and all(live.packed.stamp(p)==t for p,t in stamps.items()),"input drift")

    expected=None
    visits=None
    pp={t:[] for t in (0,1,2,4)}
    orders=((True,(None,None)),) if control else ((True,(0,1,2,4)),(False,(0,1,2,4,4,2,1,0)))
    for audit,series in orders:
        for t in series:
            guard()
            start=int(time.time())
            selected=legacy if control and expected is None else work
            result,count,elapsed=sample(selected,wire,t,audit)
            guard()
            journal=subprocess.check_output(["journalctl","-k","--since",f"@{start}","--quiet","--no-pager"],
                                            text=True,timeout=30)
            check(len(journal)<8<<20 and not re.search(
                r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",journal,re.I),
                "kernel events")
            if control:
                check(result and result[0]==BASE_STATE and not count,"dispatcher replay")
                if expected is None:
                    expected=result
                    continue
                check(result==expected,"dispatcher state or placement changed")
                print("row-v1 dispatcher replay complete",flush=True)
                return
            if audit:
                if t==0:
                    expected=result
                if t==1:
                    visits=count
                check(expected and result==expected and (not t or count==visits and min(count[0])>0),
                      "state or coverage")
            else:
                pp[t].append(elapsed)
    print("paired PP us",pp,flush=True)
    for t in (1,2,4):
        print("faster",t,[s for s in pp if all(a<b for a,b in zip(pp[t],pp[s]))],flush=True)


if __name__=="__main__":
    def expired(_signum,_frame):
        raise TimeoutError("bounded QK replay")
    signal.signal(signal.SIGALRM,expired)
    signal.alarm(2300 if os.environ.get("STRATA_ROW_DUAL_CHECK") else 7100)
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
