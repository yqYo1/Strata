"""One-context correctness checks for the private Unbound dual-format engine."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dual as dual
import run_mixed as packed
from run import ROOT, LOCK, check, git
from observe import assets, PROFILE
from row_pp.residency import ColdProfile
import row_context as context

REVISION = None
PRODUCTS = None
BUDGET = 1984
CONTEXT = 1048576
LAYER_ROWS = 4096
SHORT_ROWS = 4


def prompt():
    # Preserve the chat opener, assistant turn and thinking marker.
    # The synthetic, unframed 4097-ID readiness case can emit EOS immediately.
    wire=context.route.request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d",
          "summary source")
    raw=list(map(int,wire.splitlines()[0].split()[-1].split(b",")))
    ids=raw[:LAYER_ROWS]+raw[-SHORT_ROWS-1:]
    check(len(raw)==32769 and ids[0]==ids[LAYER_ROWS]==248045 and ids.count(248045)==2,"chat boundaries")
    print("prompt",len(ids),hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest(),flush=True)
    return ids


def verify(work):
    check(REVISION and PRODUCTS, "unrecorded build")
    dual.identity(work, REVISION, PRODUCTS)
    path = "bench/sycl/row_pp/residency.py"
    check(git(ROOT,"show",sys.argv[1]+":"+path)==(ROOT/path).read_bytes(),path)


def options(work, overlay, proof, direct):
    args, child = context.options(work, CONTEXT)
    args[0] = work/"strata"
    args[args.index("--expert-cache")+1] = str(BUDGET)
    args[args.index("--draft-conf")+1] = "0.4"
    start = args.index("--adapt-every")
    check(args[start+1]=="0" and "--adapt-swaps" not in args,"automatic exchange")
    del args[start:start+2]
    args += ["--pcie-mode", "kernel"]
    child.update(STRATA_ROW_OVERLAY=str(overlay), STRATA_ROW_CHECK_SLOTS="1", STRATA_ROW_CHECK_COPY="1",
                 STRATA_ROW_CHECK_POLICY="1", STRATA_QWEN4_RES_CHECK="1", STRATA_QWEN4_DECODE_ROUTES="1",
                 STRATA_QWEN4_LM_MAX_W="16384", STRATA_QWEN4_PREFILL_GDN="2",
                 STRATA_QWEN4_PREFILL_QSA="5", STRATA_QWEN4_QSA_REPORT="1")
    if proof:
        child.update(STRATA_ROW_PLANES="8",STRATA_ROW_REPORT="2",STRATA_ROW_POOL_CHECK="1")
    if direct:
        child.update(STRATA_ROW_PP_ARENA="1",STRATA_ROW_PP_BRIDGE="1",STRATA_ROW_PP_BCS="2")
    check(child["STRATA_QWEN4_LM_SUBCHUNK"]=="2048" and child["STRATA_QWEN4_LM_BALANCE"]=="0"
          and child["EnableDirectSubmission"]=="0" and child["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"]=="1"
          and "STRATA_ROW_EMPTY" not in child and "STRATA_ROW_TG_TAIL" not in child,"execution settings")
    return args, child


def numbers(log, pattern):
    return [tuple(map(int, row)) for row in re.findall(pattern,log,re.M)]


def cold_pp(profile, log, count, proof, direct):
    boundary, = numbers(log,rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    first, end, slots, capacity, need = boundary
    check(end==slots==profile.slots(BUDGET),("incomparable cache admission",slots,profile.slots(BUDGET)))
    expected = profile.plan(slots,need,bridge=direct)
    check((first,capacity)==(expected["first"],expected["capacity"]),"cold loan")
    loan=slots-first
    check(numbers(log,rb"^ROWOWNERS (\d+) (\d+)$")==[(first,0)],"cold cache")
    check(numbers(log,rb"^ROWREFILL (\d+) (\d+)$")==[(loan,capacity)],"refill bytes")
    check(re.findall(rb"^ROWKEPT (\d+)$",log,re.M)==[str(first).encode()],"retained weights")
    plans=numbers(log,rb"^Q4 prefill calls=1 begin=0 count=(\d+) route=layer width=(\d+) chunk=(\d+) "
                  rb"slots=(\d+) capacity=(\d+) refilled=(\d+)$")
    check(plans==[(count,count,2048,loan,capacity,loan)],("PP",plans))
    traffic=numbers(log,rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    check(traffic==[(expected["sent"],profile.total-expected["sent"])],"expert bytes")
    bridge=numbers(log,rb"^ROWBRIDGE (\d+) (\d+)$")
    arena=numbers(log,rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    if direct:
        profile.audit(BUDGET,boundary,bridge,arena,traffic)
    else:
        check(not bridge and not arena,"staging expected")
    uploads=numbers(log,rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
    check(uploads==([(2,40,expected["sent"])] if direct else [(0,0,0)]),("uploads",uploads))
    check(numbers(log,rb"^ROWPLANES (\d+) (\d+)$")==[(8 if proof else 7,count*8*40)],"PP products")
    check(re.findall(rb"^ROWCOPY checked=(\d+)$",log,re.M)==[str(profile.total).encode()],"slot comparison")
    print("prefill",slots,first,loan,capacity,expected["sent"],flush=True)


def decode(profile, log, lines, ids, fraction, proof, logits):
    done,=[line.split() for line in lines if line.startswith(b"DONE ")]
    tokens=[int(line.split()[1]) for line in lines if line.startswith(b"T ")]
    check(lines[-1].split()==done and int(done[1])==len(tokens)==8 and done[5]==b"length" and
          int(done[2])==int(done[14])==len(ids) and int(done[8])==0,"decode accounting")
    check(all(0<=v<248320 for v in tokens) and b"REUSED 0\n" in lines and b"RESUME 0\n" in lines,"protocol")
    windows=numbers(log,rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
                    rb"accepted=(\d+) committed=(\d+)$")
    plans=numbers(log,rb"^ROWPLAN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(len(windows)>0 and len(plans)==40*(1+len(windows)),"plan coverage")
    committed=0
    invariant=[]
    staged_layers=set()
    expected_pool=[]
    for pos,generated,width,accepted,n in windows:
        check(pos==len(ids)-1+generated and generated==committed and
              1<=n==accepted+1<=width<=min(8,8-generated),"decode window")
        committed+=n
    for w,width in enumerate([SHORT_ROWS]+[item[2] for item in windows]):
        for i in range(40):
            l,rows,distinct,resident,fetch,local,staged,cpu,num,nb=plans[w*40+i]
            check(l==i and num==fraction and nb==profile.sizes[l] and rows==width*8==local+staged+cpu
                  and 0<distinct<=rows and resident<=local and fetch<=staged and
                  0<=distinct-resident-fetch<=cpu and (fetch>0)==(staged>0),"row plan")
            # G25 serial verification has 16 staging blobs, including
            # grouped experts that supply more than one token each.
            missing=distinct-resident
            # Require a fully pinned comparison. A reduced dispatch on a
            # pageable allocation leaves this test without the intended coverage.
            check(fetch==min(16,(missing*fraction)>>8),("incomplete staging coverage",l,missing,fetch))
            if cpu:
                check(missing>fetch,"unclaimed CPU entries")
                expected_pool.append((missing-fetch,missing-fetch,cpu))
            if w and fetch:
                staged_layers.add(l)
            invariant.append((l,rows,distinct,resident,local,staged+cpu,nb))
    compact=sorted(staged_layers.intersection(range(16,32)))
    check(bool(fraction)==bool(compact),("no middle-layer PCIe coverage",sorted(staged_layers)))
    print("middle layers with staged groups",compact,flush=True)
    offered=sum(w[2]-1 for w in windows)
    check(committed==8 and 0<offered==int(done[7]) and
          sum(w[3] for w in windows)==int(done[6]),"draft totals")
    policy,=numbers(log,rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(policy[:3]==(len(windows),0,len(windows)//4) and
          0<=policy[4]<=policy[3]<=len(windows),"automatic exchange policy")
    tables=numbers(log,rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
    moves=numbers(log,rb"^ROWPUBLISHED (\d+) (\d+) (\d+)$")
    slots=profile.slots(BUDGET)
    adjacent=numbers(log,rb"^ROWADJACENT (\d+) (\d+)$")
    check(len(adjacent)==len(tables) and sum(a for a,_ in adjacent)==len(moves)
          and sum(b for _,b in adjacent)==sum(slot+1<slots for slot,_,_ in moves),"neighbor coverage")
    check(all(t==(10240,slots) for t in tables) and (not moves or tables)
          and all(slot<slots and key<10240 and size==profile.sizes[key//256]
                  for slot,key,size in moves),"residency")
    # This short test can end before any batch is due. Publication and
    # a second PP loan are exercised separately with more decode windows.
    print("policy",policy,"published",len(moves),"tables",len(tables),flush=True)
    check(b"ROWWORDS 2\n" in log and (b"ROWREPORT 2\n" if proof else b"ROWREPORT 1\n") in log,"graph settings")
    gpu=numbers(log,rb"^ROWGPU visits=(\d+) groups=(\d+)$")
    check(gpu==[(w+1,sum(int(p[3]>0)+int(p[4]>0) for p in plans[:(w+1)*40]))
                for w in range(1+len(windows))],("GPU counts",gpu))
    if proof:
        packs=list(map(int,re.findall(rb"^ROWPACK (\d+)$",log,re.M)))
        check(packs==[sum(p[5]+p[6] for p in plans[:(w+1)*40]) for w in range(1+len(windows))]
              and numbers(log,rb"^ROWPOOL (\d+) (\d+) (\d+)$")==expected_pool,("pack and CPU audit",packs))
    check(len(logits)==sum(w[2] for w in windows)*248320*4,"logit coverage")
    state,=re.findall(rb"^strata serve: STATE_HASH L=(.*)$",log,re.M)
    gdn,=re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$",log,re.M)
    length,fields=state.split(maxsplit=1)
    values=dict(pair.split(b"=",1) for pair in fields.split())
    check(int(length)==len(ids)+7 and len(gdn.split())==30,"state coverage")
    state=tuple(values[k] for k in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev"))
    print("decode",tokens,windows,"planned fetches",sum(p[4] for p in plans),
          "state",b" ".join(state).decode(),"logits",len(logits),hashlib.sha256(logits).hexdigest(),flush=True)
    return tokens,windows,invariant,state,gdn,logits


@contextmanager
def worker(args,child,fds=()):
    available=int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1])
    check(available>=62*1024**2,"RAM")
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen(args, env=child, cwd=context.SOURCE/"terminal", stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log, pass_fds=fds)
        try:
            session=context.Session(proc,log)
            _,ready=session.read(b"READY")
            boot=session.frame()
            check(int(ready[1])==CONTEXT and b"DFlash2 drafter on" in boot and
                  b"selector codebooks: Q4_0 rows" in boot and b"PLE table locked in RAM" in boot and
                  b"KV streaming: 20480 of 1048576 cells" in boot and
                  b"Qwen4 serial decode budget 3" in boot, "configuration")
            free=int(re.search(rb"(\d+) MiB of VRAM free with everything loaded",boot)[1])
            check(free>=512,"VRAM")
            print("ready",free,flush=True)
            yield session,boot
            proc.stdin.write(b"QUIT\n")
            proc.stdin.flush()
            check(proc.wait(timeout=60)==0 and not proc.stdout.read(1),"worker exit")
            session.frame()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
            tail=os.pread(log.fileno(),min(log.tell(),32768),max(0,log.tell()-32768))
            print(tail[-2500:].decode(errors="replace"),flush=True)
            raise


def clocks(frame):
    samples=re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) \d+ \d+$",frame,re.M)
    check([c[0] for c in samples]==[b"pp",b"refill",b"gap",b"tg"],"process clocks")
    print("diagnostic wall and process us",[(c[0].decode(),int(c[1]),int(c[2])+int(c[3]))
                                            for c in samples],flush=True)


def run_one(work, ids, overlay, *, proof=False, direct=True, fraction=0):
    profile=ColdProfile(PROFILE,mixed=overlay==packed.MIXED)
    args,child=options(work,overlay,proof,direct)
    print("run",overlay.name,proof,direct,fraction,flush=True)
    with os.fdopen(os.memfd_create("target-scores"),"w+b") as scores:
        child["STRATA_ROW_CHECK_LOGITS_FD"]=str(scores.fileno())
        with worker(args,child,(scores.fileno(),)) as (session,boot):
            cmd=f"GEN 8 temperature=0 pcie_frac={fraction/256:.8f} "+",".join(map(str,ids))
            lines,_=session.read(b"ROWEND",cmd)
            check(session.log.tell()<32<<20 and len(lines)<1000,"worker output cap")
            frame=session.frame()
            check((boot+frame).count(b"ROWREPORT checked=4\n")==int(proof),"report self-test")
            check(re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$",frame,re.M)==
                  [(b"0",b"4096",b"layer"),(b"4096",b"4100",b"verify")],"PP split")
            cold_pp(profile,frame,LAYER_ROWS,proof,direct)
            clocks(frame)
            scores.seek(0)
            return decode(profile,frame,lines,ids,fraction,proof,scores.read(48*248320*4+1))


def main(sessions=None):
    work=Path(os.environ["STRATA_ROW_DUAL"]).resolve(strict=True)
    verify(work)
    stamps=packed.inputs()
    stamps.update({p:packed.stamp(p) for p in assets(check_only=True)})
    assets()
    ids=prompt()

    def validate():
        verify(work)
        check(all(packed.stamp(p)==stamp for p,stamp in stamps.items()),"asset drift")

    def exercise(overlay=packed.MIXED, *, test=run_one, **kw):
        validate()
        start=int(time.time())
        result=test(work,ids,overlay,**kw)
        validate()
        journal=subprocess.check_output(["journalctl","-k","--since",f"@{start}","--quiet","--no-pager"],
                                         timeout=20,text=True)
        check(len(journal)<8<<20 and not re.search(
            r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)", journal,re.I),
            "kernel events")
        return result

    if sessions:
        return sessions(exercise)
    oracle=exercise(proof=True)
    for name,settings in (("normal",{}), ("staged TG proof",dict(fraction=128,proof=True)),
                          ("staged TG",dict(fraction=128)),
                          ("staged PP",dict(direct=False))):
        current=exercise(**settings)
        for label,expected,actual in zip(("tokens","windows","routes","state","layers","logits"),oracle,current):
            if label=="logits" and expected!=actual:
                first=next((i for i,(a,b) in enumerate(zip(expected,actual)) if a!=b),
                           min(len(expected),len(actual)))
                print("first differing score",divmod(first//4,248320),flush=True)
            check(expected==actual,(name,label))
    exercise(packed.ORIGINAL, proof=True)
    print("dual-format smoke complete",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
