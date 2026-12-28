"""Loopback row-v1 budget and cache checks on the isolated G25 service."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel_api as api
import row_service as service
from row_service import LOCK, ROOT, SOURCE, check, digest, git, route
from capture import STATE

PATCH = ROOT/"tools/sycl/patches/09-qwen4-output-budgets.patch"
PYTHON = Path.home()/".local/share/strata-sycl/venv/bin/python"


CODING=service.ARENA=="coding"
TAIL_TRACE=os.environ.get("STRATA_ROW_TAIL_TRACE")
RANK=os.environ.get("STRATA_ROW_TAIL_RANK")
PLAN=os.environ.get("STRATA_ROW_CODING")
LONG=service.ARENA=="long"
ARM=os.environ.get("STRATA_ROW_LONG_ARM")
TASK=os.environ.get("STRATA_ROW_LONG_TASK")
WIDTH=os.environ.get("STRATA_ROW_LONG_WIDTH","8192")
GDN=os.environ.get("STRATA_ROW_LONG_GDN")
DECODE=os.environ.get("STRATA_ROW_LONG_DECODE")
REACH=os.environ.get("STRATA_ROW_LONG_REACH")
BUDGET=os.environ.get("STRATA_ROW_LONG_BUDGET")
QK_MASK=os.environ.get("STRATA_ROW_LONG_QK")
BCS_MODE=os.environ.get("STRATA_ROW_LONG_BCS")
TC_MODE=os.environ.get("STRATA_ROW_LONG_TC")
HANDOFF=os.environ.get("STRATA_ROW_BCS_HANDOFF")
ROPE=os.environ.get("STRATA_ROW_ROPE_DIR")
HOST_ROPE=os.environ.get("STRATA_ROW_HOST_ROPE")
STAGE_ROPE=os.environ.get("STRATA_ROW_STAGE_ROPE")
ROPE_REV="abe8f8e940e0daab457c8c7356725aa2c1050419"
ROPE_PRODUCTS={"layer.cpp":[123946,"416d678c27a05376dd4225fda79f4ec18495b22d952f8e6b066aa0683137532e"],"layer.o":[311096,"3015ebc604e7affd27ca496d4ae2558d447b0cd7db2bf37331b24e6735dac28f"],"native_rope.dp.cpp":[20119,"124cedaae6ae97d6c7dc46facec96a2756d720e926208a7ad12f424caa49b1dc"],"native_rope.dp.o":[173216,"eaf3fa92280ce595303ce819924eb2a319eb0b43779fd3d3c1418efb0600889d"],"prefill.cpp":[511867,"54544e55159960821e425613130debd18fefb165539c30fde1df85128e8b76a9"],"prefill.o":[1430032,"11952c53fc19d8831fd7d52ec422c48b5b6309d1971884d689ae262e9e21acc1"],"strata":[167438200,"55dcca04221b9e55276ecde1732af7315dd0930804520f0ad3ce38bd60800cc4"]}


def verify():
    hc_capacity = service.hc_capacity_trial()
    if hc_capacity:
        check(LONG and QK_MASK=="5" and BCS_MODE=="2" and not
              (ROPE or RANK or REACH or TAIL_TRACE or DECODE or HANDOFF or TC_MODE),
              "HC capacity scope")
    if RANK is not None:
        check(RANK=="1" and LONG and service.TAIL and service.TAIL_MODE in ("6","8","9")
              and BUDGET=="1984" and QK_MASK=="5" and not (TAIL_TRACE or DECODE or HANDOFF),
              "tail rank diagnostic scope")
    if REACH is not None:
        check(REACH in ("0","1") and LONG and service.TAIL and service.TAIL_MODE=="6"
              and DECODE=="1" and QK_MASK=="5" and TASK=="summary","layer wait scope")
    if TAIL_TRACE is not None:
        check(TAIL_TRACE in ("1","client","forced") and LONG and TASK=="ja" and service.TAIL and
              service.TAIL_MODE in ("0","3","4","5","6") and QK_MASK=="5" and
              not HANDOFF and not DECODE, "diagnostic tail trace scope")
        if TAIL_TRACE=="forced":
            path=HERE/"row_tg/placement_audit.py"
            check(git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}")==path.read_bytes(),path)
    if ROPE is not None or HOST_ROPE is not None or STAGE_ROPE is not None:
        check(ROPE and HOST_ROPE in ("0","1") and LONG and service.BCS and BCS_MODE=="2"
              and not service.TC and TC_MODE is None and HANDOFF is None and QK_MASK=="5"
              and (BUDGET=="1984" or (BUDGET=="2112" and HOST_ROPE=="1")),"RoPE scope")
        git(ROOT,"merge-base","--is-ancestor",ROPE_REV,sys.argv[1])
        check(STAGE_ROPE is None or (STAGE_ROPE=="1" and HOST_ROPE=="1"),"PP RoPE scope")
        from row_pp import rope_stage
        rope_stage.guard(service,ROPE_REV)
        check(route.manifest(Path(ROPE))==ROPE_PRODUCTS,"RoPE products")
        for path,text in rope_stage.render(route).items():
            check((Path(ROPE)/path.name).read_text()==text,path.name)
    if TC_MODE is not None or service.TC is not None:
        check(LONG and service.TC and TC_MODE in ("0","2") and BCS_MODE=="2"
              and service.QK is None, "long subchunk scope")
    if HANDOFF is not None:
        check(HANDOFF=="1" and service.BCS and TASK=="summary","handoff scope")
    if BCS_MODE is not None or service.BCS is not None:
        check(service.BCS and BCS_MODE in ("0","2") and QK_MASK=="5","PP overlap scope")
    if QK_MASK is not None:
        check((LONG or (CODING and PLAN=="session" and BCS_MODE=="2")) and
              service.BRIDGE and ARM=="1" and WIDTH=="16384" and GDN=="2"
              and (BUDGET=="1984" or ROPE or hc_capacity) and QK_MASK in ("4","5"),"PP QK scope")
        if DECODE is not None and service.TAIL:
            check(service.TAIL_MODE in ("5","6") and TASK=="summary" and
                  not HANDOFF and not TAIL_TRACE and TC_MODE is None,
                  "eager reservation attribution")
        elif DECODE is not None and not ROPE:
            check(TC_MODE in ("0","2") and HANDOFF=="1" and TASK=="summary",
                  "paired subchunk decode diagnostic")
    if BUDGET is not None or ((LONG or CODING) and service.BRIDGE):
        check((LONG or (CODING and PLAN=="session")) and ARM=="1" and WIDTH=="16384" and GDN=="2" and
              (BUDGET in ("1420","1984") or ROPE or hc_capacity) and
              (service.BRIDGE or BUDGET=="1420"),"placement scope")
        path=HERE/"row_pp/residency.py"
        check(git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}")==path.read_bytes(),path)
        from row_pp.residency import ColdProfile
        ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin")

    if LONG:
        if DECODE is not None:
            check(DECODE=="1" and GDN in ("0","2"),"decode profile")
        if GDN is not None:
            check(GDN in ("0","2") and WIDTH=="16384" and ARM=="1","GDN comparison")
        check(WIDTH=="8192" or (WIDTH=="16384" and ARM=="1"),"window comparison")
        check(ARM in ("0","1") and TASK in ("summary","ja"),"long comparison")
    service.verify()
    for p in (Path(__file__).resolve(), HERE/"panel_api.py", HERE/"row_long.py", PATCH):
        check(git(ROOT,"show",f"{sys.argv[1]}:{p.relative_to(ROOT)}")==p.read_bytes(),p)
    if CODING:
        for name in ("row_coding.py","terminal_idle.py","terminal_tasks.json"):
            path=HERE/name
            check(git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}")==path.read_bytes(),name)
        import row_coding
        row_coding.tasks(PLAN,check)
    check(digest(PYTHON)=="6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410","Python")
    check(digest(STATE/"serve.json")=="d1072d5d8ce7fe4cdf54acd9a44103e1ddcf2a2ab18ed7dbb5b317ca8f71a8da","config")


def rank_report(data):
    """Count distinct expert requests on the same suffix, independently of elapsed time."""
    from row_pp.residency import ColdProfile, stride
    profile = ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin")
    order = [256*l+e for l,e in profile.ranks]
    snapshots = re.findall(rb"^ROWMAIN (\d+) ([01]+)$",data,re.M)
    check([int(n) for n,_ in snapshots]==[1,17,65] and
          all(len(s)==10240 and s.count(b"1")==2018 for _,s in snapshots),"main snapshots")
    initial,early,late = [{i for i,x in enumerate(s) if x==49} for _,s in snapshots]
    check(initial==set(order[:2018]),"initial profile")
    mode = service.TAIL_MODE
    start = 17 if mode=="6" else 65
    current = early if start==17 else late
    excluded = current | initial if mode=="9" else current
    picks, = re.findall(rb"^ROWPICKS (.+)$",data,re.M)
    ids = list(map(int,picks.split()))
    check(ids==[x for x in order if x not in excluded][:600],"tail rank order")
    selected = set(ids)
    check(not selected & late,"unexpected promotion into main cache")
    tail, = re.findall(rb"^ROWTAIL (.+)$",data,re.M)
    _,windows,_,size,hits,*_ = map(int,tail.split())
    check(sum(stride(i//256) for i in ids)==size,"transfer size")
    pp,decode = data.split(b"ROWMAIN 1 ")
    prefix = re.findall(rb"^Q4 routes (.+)$",pp,re.M)
    check(len(prefix)==40 and all(row.split()[:2]==[str(l).encode(),b"3"] and
          len(row.split())==26 for l,row in enumerate(prefix)),("verify PP",len(prefix)))
    routes = re.findall(rb"^Q4 routes (.+)$",decode,re.M)
    check(len(routes)==windows*40,("decode coverage",len(routes),windows))
    digest = hashlib.sha256()
    pool = requested = scan_bytes = before = recaptured = other = 0
    used = set()
    for j,row in enumerate(routes):
        w,l = j//40+1,j%40
        layer,width,*entries = row.split()
        codes = [int(v,16) for v in entries]
        check(int(layer)==l and 1<=int(width)<=8 and len(codes)==int(width)*8 and
              all(0<=v<512 for v in codes),"decode routes")
        digest.update(bytes([int(width),*(v & 255 for v in codes)]))
        if w<start:
            continue
        cpu = {256*l+v for v in codes if v<256}
        check(not cpu & selected,"tail miss")
        found = {256*l+(v & 255) for v in codes} & selected
        if w<65:
            before += len(found)
        else:
            recaptured += len(found & initial)
            other += len(found - initial)
            pool += len(cpu)
            requested += len(cpu)*stride(l)
            # row_pool=4 processes up to two tokens per weight scan.
            scan_bytes += sum((codes.count(i%256)+1)//2 for i in cpu)*stride(l)
            used.update(found)
    check(before+recaptured+other==hits,"tail hit reconciliation")
    print("rank audit",mode,digest.hexdigest(),len(initial-current),len(selected & initial),
          before,recaptured,other,len(used),pool,requested,scan_bytes,flush=True)


def observe_requests(entry, *, coding=False, tokens=False):
    """Record only the effective limits and the shape of each native pass."""
    code=entry.read_text()
    if coding:
        import row_coding
        code=row_coding.instrument(code,check)
    anchor='            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))'
    check(code.count(anchor)==1,"OpenAI observer")
    marker='            print("ROWLIMIT",len(ids),int(thinking),max_new,svc.reasoning_budget(req),svc.answer_budget(req),flush=True)'
    code=code.replace(anchor,marker+"\n"+anchor)
    wire='        line = f"{head} {'
    check(code.count("\n"+wire)==1,"native observer")
    emit='        print("ROWGEN",*head.split()[:2],len(ids),flush=True)'
    if tokens:
        token='                    t = int(line[2:])\n                    if want_lp:'
        check(code.count(token)==1,"token observer")
        code=code.replace(token,token.replace("if want_lp:",'print("ROWID",t,flush=True)\n                    if want_lp:'))
    entry.write_text(code.replace("\n"+wire,"\n"+emit+"\n"+wire))


def setup(tmp, key):
    terminal = tmp/"terminal"
    shutil.copytree(SOURCE/"terminal/serve",terminal/"serve")
    for name in ("tools","strata_control","data"):
        (terminal/name).symlink_to(SOURCE/"terminal"/name)
    intel = tmp/"engine/sycl/serve"
    shutil.copytree(SOURCE/"engine/sycl/serve",intel)
    sp.run(["git","apply",PATCH],cwd=tmp,check=True)
    args, child = service.options()
    if ROPE:
        args[0]=Path(ROPE)/"strata"
        child["STRATA_ROW_HOST_ROPE"]=HOST_ROPE
        check("STRATA_ROW_STAGE_ROPE" not in child,"stage inherited")
        if STAGE_ROPE:
            child["STRATA_ROW_STAGE_ROPE"]="1"
    if service.ARENA:
        child["STRATA_ROW_PP_ARENA"]="1"
    if BUDGET:
        index=args.index("--expert-cache")+1
        check(args[index]=="1420" and args[args.index("--expert-profile")+1]==
              SOURCE/"terminal/data/qwen4_strp_ranks.bin","placement arguments")
        args[index]=BUDGET
        if service.BRIDGE:
            child["STRATA_ROW_PP_BRIDGE"]="1"
    if LONG or CODING:
        child.update(STRATA_ROW_PP_ARENA=ARM,STRATA_ROW_PROCESS_CPU="1",
                     STRATA_QWEN4_LM_MAX_W=WIDTH)
        if GDN is not None:
            child["STRATA_QWEN4_PREFILL_GDN"]=GDN
            check(not any(k in child for k in ("STRATA_GDN_REC_HEADS","STRATA_QWEN4_PREFILL_PROBE")),
                  "GDN override")
        if DECODE:
            child.update(STRATA_DECODE_TIMING="1",STRATA_QWEN4_DECODE_EXCHANGE="1")
            if REACH=="1":
                child["STRATA_ROW_REACH"]="1"
        if BCS_MODE is not None:
            check(not any(k in child for k in ("STRATA_ROW_UPLOAD","STRATA_ROW_FIRST","STRATA_ROW_PP_BCS")),
                  "BCS override")
            child["STRATA_ROW_PP_BCS"]=BCS_MODE
        if TC_MODE:
            check(child.get("STRATA_QWEN4_LM_SUBCHUNK")=="2048" and
                  not any(k in child for k in ("STRATA_ROW_MATCH_GEMM","STRATA_ROW_MATCH_PLE",
                      "STRATA_ROW_MATCH_LOAN","STRATA_ROW_GATE","STRATA_ROW_PP_PARTITIONS")),
                  "long subchunk overrides")
            if TC_MODE=="2":
                child.update(STRATA_QWEN4_LM_SUBCHUNK="4096",STRATA_ROW_MATCH_GEMM="1",
                             STRATA_ROW_MATCH_PLE="1")
        if QK_MASK:
            check(child["STRATA_QWEN4_PREFILL_QSA"]=="4","original QSA")
            child.update(STRATA_QWEN4_PREFILL_QSA=QK_MASK,STRATA_QWEN4_QSA_REPORT="1")
        entry=terminal/"serve/server.py"
        check(digest(entry)=="5e915425547309b526de60e8bf0f77e40c53f8907c68328ba51c0e0aeec01c0a","patched service")
        observe_requests(entry,coding=CODING,tokens=TAIL_TRACE=="1")
    for name in ("STRATA_ROW_MIXED_AUDIT","STRATA_ROW_CHECK_COPY","STRATA_QWEN4_RES_CHECK",
                 "STRATA_ROW_CHECK_POLICY","STRATA_QWEN4_DECODE_ROUTES","STRATA_STATE_HASH",
                 "STRATA_STATE_HASH_GDN","STRATA_TRACE","STRATA_QWEN4_DECODE_WINDOWS",
                 "UR_ENABLE_LAYERS","STRATA_DOORBELL_CHECK"):
        del child[name]
    if RANK:
        child.update(STRATA_ROW_TAIL_RANK="1",STRATA_QWEN4_DECODE_ROUTES="1")
    if TAIL_TRACE=="forced":
        from row_tg.placement_audit import prepare
        prepare(tmp,child,check)
    cfg = api.cached_config(STATE/"serve.json")
    check(args[1]=="--serve","entry")
    cfg.update(exe=str(args[0]),args=list(map(str,args[2:])),cwd=str(terminal),
               reasoning_budget_tokens=262144,answer_budget_tokens=131072)
    if service.ARENA:
        cfg["log"]=str(tmp/"worker.log")
    path = tmp/"serve.json"
    path.write_text(json.dumps(cfg))
    child.update(STRATA_KEEP_LEFTOVERS="1", HOME=str(tmp), STRATA_API_KEY=key)
    cmd = [PYTHON,"-B",intel/"server_intel.py","--engine","strata","--config",path,
           "--host","127.0.0.1","--port",str(api.PORT),"--offline"]
    print("service",digest(terminal/"serve/server.py"),digest(intel/"server_intel.py"),flush=True)
    return cmd, child, cfg


def check_route_observer(child, env, entry):
    # The serial binary writes exactly one packet with exclusive creation.
    # No repeated request, ordinary server or throughput run may use it.
    routes = [v for v in env if v.startswith(b"STRATA_ROW_ROUTE_FILE=")]
    check(not any(v.startswith((b"STRATA_ROW_MIXED_AUDIT=", b"UR_ENABLE_LAYERS="))
                  for v in env), "audit leakage")
    value = child.get("STRATA_ROW_ROUTE_FILE")
    if entry != HERE / "row_pp/bytes_boundary.py":
        check(not routes and value is None, "route leakage")
        return
    check(value and routes == [b"STRATA_ROW_ROUTE_FILE=" + os.fsencode(value)],
          "one slot observer")
    path = Path(value)
    check(re.fullmatch(r"/tmp/strata-handoff-[a-z0-9_]{8}/runs", value)
          and path.resolve() == path and not os.path.lexists(path), "unused route packet")
    info = path.parent.stat()
    check(info.st_uid == os.getuid() and (info.st_mode & 0o777) == 0o700
          and not list(path.parent.iterdir()), "private packet directory")


def admission(proc, key, child, cfg):
    deadline = time.monotonic()+420
    while True:
        check(proc.poll() is None and time.monotonic()<deadline,"server startup")
        try:
            snap = api.metrics(key)
        except (OSError,TimeoutError):
            time.sleep(1)
            continue
        ids = api.cpu_seconds(proc)
        if snap["engine"]["max_context"]==route.CONTEXT and len(ids)==1:
            break
        time.sleep(1)
    check(snap["totals"]["requests"]==0,"unrelated history")
    pid, = ids
    base = Path("/proc")/pid
    check((base/"exe").samefile(cfg["exe"]),"worker identity")
    args = (base/"cmdline").read_bytes().decode().split("\0")
    for flag in ("--pack","--native","--ple-gguf","--max-context","--prefill","--expert-cache",
                 "--prompt-cache","--kv-resident","--pcie-frac","--adapt-async","--spec","--kv",
                 "--draft","--draft-model","--draft-conf","--draft-cap","--conversation-cache-mib"):
        check(args.count(flag)==1 and args[args.index(flag)+1]==cfg["args"][cfg["args"].index(flag)+1],flag)
    # Only the matched marginal-row diagnostic freezes exchange. Its
    # server configuration and actual worker command must both say so.
    fixed = child.get("STRATA_ROW_TG_PRICE") in ("2", "3")
    for launch in (cfg["args"], args):
        check("--prefill-borrow" in launch and not set(launch).intersection(
            {"--adapt-swaps","--vram-elastic","--batch"}),"worker options")
        check(launch.count("--adapt-every") == int(fixed) and
              not any(arg.startswith("--adapt-every=") for arg in launch),
              "automatic exchange policy")
        if fixed:
            check(launch[launch.index("--adapt-every")+1]=="0" and
                  child.get("STRATA_ROW_KEEP_FIRST")=="1","paired interval")
    env = (base/"environ").read_bytes().split(b"\0")
    for name,value in child.items():
        if name.startswith("STRATA_") and name not in ("STRATA_API_KEY","STRATA_KEEP_LEFTOVERS"):
            check(f"{name}={value}".encode() in env,name)
    check_route_observer(child, env, Path(sys.argv[0]).resolve())
    return pid


def chat(proc, key, pid, model):
    messages = [{"role":"user","content":"Summarize this table in twenty sentences.\n"+
                 "".join(f"Room {i} has {i%11} visitors.\n" for i in range(420))}]
    cases = [dict(max_tokens=0,reasoning_budget_tokens=8,answer_budget_tokens=8),
             dict(max_tokens=9,max_completion_tokens=0,reasoning_budget_tokens=12,answer_budget_tokens=8),
             dict(max_tokens=24,reasoning_budget_tokens=0,answer_budget_tokens=0),
             dict(max_tokens=24)]
    for i,case in enumerate(cases):
        body = dict(model=model,messages=messages,temperature=0,**case)
        req = urllib.request.Request(f"http://127.0.0.1:{api.PORT}/v1/chat/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
        with urllib.request.urlopen(req,timeout=300) as resp:
            result = json.load(resp)
        choice, = result["choices"]
        msg, usage = choice["message"],result["usage"]
        thought = usage["completion_tokens_details"]["reasoning_tokens"]
        n, prompt = usage["completion_tokens"],usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        snapshot = api.metrics(key)
        row = snapshot["requests"][0]
        cpu = api.cpu_seconds(proc)
        print("turn",i,prompt,cached,n,thought,choice["finish_reason"],
              row.get("drafts_accepted"),row.get("drafts_offered"),cpu,flush=True)
        check(list(cpu)==[pid] and snapshot["totals"]["requests"]==i+1,"worker continuity")
        check(prompt==row["prompt_tokens"]==row["prompt_read"]+row["reused"] and
              n==row["output_tokens"] and cached==row["reused"],"usage")
        check(prompt>2048 and (cached>0 if i else cached==0),"automatic cache")
        check(choice["finish_reason"]=="length" and msg.get("reasoning_content"),"reasoning")
        if i<2:
            check(thought==case["reasoning_budget_tokens"] and msg.get("content")
                  and n==thought+2+case["answer_budget_tokens"],"separate limits and two closure IDs")
        else:
            check(n==24,"combined limit")
        messages.extend([dict(role="assistant",content=msg.get("content") or "",
                              reasoning_content=msg["reasoning_content"]),
                         dict(role="user",content="Continue in twenty detailed sentences.")])


def edge(proc,key,pid,model,*,reserve=8):
    """Use the public tokenizer and require the worker's usage to agree."""
    def post(body,count=False):
        path="/v1/chat/completions"+("/count_tokens" if count else "")
        req=urllib.request.Request(f"http://127.0.0.1:{api.PORT}"+path,
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
        with urllib.request.urlopen(req,timeout=180 if count else 18000) as resp:
            return json.load(resp)

    def exact(size):
        # Keep the last instruction intact while adjusting only the data.
        table="".join(f"Room {i} has {i%11} visitors.\n" for i in range(size//13))
        padding=0
        for _ in range(4):
            text=table+"Notes:"+" a"*padding+"\nDescribe the table in twenty detailed sentences."
            body=dict(model=model,messages=[dict(role="user",content=text)],temperature=0,
                      max_tokens=0,reasoning_budget_tokens=0,answer_budget_tokens=0)
            count=post(body,True)["input_tokens"]
            print("edge count",size,count,flush=True)
            if count==size:
                return body
            padding+=size-count
            check(0<=padding<=size,"token padding")
        raise RuntimeError("unable to reach exact prompt length")

    check(reserve in (0,8),"declared worker margin")
    end=route.CONTEXT-reserve
    full=exact(end)
    try:
        post(full)
    except urllib.error.HTTPError as err:
        message=json.load(err)["error"]["message"]
        check(err.code==400 and str(end) in message and "context" in message.lower(),"context error")
        print("edge refusal",err.code,end,flush=True)
    else:
        raise RuntimeError("server accepted no-room prompt")
    # A repeated request reuses the turn checkpoint. The live state
    # includes all input IDs and cannot itself reprocess the final ID.
    size=32769 if service.ARENA=="probe" else end-1
    body=exact(size)
    if service.ARENA=="probe":
        body["max_tokens"]=1
    previous=None
    for i in range(2):
        reply=post(body)
        usage=reply["usage"]
        choice,=reply["choices"]
        hit=usage["prompt_tokens_details"]["cached_tokens"]
        snapshot=api.metrics(key)
        row=snapshot["requests"][0]
        cpu=api.cpu_seconds(proc)
        print("edge reply",i,usage["prompt_tokens"],hit,row["prompt_read"],
              usage["completion_tokens"],choice["finish_reason"],cpu,flush=True)
        check(list(cpu)==[pid] and snapshot["totals"]["requests"]==i+1,"worker continuity")
        check(usage["prompt_tokens"]==row["prompt_tokens"]==size and
              hit==row["reused"] and row["prompt_read"]+hit==size,"edge input")
        check(size-32<=hit<size if i else hit==0,"edge cache")
        check(usage["completion_tokens"]==row["output_tokens"]==1 and
              choice["finish_reason"]=="length","last output position")
        if i:
            check(choice["message"]==previous,"edge replay")
        previous=choice["message"]


def run():
    if CODING:
        os.umask(0o077)
        os.environ["CONTAINERS_CONF_OVERRIDE"]=str(Path.cwd()/"compose.conf")
        check((ARM,WIDTH,GDN,DECODE,TASK)==("1","16384","2",None,None),"coding comparison")
    verify()
    paths, baseline = service.assets()
    check(int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1])>=62*1024**2,"RAM")
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="row-http-") as d, tempfile.TemporaryFile() as log:
        tmp = Path(d)
        cmd, child, cfg = setup(tmp,key)
        verify()
        check(route.stamp(paths)==baseline,"assets")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(("127.0.0.1",api.PORT))
        limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        if CODING:
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, limit[1]))
        try:
            proc = sp.Popen(cmd,cwd=tmp/"terminal",env=child,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        finally:
            if CODING:
                resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        try:
            pid = admission(proc,key,child,cfg)
            if CODING:
                import row_coding
                identity=sys.argv[1][:12]
                if service.TAIL:
                    identity+="-tail"+service.TAIL_MODE
                if BUDGET:
                    from row_pp.residency import ColdProfile, audit_admission
                    worker=Path(cfg["log"])
                    check(worker.stat().st_size<64<<20,"worker log limit")
                    audit_admission(ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin"),
                                    int(BUDGET),worker.read_bytes())
                    identity+=("-bridge-" if service.BRIDGE else "-arena-")+BUDGET
                rows,trials=row_coding.run(PLAN,api,check,proc,pid,key,cfg["model_name"],identity)
            elif LONG:
                import row_long
                row=row_long.measure(api,route,check,proc,key,pid,cfg["model_name"],TASK,
                                     qk=bool(QK_MASK),handoff=bool(HANDOFF),trace=TAIL_TRACE)
            elif service.ARENA=="pin":
                import row_long
                row_long.pin(api,route,check,proc,key,pid,cfg["model_name"])
            elif service.ARENA in ("edge","probe"):
                edge(proc,key,pid,cfg["model_name"])
            else:
                chat(proc,key,pid,cfg["model_name"])
            check(proc.poll() is None and log.tell()<64<<20,"server health")
            data = os.pread(log.fileno(),log.tell(),0)
            if service.ARENA:
                worker=Path(cfg["log"])
                # DONE precedes the KV counter readback. Poll only after
                # client timing ends, on this fresh single-request worker.
                if DECODE:
                    deadline=time.monotonic()+5
                    while True:
                        check(worker.stat().st_size+len(data)<64<<20,"worker log limit")
                        with worker.open("rb") as f:
                            end=f.seek(0,os.SEEK_END)
                            last=os.pread(f.fileno(),65536,max(0,end-65536))
                        if re.search(rb"^strata serve: KV streaming: [^\n]+\n",last,re.M):
                            break
                        check(proc.poll() is None and time.monotonic()<deadline,"late KV counters")
                        time.sleep(0.01)
                check(worker.stat().st_size+len(data)<64<<20,"worker log limit")
                data+=worker.read_bytes()
            check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped",
                                data,re.I),"engine fault")
            if service.ARENA not in ("edge","probe","pin","long","coding"):
                check(data.count(b"thinking budget reached")>=2,"forced continuations")
            if service.ARENA:
                runs=re.findall(rb"ROWPPARENA (\d+) (\d+) (\d+)",data)
                print("HTTP arena",len(runs),sorted(set(runs)),flush=True)
                if CODING:
                    check(all(int(on)==int(int(peak)<=19) for on,_,peak in runs),"coding dispatch")
                    if BUDGET:
                        from row_pp.residency import audit_session
                        audit_session(int(BUDGET),bool(service.BRIDGE),data,runs)
                    if BCS_MODE:
                        sent=re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) ",data,re.M)
                        uploads=re.findall(rb"^ROWUPLOAD (.*)$",data,re.M)
                        qsa=re.findall(rb"^Q4QSA (.*)$",data,re.M)
                        check(len(sent)==len(qsa)==len(runs) and
                              uploads==[b"2 40 "+count for count in sent],"coding upload dispatch")
                        paired=0
                        for record in qsa:
                            m=re.match(rb"mask=5 check=0 rows=(\d+) select=(\d+) attn=(\d+) ",record)
                            check(m and 0<int(m[1])<=16384 and int(m[1])*10==int(m[2])==int(m[3]),
                                  "coding QK dispatch")
                            paired+=int(m[1])
                        print("coding BCS windows",len(sent),"paired rows",paired,flush=True)
                    row_coding.report(data,rows,trials,check)
                    if service.TAIL:
                        row_coding.tail_session(data,rows,service.TAIL_MODE,check)
                elif LONG:
                    if service.TAIL:
                        service.tail_report(data,"long")
                    if ROPE:
                        backing=re.findall(rb"^ROWROPE (.+)$",data,re.M)
                        print("RoPE",HOST_ROPE,backing,flush=True)
                        expected_rope=[b"host 603980800 268435456"]*int(HOST_ROPE)
                        if STAGE_ROPE:
                            expected_rope.append(b"stage 32765 8387840")
                        check(backing==expected_rope,"RoPE placement")
                    expected=[(b"1",b"529",b"19")]*(4 if ARM=="1" else 0)
                    if WIDTH=="16384":
                        expected=[(b"1",b"351",b"17")]*2
                    sent=None
                    if BUDGET:
                        from row_pp.residency import audit_http
                        sent=audit_http(SOURCE/"terminal/data/qwen4_strp_ranks.bin",
                                        int(BUDGET),bool(service.BRIDGE),data,runs,
                                        chunk=4096 if TC_MODE=="2" else 2048)
                    else:
                        check(runs==expected,"long windows")
                    if QK_MASK:
                        service.qk_report(data,int(QK_MASK),tail=16381,sent=sent,
                                          bcs=int(BCS_MODE) if service.BCS else None)
                    row_long.reconcile(data,row,check)
                    if RANK:
                        rank_report(data)
                    if TAIL_TRACE=="forced":
                        from row_tg.placement_audit import report
                        report(tmp,data,service.TAIL_MODE,SOURCE,check)
                    if TAIL_TRACE=="1":
                        ids=list(map(int,re.findall(rb"^ROWID (\d+)$",data,re.M)))
                        check(len(ids)==row["engine_generated"] and all(i<248320 for i in ids),
                              "incomplete diagnostic trace")
                        print("diagnostic IDs",",".join(map(str,ids)),flush=True)
                    if DECODE:
                        row_long.decode_report(data,row,check,subchunk=TC_MODE is not None)
                        if REACH=="1":
                            row_long.reach_report(data,row,check)
                        else:
                            check(b"ROWREACH" not in data,"unexpected layer observer")
                elif service.ARENA=="pin":
                    check(not runs,"unexpected prefill")
                elif service.ARENA in ("edge","probe"):
                    windows=4 if service.ARENA=="probe" else 128
                    check(runs==[(b"1",b"529",b"19")]*windows,"edge direct windows")
                else:
                    check(runs and all(int(on)==int(int(peak)<=19) for on,_,peak in runs),"HTTP dispatch")
        except BaseException:
            tail=os.pread(log.fileno(),16384,max(0,log.tell()-16384))
            if service.ARENA and Path(cfg["log"]).is_file():
                with Path(cfg["log"]).open("rb") as stream:
                    tail+=os.pread(stream.fileno(),16384,max(0,os.fstat(stream.fileno()).st_size-16384))
            for line in tail.splitlines():
                if re.match(rb"^(ROWPPARENA |ROWBRIDGE |ROWSWEEP |Q4 loan |strata generate: pre-filled |strata serve: [0-9]+ MiB of VRAM |Q4 prefill calls=|ROWPROCESS |strata serve: prompt |strata serve: watchdog)",line):
                    print(line[:250],flush=True)
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(30)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
    verify()
    check(route.stamp(paths)==baseline,"assets")
    print("TRACE COLLECTED" if TAIL_TRACE else "ROW HTTP PASS",flush=True)


if __name__=="__main__":
    def expired(*_):
        raise TimeoutError("HTTP diagnostic")
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,expired)
        signal.alarm(21600 if CODING or LONG or service.ARENA=="edge" else 1800)
        run()
