"""Loopback row-v1 budget and cache checks on the isolated G25 service."""
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel_api as api
import row_service as service
from row_service import LOCK, ROOT, SOURCE, check, digest, git, route
from capture import STATE

PATCH = ROOT/"tools/sycl/patches/09-qwen4-output-budgets.patch"
PYTHON = Path.home()/".local/share/strata-sycl/venv/bin/python"


def verify():
    service.verify()
    for p in (Path(__file__).resolve(), HERE/"panel_api.py", PATCH):
        check(git(ROOT,"show",f"{sys.argv[1]}:{p.relative_to(ROOT)}")==p.read_bytes(),p)
    check(digest(PYTHON)=="6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410","Python")
    check(digest(STATE/"serve.json")=="d1072d5d8ce7fe4cdf54acd9a44103e1ddcf2a2ab18ed7dbb5b317ca8f71a8da","config")


def setup(tmp, key):
    terminal = tmp/"terminal"
    shutil.copytree(SOURCE/"terminal/serve",terminal/"serve")
    for name in ("tools","strata_control","data"):
        (terminal/name).symlink_to(SOURCE/"terminal"/name)
    intel = tmp/"engine/sycl/serve"
    shutil.copytree(SOURCE/"engine/sycl/serve",intel)
    sp.run(["git","apply",PATCH],cwd=tmp,check=True)
    args, child = service.options()
    for name in ("STRATA_ROW_MIXED_AUDIT","STRATA_ROW_CHECK_COPY","STRATA_QWEN4_RES_CHECK",
                 "STRATA_ROW_CHECK_POLICY","STRATA_QWEN4_DECODE_ROUTES","STRATA_STATE_HASH",
                 "STRATA_STATE_HASH_GDN","STRATA_TRACE","STRATA_QWEN4_DECODE_WINDOWS",
                 "UR_ENABLE_LAYERS","STRATA_DOORBELL_CHECK"):
        del child[name]
    cfg = api.cached_config(STATE/"serve.json")
    check(args[1]=="--serve","entry")
    cfg.update(exe=str(args[0]),args=list(map(str,args[2:])),cwd=str(terminal),
               reasoning_budget_tokens=262144,answer_budget_tokens=131072)
    path = tmp/"serve.json"
    path.write_text(json.dumps(cfg))
    child.update(STRATA_KEEP_LEFTOVERS="1", HOME=str(tmp), STRATA_API_KEY=key)
    cmd = [PYTHON,"-B",intel/"server_intel.py","--engine","strata","--config",path,
           "--host","127.0.0.1","--port",str(api.PORT),"--offline"]
    print("service",digest(terminal/"serve/server.py"),digest(intel/"server_intel.py"),flush=True)
    return cmd, child, cfg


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
    check("--prefill-borrow" in args and not set(args).intersection(
        {"--adapt-every","--adapt-swaps","--vram-elastic","--batch"}),"worker options")
    env = (base/"environ").read_bytes().split(b"\0")
    for name,value in child.items():
        if name.startswith("STRATA_") and name not in ("STRATA_API_KEY","STRATA_KEEP_LEFTOVERS"):
            check(f"{name}={value}".encode() in env,name)
    check(not any(v.startswith((b"STRATA_ROW_MIXED_AUDIT=", b"STRATA_ROW_ROUTE_FILE=",
                                b"UR_ENABLE_LAYERS=")) for v in env),"audit leakage")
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


def run():
    verify()
    paths, baseline = service.assets()
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="row-http-") as d, tempfile.TemporaryFile() as log:
        tmp = Path(d)
        cmd, child, cfg = setup(tmp,key)
        verify()
        check(route.stamp(paths)==baseline,"assets")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(("127.0.0.1",api.PORT))
        proc = sp.Popen(cmd,cwd=tmp/"terminal",env=child,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            pid = admission(proc,key,child,cfg)
            chat(proc,key,pid,cfg["model_name"])
            check(proc.poll() is None and log.tell()<64<<20,"server health")
            data = os.pread(log.fileno(),log.tell(),0)
            check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped",
                                data,re.I),"engine fault")
            check(data.count(b"thinking budget reached")>=2,"forced continuations")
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
    print("ROW HTTP PASS",flush=True)


if __name__=="__main__":
    def expired(*_):
        raise TimeoutError("HTTP diagnostic")
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,expired)
        signal.alarm(1800)
        run()
