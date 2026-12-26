"""Serial Harbor survey on a pinned Unbound G25 worktree. Run from the private Harbor directory."""
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess as sp
import sys
import time
import tomllib

HERE = Path(__file__).resolve().parent
HOME = Path.cwd()
OUT = HOME / "survey"
CTX = 1048576


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def server():
    # Harbor requires positive model.maxTokens. Only this dedicated endpoint
    # requests Strata's "all remaining room" mode, independently of Pi's cap.
    import runpy
    sys.argv = sys.argv[2:]
    sys.path[:0] = [str(Path(sys.argv[0]).parent), str(HOME.parent / "engine"), str(HOME)]
    import serve.server as api
    prepare = api.Service.prepare

    def remaining(self, messages, tools, kwargs, max_new=None, **kw):
        ids, thinking, limit = prepare(self, messages, tools, kwargs, 0, **kw)
        require(self.engine.max_context == CTX and limit == CTX - 8 - len(ids)
                and not self.answer_room and not self.reasoning_budget_tokens, "limit drift")
        with Path(os.environ["SURVEY_LIMITS"]).open("a") as log:
            print(len(ids), max_new, limit, int(thinking), file=log)
        return ids, thinking, limit

    api.Service.prepare = remaining
    runpy.run_path(sys.argv[0], run_name="__main__")


def tree(task):
    h = hashlib.sha256()
    for path in sorted(task.rglob("*")):
        require(not path.is_symlink(), path)
        if path.is_file():
            h.update(str(path.relative_to(task)).encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


@contextlib.contextmanager
def relay(command):
    proc = sp.Popen(command, start_new_session=True, stderr=sp.DEVNULL)
    try:
        time.sleep(1)
        require(proc.poll() is None, "relay startup")
        yield
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(10)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True)+"\n")
    tmp.replace(path)


class IncompleteRequest(RuntimeError):
    pass


def collect(panel, key, process, rows):
    snapshot = panel.metrics(key)
    history = snapshot["requests"][::-1]
    require(len(history) == snapshot["totals"]["requests"] >= len(rows), "missing history")
    for item in history[len(rows):]:
        fields = "prompt_tokens prompt_read reused output_tokens prompt_ms decode_ms drafts_accepted drafts_offered first_engine_token_s finish"
        row = {k:item[k] for k in fields.split()}
        missing = [k for k in ("prompt_tokens","prompt_read","reused") if row[k] is None]
        if missing or row["finish"]=="error":
            raise IncompleteRequest((len(rows)+1,row["finish"],missing))
        require(row["prompt_tokens"] == row["prompt_read"]+row["reused"] and
                (rows or not row["reused"]), "input accounting")
        row["cpu"] = panel.cpu_seconds(process)
        require(len(row["cpu"])==1, "missing engine CPU sample")
        rows.append(row)
    return snapshot


def validate_plan(rows, reports, limits, exception):
    require(len(reports)==len(rows)==len(limits) and rows, "missing PP report or effective cap")
    for i,(row,report,limit) in enumerate(zip(rows,reports,limits)):
        calls,count,route,width,chunk = report
        planned = int(limit.split()[0])
        read = row["prompt_read"]
        if planned != row["prompt_tokens"]:
            # The engine reports the reached position on STOP, but the
            # native PP plan covers the entire requested segment.
            require(i==len(rows)-1 and exception=="AgentTimeoutError" and
                    row["finish"]=="cancel" and row["output_tokens"]==0 and
                    row["decode_ms"]==0 and row["first_engine_token_s"] is None and
                    row["drafts_accepted"]==row["drafts_offered"]==0 and
                    row["prompt_tokens"] < planned <= CTX-8, "unexpected input mismatch")
            read = planned-row["reused"]
            row["unread_tokens"] = planned-row["prompt_tokens"]
        require(width==b"0" and ((int(calls)>0 and route==b"ordinary" and 0<int(chunk)<=2048
                and 0<int(count)<=read) or
                (calls==count==chunk==b"0" and route==b"none")), ("unexpected PP route",i,report))
        row["planned_batched_tokens"] = int(count)
        if "unread_tokens" not in row:
            row["batched_tokens"] = int(count)


def reviewed_unscored_trial(name):
    timeouts = {
        "query-optimize": (
            "e08bfb0011ec8ea47dbce6054f9ac623c743bcf0857873281cb60cf62ac2ba35",
            "42685fcb1edc377f3fb5e47dc3a82d959eb90cd923e2088a2071c1aa199214ff",
            "ce69f3f0acf19f3beba28b6760116f8e6e6c0c350eb263906c4213d53521c64e",
        ),
        "torch-pipeline-parallelism": (
            "50c33505bdeee9cc84c4454cf943d7102b04413d6cdd975975ef55bdde968005",
            "60c8947344a823770abdbc2c115032654f29909ab30f80f35e98440d583f3434",
            "202fbc72a913a69798c64cb360cdff406e1a40626a7a5804c40308e4dba072f7",
        ),
    }
    if name in timeouts:
        # Harbor reports the earlier agent timeout even when verification
        # times out too. Pin both observations before advancing the queue.
        result,=(HOME/"jobs"/("idle-"+name)).glob("*/result.json")
        paths = result,result.with_name("trial.log"),OUT/(name+".unscored")
        for path,digest in zip(paths,timeouts[name],strict=True):
            require(hashlib.sha256(path.read_bytes()).hexdigest()==digest, "unreviewed timeout")
        info=json.loads(result.read_bytes())
        require(info["task_name"]==name and info["verifier_result"] is None and
                info["exception_info"]["exception_type"]=="AgentTimeoutError" and
                b"VerifierTimeoutError: Verifier execution timed out" in result.with_name("trial.log").read_bytes(),
                "not the reviewed dual timeout")
        return True
    if name!="qemu-alpine-ssh":
        return False
    result,=(HOME/"jobs"/("idle-"+name)).glob("*/result.json")
    raw=result.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=="bb43be6fe0eb4a2e972df559ff7b3e942e2c4663f5b4fe886b750faf3e39a6e4",
            "unreviewed setup result")
    info=json.loads(raw)
    require(info["task_name"]==name and not info["agent_execution"] and not info["verifier"]
            and info["exception_info"]["exception_type"]=="NonZeroAgentExitCodeError"
            and (OUT/(name+".limits")).read_bytes()==b"", "not a setup failure")
    return True


def harbor_config(name):
    if name!="qemu-startup":
        return HOME/"compose.conf"
    # Same prebuilt task, signed package versions and installer. Only the
    # retired bullseye-security mirror changes in the read-only APT list.
    conf=HOME/"bullseye.Fq28SkUH"
    for file,sha in (("compose.conf","53f9634653407d4464d3ca961de20a8f113ebb3980a226db4eba450f95510e71"),
                     ("sources.list","78130dfebc8580944f2f4b73327bb6912732702c7f763025ccccecfcc00b2a09")):
        require(hashlib.sha256((conf/file).read_bytes()).hexdigest()==sha,file)
    image=sp.check_output(["podman","image","inspect","--format","{{.Id}}",
                           "docker.io/alexgshaw/qemu-startup:20251031"],text=True).strip()
    require(image=="7feacb1ee3f271a6a99b1ab8a04f0872411d651ef9319b5d6da2eb11b61bc210","QEMU image")
    return conf/"compose.conf"


def trial(panel, task, state):
    name = task.name
    key = secrets.token_hex(32)
    limits = OUT/(name+".limits")
    require(not limits.exists(), "review interrupted trial")
    limits.touch(mode=0o600)
    os.environ["SURVEY_LIMITS"] = str(limits)
    job = "idle-"+name
    require(not (HOME/"jobs"/job).exists(), "existing trial")
    config = tomllib.loads((task/"task.toml").read_text())
    seconds = sum(config[s][k] for s,k in (("environment","build_timeout_sec"),
                  ("agent","timeout_sec"),("verifier","timeout_sec"))) + 1200
    rows = []
    with panel.panel(key, False, idle=True) as proc, \
         relay(["socat","UNIX-LISTEN:api.sock,fork","TCP4:127.0.0.1:18084"]), \
         relay(["podman","unshare","--rootless-netns","socat",
                "TCP4-LISTEN:18085,bind=10.0.2.100,reuseaddr,fork","UNIX-CONNECT:api.sock"]):
        deadline = time.monotonic()+240
        while True:
            snap = collect(panel,key,proc,rows)
            pids = panel.cpu_seconds(proc)
            if snap["engine"]["max_context"] == CTX and len(pids)==1:
                break
            require(time.monotonic()<deadline,"engine admission")
            time.sleep(2)
        pid, = pids
        settings = Path("/proc",pid,"environ").read_bytes().split(b"\0")
        for flag in (b"STRATA_QWEN4_LAYER_MAJOR=0", b"STRATA_SYCL_BMG_EXPERT_WINDOW=0",
                     b"STRATA_PF_XMX=1", b"STRATA_PF_XMX_GU_MAX=2049", b"STRATA_PREFILL_STREAM_ALL=0",
                     b"STRATA_QWEN4_PREFILL_REPORT=1", b"STRATA_ROPE_TABLE=1"):
            require(settings.count(flag)==1, flag)
        state["route_policy"] = "ordinary-grouped-2048"
        args = Path("/proc",pid,"cmdline").read_bytes().decode().split("\0")
        for flag,value in (("--prefill","2048"),("--max-context","1048576"),("--prompt-cache","2"),("--kv","nvfp4"),
                           ("--draft","dflash2"),("--kv-resident","20480"),("--spec","8"),("--draft-conf","0.6")):
            require(args.count(flag)==1 and args[args.index(flag)+1]==value,flag)
        require(sp.check_output(["podman","unshare","--rootless-netns","curl","-so","/dev/null",
                    "--max-time","6","-w","%{http_code}","http://10.0.2.100:18085/v1/models"])==b"401","auth")
        cmd = ["harbor","run","-p",str(task),"-e","podman","-a","pi","-m","openai/qwen4-35b-a3b-unbound-q4_k_m",
               "--ak","version=1.10.0","--ak","model_api=openai-completions","--ak",f"context_window={CTX}",
               "--ak",f"max_output_tokens={CTX}","--api-key-name","OPENAI_API_KEY",
               "--base-url","http://10.0.2.100:18085/v1","-n","1","-r","0","--job-name",job,"--quiet"]
        with (OUT/(name+".log")).open("xb") as log:
            h = sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=dict(os.environ,OPENAI_API_KEY=key,
                     CONTAINERS_CONF_OVERRIDE=str(harbor_config(name))))
            end = time.monotonic()+seconds
            state.update(harbor=h.pid,engine=pid,turns=rows)
            def sample():
                try:
                    snap = collect(panel,key,proc,rows)
                except IncompleteRequest as fault:
                    state.update(status="incomplete_request",failure=fault.args[0])
                    write(OUT/"active.json",state)
                    raise
                live = snap["live"]
                if live.get("state")=="reading":
                    # A bounded process-wide trace for a possible PP stall.
                    # Preserve only the latest 20 samples in the active receipt.
                    recent = state.setdefault("reading_cpu",[])
                    recent.append((time.monotonic(), len(rows), live.get("reused"),
                                   panel.cpu_seconds(proc).get(pid)))
                    del recent[:-20]
                return snap

            try:
                while h.poll() is None:
                    snap = sample()
                    state["live"] = {k:snap["live"].get(k) for k in ("state","generated","max_tokens","reused")}
                    write(OUT/"active.json",state)
                    require(time.monotonic()<end and log.tell()<64<<20,"Harbor bounds")
                    time.sleep(4)
            finally:
                if h.poll() is None:
                    h.wait(timeout=max(1,end-time.monotonic()))
            snap = sample()
            require(h.returncode==0 and snap["live"]["state"]=="idle","incomplete Harbor trial")
        size = os.fstat(proc.route_fd).st_size
        require(0 < size < 64<<20, "worker log size")
        logs = os.pread(proc.route_fd, size, 0)
        require(logs.count(b"prompt experts on the grouped XMX GEMM")==1, "grouped XMX dispatch")
        reports = re.findall(rb"Q4 prefill calls=(\d+) begin=\d+ count=(\d+) route=(\w+) width=(\d+) chunk=(\d+)", logs)
        result, = (HOME/"jobs"/job).glob("*/result.json")
        info = json.loads(result.read_text())
        require(info["task_name"]==name,"task mismatch")
        state.update(seconds=(dt.datetime.fromisoformat(info["finished_at"])-
                    dt.datetime.fromisoformat(info["started_at"])).total_seconds(),
                    reward=(info.get("verifier_result") or {}).get("rewards"),
                    exception=(info.get("exception_info") or {}).get("exception_type"),
                    checksum=info["task_checksum"],limits=limits.read_text().splitlines())
        for phase in ("environment_setup","agent_setup","agent_execution","verifier"):
            span = info.get(phase)
            if span and span.get("finished_at") and span.get("started_at"):
                state[phase] = (dt.datetime.fromisoformat(span["finished_at"])-
                                dt.datetime.fromisoformat(span["started_at"])).total_seconds()
        validate_plan(rows,reports,state["limits"],state["exception"])
        totals = snap["totals"]
        for k in "prompt_tokens output_tokens reused prompt_ms decode_ms drafts_accepted drafts_offered".split():
            require(abs(totals[k]-sum(r[k] for r in rows))<0.01,k)
        state.pop("reading_cpu",None)
        state.update(totals=totals,read=totals["prompt_tokens"]-totals["reused"])
        require(state["exception"] in (None,"AgentTimeoutError") and state["reward"] is not None,
                "review infrastructure failure")
    if "unread_tokens" in rows[-1]:
        state["interrupted_turn"] = rows.pop()
        state["total_scope"] = "completed plus interrupted"
        state["performance_complete"] = False
        write(OUT/(name+".partial.json"),state)
    else:
        write(OUT/(name+".json"),state)


def main():
    sys.path.insert(0,str(HERE))
    import panel_api as panel
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,mode=0o700)
    require(HOME.stat().st_mode & 0o077 == 0, "private working directory")
    with (OUT/"queue.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rev, = sys.argv[1:]
        for path in (Path(__file__),HERE/"panel_api.py",HERE/"terminal_tasks.json"):
            original = sp.check_output(["git","-C",panel.ROOT,"show",rev+":"+str(path.relative_to(panel.ROOT))])
            require(original==path.read_bytes(),path)
        manifest = json.loads((HERE/"terminal_tasks.json").read_text())
        os.environ["PATH"] = str(HOME/"venv/bin")+":"+os.environ["PATH"]
        os.environ["CONTAINERS_CONF_OVERRIDE"] = str(HOME/"compose.conf")
        for name,digest in sorted(manifest.items()):
            if not digest or (OUT/(name+".json")).exists():
                continue
            if reviewed_unscored_trial(name):
                continue
            partial = OUT/(name+".partial.json")
            if partial.exists():
                prior = json.loads(partial.read_text())
                require(prior["task"]==name and prior["performance_complete"] is False and
                        prior["exception"]=="AgentTimeoutError" and prior["reward"] is not None and
                        prior["interrupted_turn"]["finish"]=="cancel", "invalid partial receipt")
                continue
            while (OUT/"pause").exists():
                time.sleep(5)
            task = HOME/"tb/terminal-bench"/name
            require(tree(task)==digest,name)
            require(hashlib.sha256(Path("compose.conf").read_bytes()).hexdigest()==
                    "46a9437c0293e9735ed26701115af5b76cab6773108ff7473d0d324180ad4623","compose")
            # Private Harbor 0.31.0 venv. Only the Podman info preflight
            # timeout changes from 10 to 60 seconds, before trial creation.
            provider = HOME/"venv/lib/python3.12/site-packages/harbor/environments/podman.py"
            require(hashlib.sha256(provider.read_bytes()).hexdigest() ==
                    "0e6d947ba7d27263bf9c5303338c86776b9de745ff168ffcff545c2ff64c9bde",
                    "Podman preflight")
            freeze = sp.check_output(["uv","pip","freeze","--python","venv/bin/python"])
            require(hashlib.sha256(freeze).hexdigest()=="354df0d5424cd336a0aaf3cee74c5d766610362dcceb64886af22fd03580a2ce","Harbor")
            harbor_config(name)
            state = dict(task=name,revision=rev,controller=os.getpid(),started=time.time())
            write(OUT/"active.json",state)
            print("starting",name,flush=True)
            trial(panel,task,state)
            print("completed",name,state["reward"],flush=True)
            write(OUT/"active.json",dict(idle=True,last=name))
            time.sleep(15)
        write(OUT/"active.json",dict(complete=True))


if __name__=="__main__":
    if sys.argv[1:2]==["server"]:
        server()
    else:
        main()
