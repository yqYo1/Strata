"""Single-use safety checks before resuming the ordinary Unbound survey."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import resource
import shlex
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE/"row_int")]
from capture import LOCK, STATE, SOURCE, inputs
from run import IC, ROOT, env, check, git, digest

def bounded(args, child, wire, seconds):
    with tempfile.TemporaryFile() as log:
        def limit():
            resource.setrlimit(resource.RLIMIT_FSIZE,(64<<20,64<<20))
        r=sp.run(args,env=child,cwd=SOURCE/"terminal",input=wire,stdout=sp.PIPE,
                 stderr=log,timeout=seconds,preexec_fn=limit)
        check(log.tell()<64<<20,"log cap")
        log.seek(0)
        trace=log.read()
    print("exit",r.returncode,"log bytes",len(trace),"CPU s",os.times()[2:4],flush=True)
    if r.returncode:
        print(trace[-800:])
    check(r.returncode==0 and not re.search(rb"validation.*error|device lost|UR_RESULT_ERROR|stall report|ZE_RESULT_ERROR",trace,re.I),"runtime")
    return r.stdout,trace


def main():
    rev,=sys.argv[1:]
    with LOCK.open("r") as lock, tempfile.TemporaryDirectory(prefix="idle-check-") as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("idle_check.py","idle_group.cpp","panel_api.py","terminal_idle.py"):
            check(git(ROOT,"show",rev+":bench/sycl/"+name)==(HERE/name).read_bytes(),name)
        inputs()
        child=env()
        child.update(HOME=tmp, STRATA_PF_XMX="1", STRATA_PF_XMX_GU_MAX="2049",
                     STRATA_PREFILL_STREAM_ALL="0", STRATA_QWEN4_LAYER_MAJOR="0", STRATA_SYCL_BMG_EXPERT_WINDOW="0",
                     STRATA_QWEN4_PREFILL_REPORT="1",STRATA_KEEP_LEFTOVERS="1",STRATA_ROPE_TABLE="1")
        if os.environ["IDLE_CHECK"]=="queue":
            src=HERE/"idle_group.cpp"
            build=STATE/"build"
            lines=sp.check_output(["/usr/bin/ninja","-t","commands","q4_dflash2_parity"],
                                  cwd=build,text=True).splitlines()
            flags,=[shlex.split(line) for line in lines if line.endswith(" -c "+str(Path.home()/
                    "ghq/github.com/yqYo1/Strata/.worktree/q4-df2-panel/bench/sycl/q4_dflash2/parity.cpp"))]
            link=shlex.split(lines[-1])[2:-2]
            obj=Path(tmp)/"group.o"
            exe=Path(tmp)/"group"
            at=link.index("-o")
            check(flags[0]==link[0]==IC+"/bin/icpx" and link[at-1].endswith("/parity.cpp.o")
                  and link[at+1]=="q4_dflash2_parity","link")
            link[at-1]=obj
            link[at+1]=exe
            sp.run(flags[:flags.index("-MD")]+["-c",src,"-o",obj],cwd=build,env=child,timeout=180,check=True)
            obj_sha=digest(obj)
            sp.run(link,cwd=build,env=child,timeout=900,check=True)
            inputs()
            sha=digest(exe)
            print(rev,digest(src),obj_sha,exe.stat().st_size,sha,flush=True)
            child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                         UR_LOG_TRACING="level:info;flush:info;output:stderr")
            check(src.read_bytes()==git(ROOT,"show",rev+":bench/sycl/idle_group.cpp") and digest(obj)==obj_sha and digest(exe)==sha,"fixture changed")
            out,trace=bounded([exe],child,b"",60)
            print(out,trace.count(b"urEnqueueKernelLaunch"),trace.count(b"urEnqueueUSMMemcpy"))
            check(b"checked 5554176" in out and trace.count(b"urEnqueueKernelLaunch")>=4
                  and trace.count(b"urEnqueueUSMMemcpy")>=16,"trace incomplete")
            return
        check(os.environ["IDLE_CHECK"]=="model","mode")
        # Repeat only the three-request safety check after lost terminal output.
        # Keep the original gates and emit a final receipt only after all pass.
        os.environ["STRATA_ROW_OBSERVER"]=str(STATE/"build")
        from observe import assets,request
        from panel_api import cached_config
        assets()
        path=STATE/"serve.json"
        check(digest(path)=="d1072d5d8ce7fe4cdf54acd9a44103e1ddcf2a2ab18ed7dbb5b317ca8f71a8da","config")
        cfg=cached_config(path)
        args=cfg["args"]
        for flag,value in (("--max-context","1048576"),("--prefill","2048")):
            args[args.index(flag)+1]=value
        child["STRATA_TRACE"]="1"
        source=request().replace(b"GEN 8 ",b"GEN 4096 ",1)
        check(hashlib.sha256(source).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","source")
        ids=source.splitlines()[0].split()[-1].split(b",")
        wire=b"".join(b"GEN 1 temperature=0 "+b",".join(ids[:n])+b"\n" for n in (2591,4687,7741))+b"QUIT\n"
        print(rev,hashlib.sha256(wire).hexdigest(),flush=True)
        check(digest(Path(cfg["exe"]))=="5c9a603db8634e2b93b137be4bb4f51dff6a2abd85e30fdaad3af897cb19cbf0","G25")
        out,trace=bounded([cfg["exe"],"--serve",*args,"--kv-resident","20480"],child,wire,300)
        check(trace.count(b"prompt experts on the grouped XMX GEMM")==1,"group dispatch")
        done=re.findall(rb"^DONE .+$",out,re.M)
        reports=re.findall(rb"Q4 prefill calls=.+",trace)
        print(done,reports)
        check(len(done)==len(reports)==3 and b"ERR " not in out,"requests")
        for n,prior,line,report in zip((2591,4687,7741),(0,2591,4687),done,reports):
            f=line.split()
            check(int(f[1])==1 and int(f[2])==n and int(f[8])+int(f[14])==n
                  and int(f[8])==prior and int(f[14])==n-prior
                  and f"begin={prior} count={n-prior-1} route=ordinary width=0".encode() in report,"continuation")
        print("PASS model", rev, hashlib.sha256(wire).hexdigest(), flush=True)


if __name__=="__main__":
    main()
