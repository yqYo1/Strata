"""Single-use safety checks before resuming the ordinary Unbound survey."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import resource
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE/"row_int")]
from capture import LOCK, STATE, SOURCE, inputs
from run import IC, ROOT, env, check, git, digest

# One in-order queue, two independent chunk lengths and an odd tail.
FIXTURE = b"""
#include <sycl/sycl.hpp>
#include <vector>
#include <iostream>
int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero) return 2;
    int *p=sycl::malloc_device<int>(2048,q);
    if(!p) return 3;
    std::vector<int> a(2048), b(2048);
    for(int n : {2048,1005}) {
        for(int i=0;i<n;i++) a[i]=i+n;
        q.memcpy(p,a.data(),n*sizeof(int));
        q.parallel_for(sycl::range<1>((n+63)/64*64), [=](sycl::id<1> id){
            int i=id[0]; if(i<n) p[i]+=i;
        });
        q.memcpy(b.data(),p,n*sizeof(int)).wait_and_throw();
        for(int i=0;i<n;i++) if(b[i]!=2*i+n) return 4;
    }
    sycl::free(p,q);
    std::cout<<"checked 3053 "<<name<<std::endl;
}
"""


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
        for name in ("idle_check.py","panel_api.py","terminal_idle.py"):
            check(git(ROOT,"show",rev+":bench/sycl/"+name)==(HERE/name).read_bytes(),name)
        inputs()
        child=env()
        child.update(HOME=tmp, STRATA_QWEN4_LAYER_MAJOR="0", STRATA_SYCL_BMG_EXPERT_WINDOW="0",
                     STRATA_QWEN4_PREFILL_REPORT="1",STRATA_KEEP_LEFTOVERS="1",STRATA_ROPE_TABLE="1")
        if os.environ["IDLE_CHECK"]=="queue":
            src=Path(tmp)/"queue.cpp"
            src.write_bytes(FIXTURE)
            exe=Path(tmp)/"queue"
            sp.run([IC+"/bin/icpx","-std=c++20","-fsycl","-O2",src,"-o",exe],
                   cwd=tmp,env=child,timeout=90,check=True)
            sha=digest(exe)
            print(rev,digest(src),exe.stat().st_size,sha,flush=True)
            child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                         UR_LOG_TRACING="level:info;flush:info;output:stderr")
            check(src.read_bytes()==FIXTURE and digest(exe)==sha,"fixture changed")
            out,trace=bounded([exe],child,b"",60)
            print(out,trace.count(b"urEnqueueKernelLaunch"),trace.count(b"urEnqueueUSMMemcpy"))
            check(b"checked 3053" in out and trace.count(b"urEnqueueKernelLaunch")>=2
                  and trace.count(b"urEnqueueUSMMemcpy")>=4,"trace incomplete")
            return
        check(os.environ["IDLE_CHECK"]=="model","mode")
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
        wire=b"".join(b"GEN 1 temperature=0 "+b",".join(ids[:n])+b"\n" for n in (1665,4719))+b"QUIT\n"
        print(rev,hashlib.sha256(wire).hexdigest(),flush=True)
        check(digest(Path(cfg["exe"]))=="5c9a603db8634e2b93b137be4bb4f51dff6a2abd85e30fdaad3af897cb19cbf0","G25")
        out,trace=bounded([cfg["exe"],"--serve",*args,"--kv-resident","20480"],child,wire,300)
        done=re.findall(rb"^DONE .+$",out,re.M)
        reports=re.findall(rb"Q4 prefill calls=.+",trace)
        print(done,reports)
        check(len(done)==len(reports)==2 and b"ERR " not in out,"requests")
        for n,line,report in zip((1665,4719),done,reports):
            f=line.split()
            check(int(f[1])==1 and int(f[2])==n and int(f[8])+int(f[14])==n
                  and (int(f[8])==0 if n==1665 else int(f[8])==1665 and int(f[14])==3054)
                  and b"route=ordinary width=0" in report and (n==1665 or b"begin=1665 count=3053 " in report),"continuation")


if __name__=="__main__":
    main()
