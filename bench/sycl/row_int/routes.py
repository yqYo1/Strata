"""Observe checked, complete G25 doorbell inputs before CPU service."""
import array
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import BUILD, SOURCE, LOCK, check, command, digest, env, inputs

VERIFY = SOURCE/"engine/sycl/src/core/verify.cpp"
SAVE = r"""
        if (const char* path = std::getenv("STRATA_ROW_ROUTES")) {
            if (tb || n!=T || G!=1 || n<1 || n>8 || g.n_embd!=2048 ||
                g.n_expert!=256 || ss.k!=8 || !h_res_ || l<0 || l>=40)
                throw std::runtime_error("unexpected row capture");
            std::FILE* f=std::fopen(path,"ab");
            if (!f) throw std::runtime_error("route file");
            int32_t header[]={int32_t(l),n};
            bool ok=std::fwrite(header,4,2,f)==2 &&
                std::fwrite(h_res_+l*256,4,256,f)==256 &&
                std::fwrite(h_ids_,4,n*8,f)==size_t(n*8) &&
                std::fwrite(h_w_,4,n*8,f)==size_t(n*8) &&
                std::fwrite(h_x_,4,n*2048,f)==size_t(n*2048);
            if (std::fclose(f) || !ok) throw std::runtime_error("short route write");
        }
"""


def render():
    text=VERIFY.read_text()
    publish="if (remote_opt_ || always_publish_)"
    anchor='        progress_at("verify window: the CPU experts of layer", l);'
    check(text.count(publish)==text.count(anchor)==1,"probe anchors")
    return text.replace(publish,"if (!lean || remote_opt_ || always_publish_)").replace(anchor,SAVE+anchor)


def inspect(path):
    widths=[]
    hits=total=0
    digest_res=[]
    check(0<path.stat().st_size<64<<20,"capture extent")
    with path.open("rb") as f:
        while f.tell()<path.stat().st_size:
            for l in range(40):
                layer,n=struct.unpack("<ii",f.read(8))
                check(layer==l and 1<=n<=8,"layer or width")
                if not l:
                    widths.append(n)
                check(widths[-1]==n,"window width")
                res=struct.unpack("<256i",f.read(1024))
                if len(widths)==1:
                    digest_res.append(res)
                check(digest_res[l]==res,"placement changed")
                ids=struct.unpack(f"<{8*n}i",f.read(32*n))
                w=struct.unpack(f"<{8*n}f",f.read(32*n))
                x=array.array("f")
                x.fromfile(f,n*2048)
                check(all(0<=e<256 for e in ids) and
                      all(len(set(ids[i:i+8]))==8 for i in range(0,len(ids),8)),"router ids")
                check(all(math.isfinite(v) and v>=0 for v in w) and min(sum(w[i:i+8]) for i in range(0,len(w),8))>0,"weights")
                check(all(map(math.isfinite,x)) and any(x),"activation")
                hits+=sum(res[e]>=0 for e in ids)
                total+=len(ids)
    check(widths and max(widths)>1,"multi-token coverage")
    print("routes",path.stat().st_size,digest(path),widths,hits,total,flush=True)


def main():
    inputs()
    work=Path(tempfile.mkdtemp(prefix="strata-route-"))
    print(work,flush=True)
    os.environ["STRATA_ROW_OBSERVER"]=str(work)
    from observe import assets, request, launch
    del os.environ["STRATA_ROW_OBSERVER"]
    source,obj,exe=[work/s for s in ("verify.cpp","verify.o","strata")]
    source.write_text(render())
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    line,=[s for s in lines if s.endswith(" -c "+str(VERIFY))]
    flags=shlex.split(line)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata" and link.count("libstrata_engine.a")==2,"link")
    link[link.index("-o")+1]=exe
    link.insert(link.index("libstrata_engine.a"),obj)
    environment=env()
    for args in (flags[:flags.index("-MD")]+["-iquote",VERIFY.parent,"-o",obj,"-c",source],link):
        command(args,BUILD,environment,900)
        print(args[0],"done",flush=True)
    def identity():
        return {p.name:(p.stat().st_size,digest(p)) for p in (source,obj,exe)}
    record=identity()
    print(record,flush=True)
    def verify():
        inputs()
        check(record==identity() and source.read_text()==render(),"observer inputs")
    verify()
    def stamps():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for p in assets(check_only=True) for s in (p.stat(),)]
    before=stamps()
    assets()
    wire=request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d","request")
    wire=wire.replace(b"GEN 8 ",b"GEN 32 ",1)
    args,child=launch()
    path=work/"routes.bin"
    child.update(STRATA_ROW_ROUTES=str(path),STRATA_DOORBELL_CHECK="1")
    verify()
    check(before==stamps() and not path.exists() and args[0]==exe,"launch")
    print("launch",hashlib.sha256(wire).hexdigest(),flush=True)
    start=int(time.time())
    try:
        r=subprocess.run(args,input=wire,env=child,cwd=SOURCE/"terminal",capture_output=True,timeout=540)
    finally:
        log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",log,re.I),"driver")
    print(r.returncode,r.stdout[-360:],r.stderr[-600:],flush=True)
    check(r.returncode==0 and len(r.stderr)<1<<24 and b"READY " in r.stdout and b"ERR " not in r.stdout
          and re.search(rb"^DONE 32 32769 ",r.stdout,re.M) and b"refilled=957" in r.stderr
          and not re.search(rb"UR_RESULT_ERROR|device lost|SYCL exception|FATAL ",r.stderr),"capture request")
    inspect(path)
    verify()
    check(before==stamps(),"assets changed")
    for p in (exe,obj,source):
        p.unlink()
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
