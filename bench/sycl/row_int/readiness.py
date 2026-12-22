"""Correctness only: arbitrary row-v1 prompt segments, native cache and short reads."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import inputs, sources, manifest
from capture import HERE, SOURCE, LOCK, check, digest
from run import ROOT, git
from observe import MODEL, WORK, launch, assets, request
from sweep import OVERLAY, READY, stamp

BUILD_REV = None
PRODUCTS = None


def verify():
    inputs()
    check(BUILD_REV and PRODUCTS, "missing committed build receipt")
    git(ROOT, "merge-base", "--is-ancestor", BUILD_REV, sys.argv[1])
    changes = git(ROOT, "diff", "--name-only", BUILD_REV, "HEAD", "--",
                  "bench/sycl/row_int", "include/strata/sycl").decode().splitlines()
    check(all(p=="bench/sycl/row_int/readiness.py" for p in changes), changes)
    check(manifest(WORK)==PRODUCTS, "build products")
    for path, text in sources().items():
        check((WORK/path.name).read_text()==text, path)


def prompts():
    wire = request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d", "fixture")
    raw = list(map(int,wire.splitlines()[0].split()[-1].split(b",")))
    body = [i for i in raw if i<248045]
    check(len(body)>32000, "fixture body")
    # Different first tokens prevent accidental cross-case hits. The final
    # turn marker creates a real checkpoint followed by a 65-token segment.
    for count in (1,64,65,2047,2048,2049,4095,4096,4097,32767,32768,32769):
        yield str(count), [count]+(body*2)[:count]
    split = [50001]+body[:4096]+[248045]+body[:65]
    yield "split", split
    yield "branch", split[:-2]+[101,102]
    yield "cold-branch", [50002]+body[:8]
    yield "replay", split[:-2]+[101,102]


def check_case(label, ids, lines, log):
    done, = [s.split() for s in lines if s.startswith(b"DONE ")]
    out = [int(s.split()[1]) for s in lines if s.startswith(b"T ")]
    reused = int(done[8])
    check(int(done[1])==len(out) and 0<len(out)<=8 and done[5] in (b"length",b"stop"), done)
    check(int(done[2])==len(ids)==int(done[14])+reused and
          [s.strip() for s in lines if s.startswith(b"REUSED ")]==[b"REUSED %d"%reused], "input accounting")
    check(b"ROWGPU visits=" in log and not re.search(
        rb"validation.*error|device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped",log,re.I), "validation")
    segments = [(int(a),int(b),kind) for a,b,kind in re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$", log,re.M)]
    pos = reused
    for a,b,kind in segments:
        check(a==pos and a<b<=len(ids)-1 and kind in (b"verify",b"layer"), "segment")
        check(kind==b"verify" or b-a>2048, "short route")
        pos=b
    check(pos==len(ids)-1,"coverage")
    layers = sum(b-a for a,b,k in segments if k==b"layer")
    sweeps = re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$",log,re.M)
    planes = re.findall(rb"^ROWPLANES \d+ (\d+)$",log,re.M)
    check(len(sweeps)==len(planes) and sum(map(int,planes))==layers*8*40 and
          all(int(a)+int(b)==19524485120 for a,b in sweeps), "layer coverage")
    print(label,"reuse",reused,"routes",segments,"sweeps",len(sweeps),"ids",out,flush=True)
    if label.isdigit():
        check(not reused, "unexpected hit")
    if label=="split":
        check(segments==[(0,4097,b"layer"),(4097,4162,b"verify")], "handoff")
    if label=="branch":
        check(reused==4097 and segments==[(4097,4162,b"verify")], "checkpoint")
    return out, layers


def main():
    verify()
    check(OVERLAY.parent==MODEL and digest(OVERLAY/"ready.json")==READY,"overlay")
    files=json.loads((OVERLAY/"ready.json").read_text())["files"]
    paths=assets(True)+[OVERLAY/name for name in files]+[OVERLAY/"ready.json"]
    baseline=stamp(paths)
    assets()
    for name,h in files.items():
        check(digest(OVERLAY/name)==h,name)
    cases=list(prompts())
    args,child=launch()
    args[args.index("--max-context")+1]="1048576"
    args[args.index("--prefill")+1]="2048"
    args+=["--kv-resident","20480","--pcie-frac","0","--adapt-async","0"]
    child.update(STRATA_ROPE_TABLE="1",STRATA_ROW_SWEEP="5",STRATA_ROW_OVERLAY=str(OVERLAY),
                 STRATA_ROW_REPORT="1",STRATA_ROW_WORDS="2",STRATA_ROW_PREFILL_CACHE="1",
                 STRATA_ROW_MIXED_AUDIT="1",STRATA_ROW_PROCESS_CPU="1",STRATA_ROW_POOL="4",
                 STRATA_SH_STREAM="0",STRATA_ROW_SKIP_Q8="1",STRATA_ROW_PLANES="7",
                 STRATA_QWEN4_LM_MAX_W="8192",STRATA_DOORBELL_CHECK="1")
    check(args[args.index("--prompt-cache")+1]=="2", "cache")
    verify()
    check(stamp(paths)==baseline,"assets")
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen(args,env=child,cwd=SOURCE/"terminal",stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,stderr=log)
        def timeout(*_):
            raise TimeoutError("row readiness")
        signal.signal(signal.SIGALRM,timeout)
        try:
            signal.alarm(300)
            for line in p.stdout:
                if line.startswith(b"READY "):
                    print(line[:250],flush=True)
                    check(b"1048576" in line, "context")
                    break
            else:
                raise RuntimeError("startup")
            results={}
            last=0
            for label,ids in cases:
                signal.alarm(300)
                p.stdin.write(("GEN 8 temperature=0 "+",".join(map(str,ids))+"\n").encode())
                p.stdin.flush()
                lines=[]
                for line in p.stdout:
                    if line==b"ROWEND\n":
                        break
                    check(not line.startswith(b"ERR ") and len(lines)<100000 and log.tell()<64<<20,line[:200])
                    lines.append(line)
                else:
                    raise RuntimeError("no ROWEND")
                end=log.tell()
                results[label]=check_case(label,ids,lines,os.pread(log.fileno(),end-last,last))
                last=end
            check(results["branch"][0]==results["replay"][0],"branch repeat")
            check(results["32769"][1]==32769,"multiple macro-windows")
            p.stdin.write(b"QUIT\n")
            p.stdin.flush()
            check(p.wait(timeout=60)==0,"exit")
        except BaseException:
            print(os.pread(log.fileno(),1600,max(0,log.tell()-1600)),flush=True)
            raise
        finally:
            signal.alarm(0)
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    verify()
    check(stamp(paths)==baseline,"assets")
    print("ROUTE COVERAGE PASS")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
