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

BUILD_REV = "6e6366ec8967594c5f5a7d4c21d6e235d5955a5d"
PRODUCTS = {'elementwise.dp.cpp': [56917, 'bbe8ca9c853e78f0bcfc625c0c7d51ffa27584b06509037ba804af6a7e87eeae'],
            'elementwise.dp.o': [345216, '27a865139a3da22fbc6bffe0718000633b99bb1b6b505bd1e4a1b1b9e142a27e'],
            'engine_device.o': [330368, 'b900e8ae989d825e1ed7c2a6835969df791935b493801efa1f113114834a3a94'],
            'engine_host.o': [96200, 'f4df61fc9c8b133a0e0a4ca438851a251048b12c0eb8f8d8f5e6a786e43273b6'],
            'expert_layout.cpp': [29801, 'b40639278b3be7cb5bc24e157fb3d1da08f51323b8a245d74f1bc51462437370'],
            'expert_layout.o': [90616, 'c93c69ed5b4a9ba9875a1a766190b37dce40ebcb2618f0c97cd67b9dac20628f'],
            'expert_source.cpp': [192529, 'dc4ee502369e4e197ebdbbcaaf1c2eae80a6e6ba168a71d5abdebd7142002e59'],
            'expert_source.o': [477784, 'fb7bfad2c78803b62cf6ed1f9854b3291d5912a0cbcda2252e694f6ce4e81a7b'],
            'generate.cpp': [1022798, 'a0162fd4152ededb6c21dde91554040c2d73158489aba3d1b0e902845910ee6b'],
            'generate.o': [2396864, 'fc514dd4f29b8d8b4f66cacf04f094b724bc4171494d1c5f6504bb1fcac24feb'],
            'prefill.cpp': [509686, '9e3bb08664b9500a0c5ca9f55163b4ca539abba526b96ee5335886f6fedcdabe'],
            'prefill.o': [1426640, '1bdc347794503cb2dbe3fa9f073af7b1aeb6db73f6afe2f407b015bf2d0e2812'],
            'qsa_prompt_attn_esimd.dp.cpp': [47880, '8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3'],
            'qsa_prompt_attn_esimd.dp.o': [724064, '2750d16f535b5c2380974bb61f7700d8d965988b9414b24a7b5e0e1e9b9fecb8'],
            'strata': [167420336, '1b66bb4709aede30feb8eccadc21f0b0a5b9f4a7085822820acf8613f0d75a37'],
            'sweep.o': [588872, '6bf2e407d2e3cf099a4a6aa9c7b2e41879d0e233724c9c84947699849523f198'],
            'usage_replay': [104120, 'b0f8f452d96fd68870ab94b7fb34f0cb6a230f0057469892ec18c6e2ec00ae7a'],
            'verify.cpp': [278750, '8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a'],
            'verify.o': [949432, 'f3e511fee5bd389c3ac3a75795ea4e064f9e29a03fcf28663251c1f3d48fc59c']}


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


CONTEXT = 1048576
TAIL = CONTEXT - 8 - 8
TURN = TAIL - 66


def prompts(tail=False):
    wire = request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d", "fixture")
    raw = list(map(int,wire.splitlines()[0].split()[-1].split(b",")))
    body = [i for i in raw if i<248045]
    check(len(body)>32000, "fixture body")
    if tail:
        ids = (body * ((TAIL + len(body) - 1) // len(body)))[:TAIL]
        ids[TURN] = 248045
        ids[-2:] = [101, 102]
        yield "limit", ids
        yield "alternate", ids[:-2] + [103, 104]
        yield "return", ids
        return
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
    if label in ("limit", "alternate", "return"):
        expected = [(TURN, TAIL-1, b"verify")]
        if label == "limit":
            expected.insert(0, (0, TURN, b"layer"))
        check(reused == expected[0][0] and segments == expected, "tail route")
        check(len(ids)==TAIL and len(out)==8 and done[5]==b"length", "incomplete tail")
        check(all(0 <= t < 248320 for t in out), "invalid tail token")
        print("tail accepted/offered", int(done[6]), int(done[7]), flush=True)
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
    mode = os.environ.get("STRATA_ROW_READINESS", "routes")
    check(mode in ("routes", "tail"), "readiness mode")
    tail = mode=="tail"
    cases=list(prompts(tail))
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
                signal.alarm(7200 if label=="limit" else 300)
                print("begin", label, len(ids), flush=True)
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
            if tail:
                check(results["limit"][0]==results["return"][0], "tail replay")
                signal.alarm(60)
                p.stdin.write(("GEN 9 temperature=0 "+",".join(map(str,ids))+"\n").encode())
                p.stdin.flush()
                error = p.stdout.readline()
                check(error == f"ERR prompt ({TAIL} tokens) + max_new (9) exceeds the context ({CONTEXT})\n".encode(),
                      error[:200])
                print("guard", error.strip(), flush=True)
            else:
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
    print("GEN TAIL PASS" if tail else "ROUTE COVERAGE PASS")


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
