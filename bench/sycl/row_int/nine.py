"""Compare window 4 expert 9 with the original dequantized model."""
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from nine_build import HERE, LOCK, check, inputs, manifest, sources
from run import ROOT, digest, git
from native_trace import EXPECTED
from observe import PACK, assets, request, launch
from placement import stamp, timed

REV="11cb3b57fb91b1d1a6ceb2ad32e9bca1ba3533be"
WORK=Path("/tmp/strata-nine-naiuclje")
PRODUCTS={
  "expert_source.cpp": [
    193113,
    "7cebc9bbbe803eb482a97affd3781ba7d4ceea21b9ce8c965488498d3fa99416"
  ],
  "expert_source.o": [
    479520,
    "85a016499caf6b1b7954d9ef2dcd91c229c62d16f3292c7779b54ace69561d63"
  ],
  "strata": [
    165252536,
    "90ac8e599c02e323d9f7b0068ea652fdf85b3124aeb38ef121e710b702b6fa8b"
  ],
  "verify.cpp": [
    278646,
    "64bf31ac06a801da9fcc17f4a79c141b1934fe92239c6c3c0a0aa785f66d2d09"
  ],
  "verify.o": [
    956376,
    "1ce53e14e674ad55e34aa7aef5c05262d70537b1759edc79eafe81f1e90c901e"
  ]
}


def verify():
    inputs()
    for name in (HERE.relative_to(ROOT),Path("include/strata/sycl")):
        changes=git(ROOT,"diff","--name-only",REV,"HEAD","--",str(name)).decode().splitlines()
        check(all(p=="bench/sycl/row_int/nine.py" for p in changes),changes)
    check(manifest(WORK)==PRODUCTS,"build identity")
    for path,source in sources().items():
        check((WORK/path.name).read_text()==source,"render")


def fnv(data):
    h=1469598103934665603
    for b in data:
        h=(h^b)*1099511628211 & ((1<<64)-1)
    return f"{h:016x}"


def capture(cap,wire):
    args,child=launch()
    args[0]=WORK/"strata"
    args[args.index("--kv")+1]="int8"
    args[args.index("--adapt-every")+1]="4"
    args+=["--adapt-swaps",str(cap),"--adapt-async","0","--pcie-frac","0"]
    with tempfile.TemporaryDirectory(prefix="strata-nine-data-") as folder:
        root=Path(folder)
        child.update(STRATA_DOORBELL_CHECK="1",STRATA_QWEN4_RES_CHECK="1",STRATA_NINE=folder,
                     STRATA_LAYER_HASH_FILE=str(root/"layers"))
        print("start",cap,flush=True)
        start=int(time.time())
        try:
            r=timed(args,child,wire)
        finally:
            log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
            check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",log,re.I),"driver")
        print(r.returncode,r.stdout[-180:],r.stderr[-540:],flush=True)
        check(not r.returncode and b"ERR " not in r.stdout and not re.search(
            rb"validation.*error|checksum mismatch|device lost",r.stderr,re.I),"process")
        receipt,=re.findall(rb"^NINE slot=(-?\d+) rows=(\d+)$",r.stderr,re.M)
        slot,rows=map(int,receipt)
        done,=re.findall(rb"^DONE .+$",r.stdout,re.M)
        d=done.split()
        ids=re.findall(rb"^T (\d+)$",r.stdout,re.M)
        key=hashlib.sha256(b",".join(ids)).hexdigest()
        print("capture",cap,slot,rows,key,flush=True)
        check((key,int(d[9]),int(d[10]))==EXPECTED[cap] and d[14]==b"32769" and d[8]==b"0" and
              d[5]==b"stop" and d[6:8]==([b"1632",b"2018"] if cap==96 else [b"1691",b"2117"]),"work")
        tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",r.stderr,re.M)
        check(len(tables)==(331 if cap==96 else 347) and set(tables)=={(b"10240",b"2244")},"maps")
        lines=(root/"layers").read_text().splitlines()
        check(len(lines)==(53000 if cap==96 else 55600) and
              lines[161].split()[:5]==["4","1","4","55d6e228eaf05c1d","f8cf5cf8961a2cf3"] and
              lines[162].split()[3]==("a1c3e6548dd6beb0" if cap==96 else "95e99e041512bed6"),"layers")
        raw={p.name:p.read_bytes() for p in root.iterdir() if p.name!="layers"}
        sizes=dict(x=32768,xq=9216,ids=128,blob=3088384)
        if cap==96:
            check(0<=slot<2244 and rows==4,"GPU")
            sizes.update({k+str(i):n for i in range(4) for k,n in (("hq",576),("gpu",8192))})
        else:
            check(slot<0 and not rows,"CPU")
            sizes.update(hidden=8192,packed=2336,replay=32768)
            sizes.update({k+str(i):n for i in range(4) for k,n in (("act",2176),("cpu",8192))})
            check(raw["replay"]==b"".join(raw[f"cpu{i}"] for i in range(4)),"host replay")
        check({k:len(v) for k,v in raw.items()}==sizes,"sizes")
        check(fnv(raw["x"])=="55d6e228eaf05c1d" and fnv(raw["ids"])=="f8cf5cf8961a2cf3","inputs")
        print("snapshot",hashlib.sha256(b"".join(raw[k] for k in sorted(raw))).hexdigest(),flush=True)
        return raw


# Local reference functions from our G18 5179cf93ca rows.py.
require=check
def unpack(blob, kind):
    """Reconstruct values directly from GGML block fields, without native dot kernels."""
    stride = {8: 34, 9: 36, 12: 144, 14: 210, 15: 292}[kind]
    require(blob and len(blob) % stride == 0, "partial quant block")
    for start in range(0, len(blob), stride):
        block = blob[start:start+stride]
        if kind in (8, 9):
            scale, = struct.unpack_from("<e", block)
            for q in struct.unpack_from("<32b", block, stride-32):
                yield scale*q
        elif kind == 15:
            scale, = struct.unpack_from("<f", block)
            codes = struct.unpack_from("<256b", block, 4)
            require(tuple(sum(codes[i:i+16]) for i in range(0, 256, 16)) ==
                    struct.unpack_from("<16h", block, 260), "Q8_K sums")
            for q in codes:
                yield scale*q
        elif kind == 12:
            d, minimum = struct.unpack_from("<ee", block)
            s = block[4:16]
            for g in range(8):
                if g < 4:
                    scale, bias = s[g] & 63, s[4+g] & 63
                else:
                    scale = (s[4+g] & 15) | ((s[g-4] >> 6) << 4)
                    bias = (s[4+g] >> 4) | ((s[g] >> 6) << 4)
                offset = 16 + 32*(g//2)
                for q in block[offset:offset+32]:
                    yield d*scale*((q >> (4*(g % 2))) & 15) - minimum*bias
        else:
            d, = struct.unpack_from("<e", block, 208)
            scales = struct.unpack_from("<16b", block, 192)
            for i in range(256):
                half, j = divmod(i, 128)
                lane, col = divmod(j, 32)
                lo = block[half*64 + (lane % 2)*32 + col] >> (4*(lane//2))
                hi = block[128 + half*32 + col] >> (2*lane)
                yield d*scales[i//16]*((lo & 15) + 16*(hi & 3) - 32)


def simulate_q81(hidden, even=False):
    # Hold the CPU SwiGLU result fixed. Model FP32 quotient, integer rounding
    # and half storage independently of the native implementations.
    def cast(fmt, x):
        return struct.unpack(fmt, struct.pack(fmt, x))[0]
    values = []
    for i in range(0, len(hidden), 32):
        block = hidden[i:i+32]
        d = cast("<f", max(map(abs, block))/127)
        stored = cast("<e", d)
        for x in block:
            q = cast("<f", x/d) if d else 0.
            code = round(q) if even else math.copysign(math.floor(abs(q)+0.5), q)
            values.append(stored*max(-127, min(127, code)))
    return values


def errors(a, b):
    require(len(a) == len(b) and all(map(math.isfinite, a)) and all(map(math.isfinite, b)), "bad vector")
    diff = [x-y for x, y in zip(a, b)]
    return [sum(x != 0 for x in diff), max(map(abs, diff)), math.hypot(*diff)/math.hypot(*b)]


def project(data, kind, vectors, rows):
    stride = len(data)//rows
    result = [[] for _ in vectors]
    for r in range(rows):
        weight = list(unpack(data[r*stride:(r+1)*stride], kind))
        for x, y in zip(vectors, result):
            y.append(math.fsum(a*b for a, b in zip(x, weight, strict=True)))
    return result



def compare(gpu,cpu):
    for field in ("x","xq","ids","blob"):
        check(gpu[field]==cpu[field],field)
    meta=(PACK/"pack/native_experts.txt").read_text().splitlines()[2].split()
    layer,gu,down,_,size,*offsets=map(int,meta)
    check((layer,gu,down,size)==(1,8,14,3088384),"layout")
    planes=[]
    with (PACK/"trunk40.gguf").open("rb") as f:
        for offset,n in zip(offsets,(1114112,1114112,860160),strict=True):
            f.seek(offset+9*n)
            planes.append(f.read(n))
    check(b"".join(planes)==gpu["blob"],"GGUF bytes")
    print("GGUF",hashlib.sha256(gpu["blob"]).hexdigest(),flush=True)
    for i in range(4):
        x=struct.unpack_from("<2048f",cpu["x"],8192*i)
        a=list(unpack(cpu[f"act{i}"],8))
        b=list(unpack(gpu["xq"][2304*i:2304*(i+1)],9))
        h=struct.unpack_from("<512f",cpu["hidden"],2048*i)
        hc=list(unpack(cpu["packed"][584*i:584*(i+1)],15))
        hg=list(unpack(gpu[f"hq{i}"],9))
        yc,yg=[struct.unpack("<2048f",src[f"{name}{i}"]) for src,name in ((cpu,"cpu"),(gpu,"gpu"))]
        gate,up=[project(data,8,(x,a,b),512) for data in planes[:2]]
        href,hcpu,hgpu=[[g*u/(1+math.exp(-g)) for g,u in zip(gs,us)] for gs,us in zip(gate,up)]
        sim=simulate_q81(h)
        ref,c,g,counter=project(planes[2],14,(href,hc,hg,sim),2048)
        for label,p,q in (("input",a,b),("cpuGU",h,hcpu),("gpuGUinput",hcpu,hgpu),
                          ("down",hc,hg),("sim",sim,hg),("even",simulate_q81(h,True),hg),
                          ("cpuDot",yc,c),("gpuDot",yg,g),("counter",counter,yg),
                          ("diff",yc,yg),("cpuRef",yc,ref),("gpuRef",yg,ref),
                          ("residual",[v-w for v,w in zip(yc,yg)],[v-w for v,w in zip(c,g)])):
            print("error",i,label,"%d %.9g %.9g"%tuple(errors(p,q)),flush=True)


def main():
    verify()
    paths=assets(True)
    baseline=stamp(paths)
    assets()
    wire=request().replace(b"GEN 8 ",b"GEN 4096 ",1)
    check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","wire")
    data={}
    for cap in (96,16):
        verify()
        check(stamp(paths)==baseline,"assets")
        data[cap]=capture(cap,wire)
        check(stamp(paths)==baseline,"post")
    compare(data[96],data[16])
    verify()
    check(stamp(paths)==baseline,"final")
    print("NINE PASS",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
