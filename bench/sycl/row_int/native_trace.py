"""Localize the first routing and activation change between G25 swap budgets."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import BUILD, LOCK, check, digest, inputs
os.environ.update(STRATA_ROW_OBSERVER=str(BUILD),STRATA_ROW_OVERLAY=str(BUILD))
from placement import PROFILE, assets, request, stamp, trial

EXPECTED={
    96:("1e49b895bf859e52f3e1deab4979cc7cae68a06fcb0e1f09d546d331afccc8cf",815689,1069760),
    16:("0ba000b5c849a6bff778bb13f0fe826290d5a4c66e1981c1cfbd3c1a2185ea37",821030,1122240),
}


def inspect(cap,wire):
    inputs()
    check((BUILD/"strata").stat().st_size==165243984 and
          digest(BUILD/"strata")=="5c9a603db8634e2b93b137be4bb4f51dff6a2abd85e30fdaad3af897cb19cbf0","native")
    with tempfile.TemporaryDirectory(prefix="strata-native-hash-") as tmp:
        path=Path(tmp)/"layers"
        (slots,tokens,drafts,total,_),hits,stderr=trial(PROFILE,wire,1420,4,True,True,cap,trace=path)
        key=hashlib.sha256(b",".join(tokens)).hexdigest()
        print("output",cap,key,hits,total,drafts,flush=True)
        check(slots==2244 and (key,hits,int(total))==EXPECTED[cap],"changed work")
        tables=re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",stderr,re.M)
        check(tables and set(tables)=={(b"10240",b"2244")},"residency")
        check(0<path.stat().st_size<16<<20,"hash limit")
        layers=[line.split() for line in path.read_bytes().splitlines()]
        routes=[line.split()[2:] for line in stderr.splitlines() if line.startswith(b"Q4 routes ")]
        print("trace",cap,len(tables),len(layers),len(routes),digest(path),flush=True)
        check(len(layers)==len(routes) and len(layers)%40==0,"coverage")
        seen=0
        for i,(layer,route) in enumerate(zip(layers,routes)):
            check(len(layer)==7 and layer[1:3]==route[:2] and int(layer[1])==i%40 and
                  len(route)==2+8*int(layer[2]),"indices")
            ids=bytearray()
            for v in route[2:]:
                x=int(v,16)
                check(x<512,"placement")
                seen+=x>>8
                ids.extend((x&255,0,0,0))
            h=1469598103934665603
            for byte in ids:
                h=((h^byte)*1099511628211)&0xffffffffffffffff
            check(h==int(layer[4],16),"id hash")
        check(seen==hits and sum(len(r)-2 for r in routes)==int(total),"plan totals")
        return tokens,layers,routes


def main():
    inputs()
    paths=assets(True)
    stamps=stamp(paths)
    assets()
    wire=request().replace(b"GEN 8 ",b"GEN 4096 ",1)
    check(hashlib.sha256(wire).hexdigest()=="a3cf5ae81cdad1e37b79b2919d5f847c1a79d8054551ba2b47d51ff9d552bf88","wire")
    results=[]
    for cap in (96,16):
        check(stamp(paths)==stamps,"assets")
        results.append(inspect(cap,wire))
        check(stamp(paths)==stamps,"changed assets")
    (a,x,r),(b,y,s)=results
    def first(left,right):
        return next((i for i,(u,v) in enumerate(zip(left,right)) if u!=v),min(len(left),len(right)))
    print("token",first(a,b),flush=True)
    j=first(r,s)
    print("plan",j,x[j],y[j],r[j],s[j],flush=True)
    for k,label in ((3,"activation"),(4,"ids"),(5,"weights"),(2,"width")):
        i=first([line[k] for line in x],[line[k] for line in y])
        print(label,i,x[i],y[i],flush=True)
    inputs()
    print("TRACE PASS",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
