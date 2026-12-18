"""Generate isolated AVX2 prefetch variants of the current decode projection."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pair import MODEL, READY
from run import HERE, ROOT, LOCK, IC, check, command, digest, env, guard

HEADERS=ROOT/"include/strata/sycl"


def variant(mode):
    code=(HEADERS/"qwen4_row_decode.hpp").read_text()
    code=code.replace("qwen4_row::decode",f"qwen4_row::arm{mode}")
    if mode:
        marker="int w=r/16*(k/32)+t, lane=r%16;"
        check(code.count(marker)==1,"prefetch anchor")
        distance=(0,8,32,8)[mode]
        hint="_MM_HINT_NTA" if mode==3 else "_MM_HINT_T0"
        code=code.replace(marker,marker+f"""
            // One prefetch per line, on the first half of each 16-row strip.
            if (!lane && w+{distance}<(n/16)*(k/32)) {{
                auto p=reinterpret_cast<const char*>(lo+(w+{distance})*64);
                for(int j=0;j<4;++j) _mm_prefetch(p+j*64,{hint});
                if constexpr(six) {{
                    auto h=reinterpret_cast<const char*>(hi+(w+{distance})*32);
                    for(int j=0;j<2;++j) _mm_prefetch(h+j*64,{hint});
                }}
            }}""")
    return code


def main():
    guard(overlay=True)
    def stamps():
        return {p.name:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for p in MODEL.iterdir() for s in [p.stat()]}
    baseline=stamps()
    check(digest(MODEL/"ready.json")==READY,"overlay")
    for name,h in json.loads((MODEL/"ready.json").read_bytes())["files"].items():
        check(digest(MODEL/name)==h,name)
    work=Path(tempfile.mkdtemp(prefix="strata-narrow-"))
    print(work,flush=True)
    for i in range(4):
        (work/f"arm{i}.hpp").write_text(variant(i))
    target=work/"component"
    environment=env()
    def verify():
        guard(overlay=True)
        check(stamps()==baseline,"overlay changed")
        for i in range(4):
            check((work/f"arm{i}.hpp").read_text()==variant(i),"render")
    verify()
    command([IC+"/bin/icpx","-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off","-pthread","-I",work,"-I",HEADERS,
             HERE/"narrow.cpp","-o",target],work,environment,120)

    def identity():
        return {p.name:(p.stat().st_size,digest(p)) for p in sorted(work.iterdir())}
    record=identity()
    print(record,flush=True)
    check(set(record)=={"component",*(f"arm{i}.hpp" for i in range(4))},"products")
    for order in (0,1):
        verify()
        check(identity()==record,"build")
        log=command([target,MODEL,str(order)],work,environment,240)
        print(log,flush=True)
        lines=iter(log.splitlines())
        for layer in (0,5):
            for rows in (1,2):
                for workers in (1,5):
                    fields=next(lines).split()
                    check(fields[:4]==["us",str(layer),str(rows),str(workers)] and
                          len(fields)==20 and all(0<float(v)<1e6 for v in fields[4:]),"sample")
        check(list(lines)==["PASS"],"receipt")
    verify()
    check(identity()==record,"retire")
    for name in record:
        (work/name).unlink()
    work.rmdir()
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
