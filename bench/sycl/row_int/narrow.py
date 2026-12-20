"""Generate isolated AVX2 gain and correction variants of the current decode projection."""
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
    old="dot[m]+=dot4(u,even)+dot4(v,odd);"
    check(code.count(old)==1,"projection anchor")
    base="acc[m]+=_mm256_mullo_epi32(gain,dot[m]+dot[m]-_mm256_mullo_epi32(offset,fill(total)));"
    check(code.count(base)==1,"block scale")
    scale=base
    if mode&1:
        code=code.replace(old,"""if constexpr(six) {
                        dot[m]+=dot4(u,even)+dot4(v,odd);
                    } else {
                        V partial=_mm256_add_epi16(_mm256_maddubs_epi16(u,fill(even)),
                                                  _mm256_maddubs_epi16(v,fill(odd)));
                        dot[m]=_mm256_add_epi16(dot[m],partial);
                    }""")
        # Each signed half holds 16 products with magnitude <= 30720.
        # Repeat twice the gain in both halves for one horizontal multiply-add.
        scale="""if constexpr(six) {
                    """+base+"""
                } else {
                    V twice=gain+gain;
                    V both=twice|_mm256_slli_epi32(twice,16);
                    V correction=_mm256_mullo_epi16(offset,gain);
                    // Intrinsic results have type __m256i. Keep subtraction in
                    // 32-bit lanes so a borrow cannot cross output columns.
                    acc[m]+=_mm256_sub_epi32(_mm256_madd_epi16(dot[m],both),
                                             _mm256_mullo_epi32(correction,fill(total)));
                }"""
    if mode&2:
        # Upper half of each offset or scaled correction is zero. Only the
        # signed low half of total (32 int8 values) contributes to the dot.
        for name in (["offset","correction"] if mode&1 else ["offset"]):
            mul=f"_mm256_mullo_epi32({name},fill(total))"
            check(scale.count(mul)==1,"correction")
            scale=scale.replace(mul,mul.replace("mullo_epi32","madd_epi16"))
    code=code.replace(base,scale)
    host=(HERE/"engine_host.cpp").read_text()
    body=host[host.index("struct Columns {"):host.index("static void split_columns(")]
    check(body.count("static void column_worker(")==1,"column kernel")
    return code+f"\nnamespace split{mode} {{\n"+body.replace("decode::",f"arm{mode}::")+"}\n"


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
                for batch in (1,2,3):
                    fields=next(lines).split()
                    check(fields[:4]==["us",str(layer),str(rows),str(batch)] and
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
