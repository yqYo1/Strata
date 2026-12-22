"""Generate isolated AVX2 M6 unpack and reduction variants of the current decode projection."""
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
    split="""if(p&1) h=_mm256_srli_epi32(h,16);
                    else h=h&fill(0xffff);
                    h=(h|_mm256_slli_epi32(h,8))&fill(0x00ff00ff);"""
    check(code.count(split)==1,"M6 unpack")
    if mode&1:
        code=code.replace(split,"""const auto pick=_mm256_setr_epi8(
                        0,-1,1,-1,4,-1,5,-1,8,-1,9,-1,12,-1,13,-1,
                        0,-1,1,-1,4,-1,5,-1,8,-1,9,-1,12,-1,13,-1);
                    h=_mm256_shuffle_epi8(h,(p&1)?_mm256_add_epi8(pick,_mm256_set1_epi16(2)):pick);""")
    if mode&2:
        spread="""h=(h|_mm256_slli_epi32(h,4))&fill(0x0f0f0f0f);
                    u |= _mm256_slli_epi32(h&fill(0x03030303),4);
                    v |= _mm256_slli_epi32(h&fill(0x0c0c0c0c),2);"""
        check(code.count(spread)==1,"M6 spread")
        # Byte b occupies the low half of each word. Move its low nibble
        # to bits 4..7 and high nibble to bits 12..15. Ignore overlap 8..11.
        code=code.replace(spread,"""h=_mm256_or_si256(_mm256_slli_epi16(h,4),_mm256_slli_epi16(h,8));
                    u |= h&fill(0x30303030);
                    v |= _mm256_srli_epi16(h,2)&fill(0x30303030);""")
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
        for layer in (5,39):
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
