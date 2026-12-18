"""Generate isolated AVX2 strip traversal variants of the current decode projection."""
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
    if mode&2:
        code=code.replace(old,f"""if constexpr(true) {{
                        // Four products per halfword. At most 4*63*128=32256.
                        V partial=_mm256_add_epi16(_mm256_maddubs_epi16(u,fill(even)),
                                                  _mm256_maddubs_epi16(v,fill(odd)));
                        if constexpr(six)
                            dot[m]+=_mm256_madd_epi16(partial,_mm256_set1_epi16(1));
                        else
                            dot[m]=_mm256_add_epi16(dot[m],partial);
                    }} else {old}""")
    if mode&2:
        marker="int total=prepare?"
        check(code.count(marker)==1,"reduction anchor")
        code=code.replace(marker,"""// Sixteen products per halfword. At most 16*15*128=30720.
                if constexpr(!six) dot[m]=_mm256_madd_epi16(dot[m],_mm256_set1_epi16(1));
                """+marker)
    if mode&1:
        step=1
        start=code.index("    for(int r=0;r<n;r+=8) {")
        end=code.index("inline void decode_cpu",start)
        body=code[code.index("            int w=r/16",start):code.index("\n        }\n        for(int m=0;m<rows;",start)]
        check(body.count("acc[m]")==1,"accumulator")
        code=code[:start]+f"""
    // Keep both halves of the same 64-byte lines close together.
    for(int base=0;base<n;base+=16) {{
        V partial[2][rows]={{}};
        for(int first=0;first<k/32;first+={step}) {{
            int stop=first+{step}<k/32?first+{step}:k/32;
            for(int half=0;half<2;++half) {{
                int r=base+8*half;
                auto& acc=partial[half];
                for(int t=first;t<stop;++t) {{
{body}
                }}
            }}
        }}
        for(int m=0;m<rows;++m) for(int half=0;half<2;++half)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out+m*n+base+8*half),partial[half][m]);
    }}
}}

"""+code[end:]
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
