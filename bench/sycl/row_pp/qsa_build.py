"""Isolate prefill row reuse and V block geometry in the G25 NVFP4 path."""
import json
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, check, command, env


def render(route):
    (path,source), = [(p,s) for p,s in route.sources().items()
                      if p.name=="qsa_prompt_attn_esimd.dp.cpp"]

    def replace(old,new,expected=1):
        nonlocal source
        check(source.count(old)==expected,old)
        source=source.replace(old,new)

    replace("Variant <= 3 && NVFP4",
            "(Variant <= 3 || Variant == 33 || Variant == 65 || Variant == 97) && NVFP4")
    replace("constexpr uint32_t SLM_BYTES = peaks + (partial_max ? 256u : 0u);",
            """constexpr bool share_rows = (Variant & 32) != 0;
    constexpr bool wide_v = (Variant & 64) != 0;
    constexpr uint32_t SLM_BYTES = peaks + (partial_max ? 256u : 0u) + (share_rows ? 512u : 0u);
    static_assert(!share_rows || (NTH==4 && SS==128 && !partial_max));""")
    row = "cell_rows(idsb, a.pt, c0 + 32 * {}, n, kvh, a.nkv, a.pshift, a.pmask, fallback)"
    k = "simd<int, 32> rowsK = "+row.format("t")+";"
    replace(k,k+"""
                // The QK barrier publishes all four vectors. The PV barrier
                // protects readers before the next 128-cell step reuses them.
                if constexpr(share_rows) slm_block_store<int,32>(peaks+128u*t,rowsK);""")
    v = row.format("st")
    replace("const simd<int, 32> rowsV = "+v+";",
            """simd<int,32> rowsV;
                    if constexpr(share_rows) rowsV = slm_block_load<int,32>(peaks+128u*st);
                    else rowsV = """+v+";")
    replace("bool Live=false, bool Compact=false>", "bool Live=false, bool Compact=false, bool Wide=false>")
    for fast in ("true","false"):
        name = "pv_step<"+fast+", PL, true>"
        replace(name,name[:-1]+",false,false,wide_v>")
    anchor = "lsum.template select<GH, 1>(0) = ls;\n#pragma unroll 1"
    insert = """
        // Each 4-row block is contiguous only on FAST. Keep 8 dwords
        // per row, then select the same two as the narrow load for nt.
        simd<uint32_t,32> slab[Wide && FAST ? 8 : 1];
        if constexpr(Wide && FAST) {
#pragma unroll
            for(int k4=0;k4<8;++k4)
                slab[k4] = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint32_t,8,4,1,false,false>(
                    reinterpret_cast<const uint32_t*>(a.vq),127u,SURF_H,127u,8*t,(int)rowsV[4*k4]);
        }
"""
    check(anchor in source,"V loop")
    source=source.replace(anchor,anchor.split("\n")[0]+insert+"#pragma unroll 1",1)
    load = """if constexpr (FAST) {
                    auto g32 = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint32_t, 2, 4, 1, false, false>("""
    check(load in source,"V load")
    source=source.replace(load,"""if constexpr (Wide && FAST) {
                    auto g32=grp_bytes.template bit_cast_view<uint32_t>();
#pragma unroll
                    for(int j=0;j<4;++j)
                        g32.template select<2,1>(2*j)=slab[k4].template select<2,1>(8*j+2*nt);
                } else """+load,1)
    call = "if (qwen4_prefill == 1) launch<2, 2, true, 1>(*st, b, nb);"
    replace(call,r"""if (qwen4_prefill == 1) {
            const char* m=std::getenv("STRATA_ROW_QSA_TILE");
            if(!m) launch<2,2,true,1>(*st,b,nb);
            else {
                if(!st->is_in_order() || nb!=n_q || nb<=0 || nb>2048 || b.dbg || s.n_head!=16 || s.n_head_kv!=2 ||
                   *m<'0' || *m>'3' || (m[1] && (m[1]!='a' || m[2])))
                    throw std::runtime_error("PP QSA tile scope");
                auto run=[&](int choice) {
                    switch(choice) {
                        case 0: launch<2,2,true,1>(*st,b,nb); break;
                        case 1: launch<2,2,true,33>(*st,b,nb); break;
                        case 2: launch<2,2,true,65>(*st,b,nb); break;
                        case 3: launch<2,2,true,97>(*st,b,nb); break;
                    }
                };
                if(m[1]) {
                    const size_t n=size_t(nb)*16*HD;
                    std::vector<float> ref(n),test(n);
                    run(0);
                    st->memcpy(ref.data(),b.attn,n*4).wait_and_throw();
                    st->memset(b.attn,255,n*4);
                    run(*m-'0');
                    st->memcpy(test.data(),b.attn,n*4).wait_and_throw();
                    for(size_t i=0;i<n;++i)
                        if(!std::isfinite(ref[i]) || std::memcmp(&ref[i],&test[i],4)) {
                            std::fprintf(stderr,"QSA mismatch %zu %a %a\n",i,double(ref[i]),double(test[i]));
                            throw std::runtime_error("PP QSA comparison");
                        }
                } else run(*m-'0');
                std::fprintf(stderr,"ROWQSA %s %lld\n",m,(long long)nb);
            }
        }""")
    return {path:source}


def guard(service):
    path = Path(__file__).resolve()
    rel = str(path.relative_to(service.ROOT))
    check(service.git(service.ROOT, "show", sys.argv[1]+":"+rel)==path.read_bytes(), rel)
    service.verify()


def build(service):
    guard(service)
    route = service.route
    rendered = render(route)
    mode = os.environ["STRATA_ROW_QSA_BUILD"]
    if mode=="check":
        args, _ = service.options()
        check(args[0]==Path(service.BCS)/"strata", "selected reference")
        print("QSA reference", args[0], [p.name for p in rendered], flush=True)
        return
    check(mode=="build", "QSA mode")
    work = Path(tempfile.mkdtemp(prefix="strata-row-qsa-"))
    print(sys.argv[1], work, flush=True)
    lines = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],
                                    cwd=BUILD, text=True).splitlines()
    environment = env()
    for path, text in rendered.items():
        flags, = [shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        src = work/path.name
        src.write_text(text)
        command(flags[:flags.index("-MD")]+["-iquote",path.parent,"-o",src.with_suffix(".o"),"-c",src],
                BUILD,environment,900)
        print("compiled", path.name, flush=True)
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata", "link")
    link[link.index("-o")+1] = work/"strata"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    objects = [route.WORK/"engine_host.o", route.WORK/"engine_device.o", Path(service.BCS)/"sweep.o"]
    objects.extend((work if p in rendered else route.WORK)/(p.stem+".o") for p in route.sources())
    for phase in ("link","finish"):
        guard(service)
        for path, text in render(route).items():
            check((work/path.name).read_text()==text, path)
        if phase=="link":
            command(link[:at]+objects+link[at:], BUILD, environment, 900)
    print(json.dumps(route.manifest(work)), flush=True)
