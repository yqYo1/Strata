"""Specialize the pinned G25 ESIMD prompt kernel for eight live INT8 probability lanes."""


def render(path):
    source=path.read_text()

    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(old)
        source=source.replace(old,new)

    replace('#include <type_traits>', '''#include <type_traits>
#include <vector>
#include <cstring>
#include <cmath>
#include <stdexcept>''')
    replace("static_assert(!Variant || (Variant <= 3 && NVFP4 && QL == 2 && PL == 2));",
            """static_assert(!Variant || (Variant <= 3 && NVFP4 && QL == 2 && PL == 2) ||
                  (Variant == 4 && G == 8 && !NVFP4 && QL == 2 && PL == 2));""")
    replace("template <bool FAST, int PL, bool NVFP4>\nSYCL_ESIMD_FUNCTION inline void pv_step",
            "template <bool FAST, int PL, bool NVFP4, bool Live=false>\nSYCL_ESIMD_FUNCTION inline void pv_step")
    for fast in ("true","false"):
        name="pv_step<"+fast+", PL, false"
        replace(name+">",name+", Variant==4>")
    # Preserve the 64-byte score pitch and exact per-head accumulation.
    start=source.index("    simd<float, 16> prow[32];")
    end=source.index("    // V: 32 rows",start)
    body=source[start:end]
    narrow=body.replace("float, 16","float, H").replace("int8_t, 16","int8_t, H")
    narrow=narrow.replace("split_lv<16, PL>","split_lv<H, PL>")
    narrow=narrow.replace("srow - m_new","srow - peak").replace("lsum += p;","partial += p;")
    first=source.index("    simd<int8_t, 256> ap[PL][RT_TILES];   // [level][heads")
    last=source.index("\n}",end)
    original=source[first:last]
    live=source[first:start]+"""    constexpr int H = 8;
    simd<float,H> peak=m_new.template select<H,1>(0);
    simd<float,H> partial=lsum.template select<H,1>(0);
"""+narrow+"""    lsum.template select<H,1>(0)=partial;
"""+source[end:last]
    replace(original,"    if constexpr (Live) {\n"+live+"\n    } else {\n"+original+"\n    }")
    replace("        else launch_lv<false>(lv, *st, b, nb);",r'''        else if (const char* mode=std::getenv("STRATA_ROW_PV")) {
            if (*mode<'0' || *mode>'2' || mode[1] || !st->is_in_order() || nb!=2048 ||
                n_q!=nb || s.n_head!=16 || s.n_head_kv!=2 || s.idx_block!=4 ||
                s.idx_top_k!=2048 || cap!=2051 || lv!=2 || ps!=4 || b.dbg)
                throw std::runtime_error("row PV trial shape");
            if (*mode=='0') launch_lv<false>(lv,*st,b,nb);
            else if (*mode=='1') launch<2,2,false,4>(*st,b,nb);
            else {
                const size_t n=size_t(nb)*16*HD;
                std::vector<float> ref(n),test(n);
                launch_lv<false>(lv,*st,b,nb);
                st->memcpy(ref.data(),b.attn,n*sizeof(float)).wait_and_throw();
                st->memset(b.attn,255,n*sizeof(float));
                launch<2,2,false,4>(*st,b,nb);
                st->memcpy(test.data(),b.attn,n*sizeof(float)).wait_and_throw();
                for(size_t i=0;i<n;++i) {
                    if(!std::isfinite(ref[i]) || std::memcmp(&ref[i],&test[i],sizeof(float))) {
                        std::fprintf(stderr,"ROWDIFF i=%zu ref=%a test=%a\n",i,double(ref[i]),double(test[i]));
                        throw std::runtime_error("row PV output");
                    }
                }
            }
            std::fprintf(stderr,"ROWPV mode=%c rows=2048\n",*mode);
        } else launch_lv<false>(lv, *st, b, nb);''')
    return source
