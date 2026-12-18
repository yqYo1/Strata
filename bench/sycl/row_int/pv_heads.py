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
                  ((Variant & 4) && G == 8 && !NVFP4 && QL == 2 && PL == 2));""")
    replace("template <bool FAST, int PL, bool NVFP4>\nSYCL_ESIMD_FUNCTION inline void pv_step",
            "template <bool FAST, int PL, bool NVFP4, bool Live=false, bool Compact=false>\nSYCL_ESIMD_FUNCTION inline void pv_step")
    replace("constexpr uint32_t SLM_BYTES = S_OFF + 8192u;",
            """constexpr bool compact = (Variant & 8) != 0;
    constexpr bool partial_max = (Variant & 16) != 0;
    constexpr uint32_t pitch = compact ? 32u : 64u;
    constexpr uint32_t peaks = S_OFF + 128u*pitch;
    constexpr uint32_t SLM_BYTES = peaks + (partial_max ? 256u : 0u);""")
    replace("bool NVFP4, bool Paired>\nSYCL_ESIMD_FUNCTION inline void qk_tile",
            "bool NVFP4, bool Paired, bool Compact, bool Partial>\nSYCL_ESIMD_FUNCTION inline void qk_tile")
    replace("uint32_t s_dst) {","uint32_t s_dst, simd<float,16>& peak) {")
    replace("    slm_block_store<float, 128>(s_dst, sacc);", """    if constexpr (Partial) {
#pragma unroll
        for (int j=0;j<8;++j)
            peak=max(peak,simd<float,16>(sacc.template select<16,1>(16*j)));
    }
    if constexpr (Compact) {
        simd<float,64> packed;
#pragma unroll
        for (int j=0;j<8;++j)
            packed.template select<8,1>(8*j)=sacc.template select<8,1>(16*j);
        slm_block_store<float,64>(s_dst,packed);
    } else slm_block_store<float,128>(s_dst,sacc);""")
    replace("                simd<int, 32> rowsK =", "                simd<float,16> peak=-INFINITY;\n                simd<int, 32> rowsK =")
    replace("(32 * t + 8 * tl) * 64u;", "(32 * t + 8 * tl) * pitch;")
    begin=source.index("                barrier();\n                // ---- softmax")
    stop=source.index("                const simd<float, 16> m_new",begin)
    old=source[begin:stop]
    replace(old,"""                if constexpr (partial_max)
                    slm_block_store<float,16>(peaks+64u*t,peak);
                barrier();
                simd<float,16> mx=-INFINITY;
                if constexpr (partial_max) {
                    simd<float,64> part=slm_block_load<float,64>(peaks);
#pragma unroll
                    for(int r=0;r<4;++r)
                        mx=max(mx,simd<float,16>(part.template select<16,1>(16*r)));
                } else if constexpr (compact) {
                    simd<float,8> live_max=-INFINITY;
#pragma unroll 1
                    for(int b=0;b<16;++b) {
                        simd<float,64> blk=slm_block_load<float,64>(S_OFF+256u*b);
#pragma unroll
                        for(int r=0;r<8;++r)
                            live_max=max(live_max,simd<float,8>(blk.template select<8,1>(8*r)));
                    }
                    mx.template select<8,1>(0)=live_max;
                    mx.template select<8,1>(8)=live_max;
                } else {
"""+old[old.index("#pragma"):]+"                }\n")
    for fast in ("true","false"):
        q="qk_tile<"+fast+", QL, NVFP4, paired_qk"
        call=">(a, r8, c0 + 32 * t + 8 * tl, n, cscale, dst"
        replace(q+call+");",q+", compact, partial_max"+call+", peak);")
        name="pv_step<"+fast+", PL, false"
        suffix=">(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * "
        replace(name+suffix+"64u",name+", (Variant & 4)!=0, compact"+suffix+"pitch")
    # Only live probability readers may select the compact layout.
    start=source.index("    simd<float, 16> prow[32];")
    end=source.index("    // V: 32 rows",start)
    body=source[start:end]
    narrow=body.replace("float, 16","float, H").replace("int8_t, 16","int8_t, H")
    narrow=narrow.replace("c * 64u","c * (Compact ? 32u : 64u)")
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
            if (*mode<'0' || *mode>'4' || mode[1] || !st->is_in_order() || nb!=2048 ||
                n_q!=nb || s.n_head!=16 || s.n_head_kv!=2 || s.idx_block!=4 ||
                s.idx_top_k!=2048 || cap!=2051 || lv!=2 || ps!=4 || b.dbg)
                throw std::runtime_error("row PV trial shape");
            auto run=[&](int arm) {
                switch (arm) {
                    case 0: launch<2,2,false,4>(*st,b,nb); break;
                    case 1: launch<2,2,false,12>(*st,b,nb); break;
                    case 2: launch<2,2,false,20>(*st,b,nb); break;
                    case 3: launch<2,2,false,28>(*st,b,nb); break;
                }
            };
            if (*mode!='4') run(*mode-'0');
            else {
                const size_t n=size_t(nb)*16*HD;
                std::vector<float> ref(n),test(n);
                run(0);
                st->memcpy(ref.data(),b.attn,n*sizeof(float)).wait_and_throw();
                for(int arm=1;arm<=3;++arm) {
                    st->memset(b.attn,255,n*sizeof(float));
                    run(arm);
                    st->memcpy(test.data(),b.attn,n*sizeof(float)).wait_and_throw();
                    for(size_t i=0;i<n;++i) {
                        if(!std::isfinite(ref[i]) || std::memcmp(&ref[i],&test[i],sizeof(float))) {
                            std::fprintf(stderr,"ROWDIFF arm=%d i=%zu ref=%a test=%a\n",arm,i,double(ref[i]),double(test[i]));
                            throw std::runtime_error("row PV output");
                        }
                    }
                }
            }
            std::fprintf(stderr,"ROWPV mode=%c rows=2048\n",*mode);
        } else launch_lv<false>(lv, *st, b, nb);''')
    return source
