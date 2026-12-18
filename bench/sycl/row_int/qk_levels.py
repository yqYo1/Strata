"""Specialize the pinned G25 ESIMD prompt kernel for eight INT8 query heads."""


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
            """constexpr bool levels = Variant == 4;
    static_assert(!Variant || (Variant <= 3 && NVFP4 && QL == 2 && PL == 2) ||
                  (levels && G == 8 && !NVFP4 && QL == 2 && PL == 2));""")
    replace("if constexpr (paired_qk) {","""if constexpr (levels) {
                            // One 16-column B tile per K step. Columns 0..7
                            // hold the high byte and 8..15 the residual.
                            bq[0][0].template select<8,16>(hh+8*l)=qd.template select<8,1>(0);
                            bq[0][1].template select<8,16>(hh+8*l)=qd.template select<8,1>(8);
                        } else if constexpr (paired_qk) {""")
    replace("for (int l = 0; l < QL; ++l) {\n                    slm_block_store<int, 128>",
            "for (int l = 0; l < (levels ? 1 : QL); ++l) {\n                    slm_block_store<int, 128>")
    # Keep the original SLM pitch for this experiment.
    for fast in ("true","false"):
        name="qk_tile<"+fast+", QL, NVFP4, paired_qk"
        replace(name+">",name+" || levels>")
    replace("for (int l = 0; l < QL; ++l) {\n                simd<int, 128> bq = slm_block_load",
            "for (int l = 0; l < (Paired ? 1 : QL); ++l) {\n                simd<int, 128> bq = slm_block_load")
    replace("""        simd<float, 128> tf;
        if constexpr (QL == 2) {""","""        simd<float, 128> tf;
        if constexpr (Paired) {
            tf = 0.0f;
#pragma unroll
            for(int j=0;j<8;++j) {
                simd<int,8> hi=acc[0].template select<8,1>(16*j);
                simd<int,8> lo=acc[0].template select<8,1>(16*j+8);
                simd<float,8> combined=hi*254+lo;
                tf.template select<8,1>(16*j)=combined;
            }
        } else if constexpr (QL == 2) {""")
    replace("        else launch_lv<false>(lv, *st, b, nb);",r'''        else if (const char* mode=std::getenv("STRATA_ROW_QK")) {
            if (*mode<'0' || *mode>'2' || mode[1] || !st->is_in_order() || nb!=2048 ||
                n_q!=nb || s.n_head!=16 || s.n_head_kv!=2 || s.idx_block!=4 ||
                s.idx_top_k!=2048 || cap!=2051 || lv!=2 || ps!=4 || b.dbg)
                throw std::runtime_error("row QK trial shape");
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
                        throw std::runtime_error("row QK output");
                    }
                }
            }
            std::fprintf(stderr,"ROWQK mode=%c rows=2048\n",*mode);
        } else launch_lv<false>(lv, *st, b, nb);''')
    return source
