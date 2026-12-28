"""A PP-only expanded E2M1 scratch view. Preserve the NVFP4 scales and split levels."""

import hashlib
import value_unit
from dual_unit import check

K = r"""                    simd<int,64> A;
                    if constexpr (ExpandedKey) {
                        static_assert(Paired && QL==2 && NVFP4 && !Compact && !Partial);
                        // A is one 8 by 32 contiguous signed DPAS tile.
                        if constexpr (FAST) {
#pragma unroll
                            for(int h=0;h<2;++h){
                                auto r = sycl::ext::intel::experimental::esimd::
                                    lsc_load_2d<uint8_t,32,4,1,false,false>(
                                    reinterpret_cast<const uint8_t*>(a.kq),255u,SURF_H,255u,32*s,(int)rows[4*h]);
                                A.template select<32,1>(32*h) = r.template bit_cast_view<int>();
                            }
                        } else {
#pragma unroll
                            for(int j=0;j<8;++j){
                                const auto* key=reinterpret_cast<const int*>(a.kq)+size_t(rows[j])*64+8*s;
                                A.template select<8,1>(8*j)=block_load<int,8>(key);
                            }
                        }
                    } else {
                        simd<int8_t,256> dec = unpack_nvfp4_pairs<128>(pk);
                        A = dec.template bit_cast_view<int>();
                    }"""

V = r"""                if constexpr (ExpandedValue) {
                    static_assert(ValueRows && NVFP4 && G==8 && PL==2);
                    if constexpr (FAST) {
                        // A run of four rows gives one ready-to-use GRF.
                        auto block = sycl::ext::intel::experimental::esimd::
                            lsc_load_2d<uint8_t,16,4,1,false,true>(
                            reinterpret_cast<const uint8_t*>(a.vq),255u,SURF_H,255u,
                            64*t+16*nt,(int)rowsV[4*k4]);
                        B.template select<16,1>(16*k4)=block.template bit_cast_view<int>();
                    } else {
                        simd<int8_t,64> column;
#pragma unroll
                        for(int j=0;j<4;++j){
                            const auto* val=a.vq+size_t(rowsV[4*k4+j])*256+64*t+16*nt;
                            column.template select<16,4>(j)=block_load<int8_t,16>(val);
                        }
                        B.template select<16,1>(16*k4)=column.template bit_cast_view<int>();
                    }
                } else {
"""


def render():
    src = value_unit.render()
    check(
        hashlib.sha256(src.encode()).hexdigest()
        == "94ce10c02b37844d193e6b0a7fb9368430f18e0ff2dc7af1c0e747f62afda6f7",
        "value base",
    )

    def once(old, new):
        nonlocal src
        check(src.count(old) == 1, old)
        src = src.replace(old, new)

    once(
        "const bool value_rows = qwen4_prefill==5;",
        """const unsigned expanded = qwen4_prefill==101 ? 3u : qwen4_prefill==69 ? 2u :
                             qwen4_prefill==37 ? 1u : 0u;
    const bool value_rows = expanded || qwen4_prefill==5;""",
    )
    once(
        "if (value_rows) launch<2, 2, true, 5>",
        """if (expanded==3) launch<2, 2, true, 101>(*st, b, nb);
        else if (expanded==2) launch<2, 2, true, 69>(*st, b, nb);
        else if (expanded==1) launch<2, 2, true, 37>(*st, b, nb);
        else if (value_rows) launch<2, 2, true, 5>""",
    )
    once("(Variant==5 && G==8", "((Variant&31u)==5 && Variant<=101 && G==8")
    once("bool ValueRows=false>", "bool ValueRows=false, bool ExpandedValue=false>")
    once(
        "bool Partial>\nSYCL_ESIMD_FUNCTION inline void qk_tile",
        "bool Partial, bool ExpandedKey>\nSYCL_ESIMD_FUNCTION inline void qk_tile",
    )
    for fast in ("true", "false"):
        once(
            f"qk_tile<{fast}, QL, NVFP4, paired_qk, compact, partial_max>(",
            f"qk_tile<{fast}, QL, NVFP4, paired_qk, compact, partial_max, (Variant&32u)!=0>(",
        )
        once(
            f"pv_step<{fast}, PL, true, false, false, Variant==5>(",
            f"pv_step<{fast}, PL, true, false, false, (Variant&31u)==5, (Variant&64u)!=0>(",
        )

    # Do not fetch packed weights or access the packed pitch on the expanded arm.
    def wrap(a, b):
        first = src.index(a)
        stop = src.index(b, first)
        chunk = src[first:stop]
        once(chunk, "            if constexpr (!ExpandedKey) {\n" + chunk + "            }\n")

    wrap(
        "            if constexpr (FAST) {\n                const int rA = rows[0]",
        "#pragma unroll 1\n            for (int ss = 0; ss < 4; ++ss)",
    )
    wrap(
        "                auto pk_u32 = pk.template bit_cast_view<uint32_t>();\n                if constexpr (FAST)",
        "                if constexpr (Paired) {",
    )
    once(
        "                    simd<int8_t, 256> dec = unpack_nvfp4_pairs<128>(pk);\n"
        "                    const simd<int, 64> A = dec.template bit_cast_view<int>();",
        K,
    )
    key = "                simd<uint8_t, 32> grp_bytes;"
    once(key, V + key)
    tail = "                B.template select<16, 1>(16 * k4) = b_vnni.template bit_cast_view<int>();"
    once(tail, tail + "\n                }")
    return src
