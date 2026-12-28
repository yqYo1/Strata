"""Coalesce V rows before the four adjacent DPAS strips of the PP value kernel."""

import hashlib
import value_unit
from dual_unit import check

LOAD = r"""        // A selected 4-row run contributes two adjacent 16-byte
        // blocks per row. Each block fills one GRF after the load.
        simd<uint8_t,128> value_line[8];
        if constexpr (Stripe) {
            static_assert(FAST && ValueRows && NVFP4 && G==8 && PL==2 && Stripe<=2);
#pragma unroll
            for(int r=0;r<8;++r) {
                value_line[r]=sycl::ext::intel::experimental::esimd::
                    lsc_load_2d<uint8_t,16,4,2,false,Stripe==2>(
                        reinterpret_cast<const uint8_t*>(a.vq),
                        127u,SURF_H,127u,32*t,(int)rowsV[4*r]);
            }
        }
"""

VNNI = r"""                if constexpr (Stripe==2) {
                    // 8 columns of four already-adjacent bytes. The even
                    // and odd nibbles become alternate DPAS B dwords.
                    simd<uint8_t,32> b = value_line[k4].template select<32,1>(32*nt);
                    simd<int8_t,32> lo = decode_e2m1_nibbles<32>(b & uint8_t(15));
                    simd<int8_t,32> hi = decode_e2m1_nibbles<32>(b >> 4);
                    B.template select<8,2>(16*k4) = lo.template bit_cast_view<int>();
                    B.template select<8,2>(16*k4+1) = hi.template bit_cast_view<int>();
                } else {
"""

PLAIN = r"""                if constexpr (Stripe==1) {
#pragma unroll
                    for(int r=0;r<4;++r)
                        grp_bytes.template select<8,1>(8*r)=value_line[k4].template
                            select<8,1>(64*(nt>>1)+16*r+8*(nt&1));
                } else if constexpr (FAST) {
"""


def render():
    src = value_unit.render()
    check(
        hashlib.sha256(src.encode()).hexdigest()
        == "94ce10c02b37844d193e6b0a7fb9368430f18e0ff2dc7af1c0e747f62afda6f7",
        "verified value comparison source",
    )

    def once(old, new):
        nonlocal src
        check(src.count(old) == 1, old)
        src = src.replace(old, new)

    once(
        "const bool value_rows = qwen4_prefill==5;",
        """const unsigned stripe = qwen4_prefill==21 ? 2u : qwen4_prefill==13 ? 1u : 0u;
    const bool value_rows = stripe || qwen4_prefill==5;""",
    )
    once(
        "if (value_rows) launch<2, 2, true, 5>",
        """if (stripe==2) launch<2, 2, true, 21>(*st, b, nb);
        else if (stripe==1) launch<2, 2, true, 13>(*st, b, nb);
        else if (value_rows) launch<2, 2, true, 5>""",
    )
    once("(Variant==5 && G==8", "((Variant==5 || Variant==13 || Variant==21) && G==8")
    once("bool ValueRows=false>", "bool ValueRows=false, unsigned Stripe=0>")
    once(
        "pv_step<true, PL, true, false, false, Variant==5>(",
        "pv_step<true, PL, true, false, false, (Variant&7u)==5, Variant/8>(",
    )
    once(
        "pv_step<false, PL, true, false, false, Variant==5>(",
        "pv_step<false, PL, true, false, false, (Variant&7u)==5>(",
    )
    begin = src.index("if constexpr (ValueRows)")
    end = src.index("            simd<int, 128> z = 0;", begin)
    chunk = src[begin:end]

    def replace(key, code):
        nonlocal chunk
        check(chunk.count(key) == 1, key)
        chunk = chunk.replace(key, code)

    strip = "#pragma unroll 1\n        for (int nt = 0; nt < 4; ++nt) {"
    replace(strip, LOAD + strip)
    decl = "                simd<uint8_t, 32> grp_bytes;"
    replace(decl, VNNI + decl)
    replace("                if constexpr (FAST) {\n", PLAIN)
    after = "                B.template select<16, 1>(16 * k4) = b_vnni.template bit_cast_view<int>();"
    replace(after, after + "\n                }")
    return src[:begin] + chunk + src[end:]
