"""PP experiments for 8-head paired NVFP4. Preserve all TG and other QSA launches."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3"


def render(source):
    if sha256(source.encode()).hexdigest() != BASE:
        raise ValueError("NVFP4 paired prefill base")

    def replace(old, new, expected=1):
        nonlocal source
        if source.count(old) != expected:
            raise ValueError(old)
        source = source.replace(old, new)

    check = "    static_assert(!Variant || (Variant <= 3 && NVFP4 && QL == 2 && PL == 2) ||"
    replace(
        check,
        """    constexpr unsigned mask=Variant>>6;
"""
        + check
        + """
                  (mask && mask<=7 && (Variant&63)==1 && G==8 && NVFP4 && QL==2 && PL==2) ||""",
    )
    replace(
        """    constexpr bool compact = Variant == 28;
    constexpr bool partial_max = compact;""",
        """    constexpr bool compact = Variant==28 || (mask&2);
    constexpr bool partial_max = Variant==28 || (mask&1);
    constexpr bool share_rows = mask&4;""",
    )
    replace(
        "    constexpr uint32_t SLM_BYTES = peaks + (partial_max ? 256u : 0u);",
        """    constexpr uint32_t row_base = peaks + (partial_max ? 256u : 0u);
    constexpr uint32_t SLM_BYTES = row_base + (share_rows ? 512u : 0u);
    static_assert(NTH==4 && SS==128 && (!mask || SLM_BYTES<=17152));""",
    )
    # Geometry-specific score pitch. PV is still 8 heads, independent of whether
    # the score tile omits its unused second half.
    replace(
        "simd<float, GH> srow = slm_block_load<float, GH>(s_row0 + (uint32_t) c * 64u);",
        "simd<float, GH> srow = slm_block_load<float, GH>(s_row0 + (uint32_t) c * (Compact ? 32u : 64u));",
    )
    for fast in ("true", "false"):
        replace(
            f"pv_step<{fast}, PL, true>(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vd,",
            f"pv_step<{fast}, PL, true, false, compact>(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * pitch, vd,",
        )
    # Four row lists share the existing QK-to-PV barrier. No overwrite until
    # all four consumers pass the barrier at the end of the PV super-step.
    marker = "                if constexpr (partial_max)\n                    slm_block_store<float,16>(peaks+64u*t,peak);"
    replace(
        marker,
        """                if constexpr(share_rows)
                    slm_block_store<int,32>(row_base+128u*t,rowsK);
"""
        + marker,
    )
    original = "cell_rows(idsb, a.pt, c0 + 32 * st, n, kvh, a.nkv, a.pshift, a.pmask, fallback);"
    replace(
        "                    const simd<int, 32> rowsV = " + original,
        """                    simd<int,32> rowsV;
                    if constexpr(share_rows) rowsV=slm_block_load<int,32>(row_base+128u*st);
                    else rowsV="""
        + original,
    )
    marker = "                } else {\n#pragma unroll 1\n                for (int b = 0; b < 16; ++b) {"
    replace(
        marker,
        """                } else if constexpr(compact) {
                    // Layout-only control. Preserve the original max traversal.
                    simd<float,8> best=-INFINITY;
#pragma unroll 1
                    for(int b=0;b<16;++b) {
                        simd<float,64> block=slm_block_load<float,64>(S_OFF+256u*b);
#pragma unroll
                        for(int r=0;r<8;++r)
                            best=max(best,simd<float,8>(block.template select<8,1>(8*r)));
                    }
                    mx=0.f;
                    mx.template select<8,1>(0)=best;
"""
        + marker,
    )
    marker = "    if (mode == 0 || n_q <= 0) return false;"
    replace(
        marker,
        """    if((std::getenv("STRATA_ROW_PP_SCORE_LAYOUT") || std::getenv("STRATA_ROW_PP_SCORE_AUDIT")) &&
       (G!=8 || qwen4_prefill!=1 || mode==0))
        throw std::runtime_error("score trial requires paired LV2 prefill");
"""
        + marker,
    )
    replace(
        "        if (qwen4_prefill == 1) launch<2, 2, true, 1>(*st, b, nb);",
        (HERE / "score_launch.inc").read_text().rstrip(),
    )
    return source
