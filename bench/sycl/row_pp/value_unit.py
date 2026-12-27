"""Isolated 8-head / 32-cell PV orientation for the G25 paired NVFP4 PP path."""

import pp_link
from dual_unit import BASE, check, digest, sources

PRODUCT_UNIT = pp_link.QSA
INPUT = "8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3"


def render():
    path = BASE / PRODUCT_UNIT.name
    src = path.read_text()
    check(digest(path) == INPUT and src == sources()[PRODUCT_UNIT], "original row-v1 PP")

    def once(old, new):
        nonlocal src
        check(src.count(old) == 1, old)
        src = src.replace(old, new)

    # Private fixture mode 5 selects the new orientation. Keep all existing paths.
    once(
        "if (qwen4_prefill && (qwen4_prefill > 3",
        """const bool value_rows = qwen4_prefill==5;
    if (value_rows) qwen4_prefill = 1;
    if (qwen4_prefill && (qwen4_prefill > 3""",
    )
    once(
        "if (qwen4_prefill == 1) launch<2, 2, true, 1>",
        """if (value_rows) launch<2, 2, true, 5>(*st, b, nb);
        else if (qwen4_prefill == 1) launch<2, 2, true, 1>""",
    )
    once(
        "static_assert(!Variant || (Variant <= 3 &&",
        """static_assert(!Variant || (Variant==5 && G==8 && NVFP4 && QL==2 && PL==2) ||
                  (Variant <= 3 &&""",
    )
    once(
        "bool Live=false, bool Compact=false>", "bool Live=false, bool Compact=false, bool ValueRows=false>"
    )
    for speed in ("false", "true"):
        once(f"pv_step<{speed}, PL, true>(", f"pv_step<{speed}, PL, true, false, false, Variant==5>(")
    # Leave SLM addressing, the sequence of exp2 and lsum additions and
    # all DPAS / output operations in the original function unchanged.
    after = "lsum.template select<GH, 1>(0) = ls;"
    once(
        after + "\n#pragma unroll 1\n        for (int nt",
        after
        + """
        simd<float, 32> by_head[GH];
        if constexpr (ValueRows) {
            static_assert(G==8 && GH==8 && NVFP4 && PL==2 && RT_TILES==1 && !Live && !Compact);
            // One 32 x 8 transpose in registers for all four V strips.
            // Eight-row blocks make the stride and last column explicit.
#pragma unroll
            for (int b=0; b<4; ++b) {
                simd<float, 64> tile;
#pragma unroll
                for (int r=0; r<8; ++r)
                    tile.template select<8,1>(8*r) = p_cells[8*b+r];
#pragma unroll
                for (int h=0; h<8; ++h)
                    by_head[h].template select<8,1>(8*b) = tile.template select<8,8>(h);
            }
        }
#pragma unroll 1
        for (int nt""",
    )
    a = src.index("            simd<float, GH> pm = 0.0f;")
    b = src.index("            simd<float, GH> pinv =", a)
    old = src[a:b]
    second = old.index("#pragma unroll")
    once(
        old,
        old[:second]
        + """            if constexpr (ValueRows) {
#pragma unroll
                for (int h=0; h<GH; ++h)
                    pm[h] = hmax<float>(by_head[h] * vsf);
            } else {
"""
        + old[second:]
        + """            }
""",
    )
    a = src.index("#pragma unroll", src.index("simd<int8_t, 256> ap[PL][RT_TILES];", b))
    b = src.index("            simd<int, 128> B;", a)
    old = src[a:b]
    once(
        old,
        """            if constexpr (ValueRows) {
#pragma unroll
                for (int h=0; h<GH; ++h) {
                    const float inv = pinv[h];
                    const simd<float,32> r = by_head[h] * (inv * vsf);
                    simd<int8_t,32> pb[PL];
                    split_lv<32,PL>(r,pb);
#pragma unroll
                    for(int j=0; j<PL; ++j)
                        ap[j][0].template select<32,1>(32*h) = pb[j];
                }
            } else {
"""
        + old
        + """            }
""",
    )
    return src
