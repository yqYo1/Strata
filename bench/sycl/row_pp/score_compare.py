"""Separate compact PP scores from four-way max reduction on expanded NVFP4 KV."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import page_compare
import value_compare
from dual_unit import LOCK, ROOT, check

FILES = page_compare.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)


def render():
    code = page_compare.page_unit.render()
    check(
        sha256(code.encode()).hexdigest()
        == "c8cb7d8e418e60ab88e33a5141e759f46b6d35e8e18a6be70d53a210e4257ca5",
        "four-cell PP source",
    )

    def edit(a, b, count=1):
        nonlocal code
        code = page_compare.replace(code, a, b, count)

    # Upper bits may be used only with the measured 357 producer/consumer pair.
    edit(
        "const unsigned pages=qwen4_prefill>>7;",
        """const unsigned scores=qwen4_prefill>>9;
    if(scores && (scores>3 || (qwen4_prefill&511u)!=357))return false;
    const unsigned pages=(qwen4_prefill&511u)>>7;""",
    )
    edit(
        "if (pages==3) launch<2,2,true,485>",
        """if (scores==3) launch<2,2,true,1893>(*st,b,nb);
        else if (scores==2) launch<2,2,true,1381>(*st,b,nb);
        else if (scores==1) launch<2,2,true,869>(*st,b,nb);
        else if (pages==3) launch<2,2,true,485>""",
    )
    edit(
        "Variant<=485",
        "(Variant<=485 || ((Variant&511u)==357 && (Variant>>9)<=3))",
    )
    edit(
        "constexpr bool compact = Variant == 28;",
        "constexpr bool compact = Variant == 28 || (Variant&512u);",
    )
    edit(
        "constexpr bool partial_max = compact;",
        "constexpr bool partial_max = Variant == 28 || (Variant&1024u);",
    )
    # qk_tile already has aligned 8-head SLM stores and an optional local
    # maximum. Let the linear expanded-K specialization feed these stages.
    edit(
        "static_assert(Paired && QL==2 && NVFP4 && !Compact && !Partial);",
        "static_assert(Paired && QL==2 && NVFP4 && ((!Compact && !Partial) || G==8));",
    )
    edit("RT_TILES==1 && !Live && !Compact", "RT_TILES==1 && !Live")
    edit("PL, true, false, false, (Variant&31u)", "PL, true, false, compact, (Variant&31u)", 2)
    edit("(32 * st) * 64u, vd, ok, dummy, rowsV", "(32 * st) * pitch, vd, ok, dummy, rowsV", 2)
    edit(
        "slm_block_load<float, GH>(s_row0 + (uint32_t) c * 64u)",
        "slm_block_load<float, GH>(s_row0 + (uint32_t) c * (Compact ? 32u : 64u))",
    )
    # Preserve the original sequence of maxima for the compact-only arm.
    anchor = """                } else {
#pragma unroll 1
                for (int b = 0; b < 16; ++b) {
                    simd<float, 128> blk = slm_block_load<float, 128>(S_OFF"""
    edit(
        anchor,
        """                } else if constexpr (compact) {
                    static_assert(G==8 && NVFP4 && NTH==4 && SS==128);
                    simd<float,8> all = -INFINITY;
#pragma unroll 1
                    for(int b=0;b<16;++b){
                        auto blk=slm_block_load<float,64>(S_OFF + uint32_t(b)*256u);
#pragma unroll
                        for(int r=0;r<8;++r)
                            all=max(all,simd<float,8>(blk.template select<8,1>(8*r)));
                    }
                    mx=0.0f; // upper eight lanes are inactive
                    mx.template select<8,1>(0)=all;
"""
        + anchor,
    )
    return code


def fixture():
    code = page_compare.fixture()
    check(
        sha256(code.encode()).hexdigest()
        == "0775afdc0f7087a73868134165b225d36d8dacaa7d2b34c82440cfdc52ee57cd",
        "four-cell PP check",
    )
    for a, b in (
        ("101u, 229u, 357u, 485u", "357u, 869u, 1381u, 1893u"),
        ("101 + 128 * arm", "357 + 512 * arm"),
        ("wk.use(arm & 1)", "wk.use(0)"),
        ("wv.use(arm & 2)", "wv.use(2)"),
        ("wk.proof(k,arm&1)", "wk.proof(k,0)"),
        ("wv.proof(v,arm&2)", "wv.proof(v,2)"),
    ):
        code = page_compare.replace(code, a, b)
    return page_compare.replace(code, "local_mem_size>() >= 16384", "local_mem_size>() >= 16640", 2)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value_compare.compare(FILES, render, fixture)
