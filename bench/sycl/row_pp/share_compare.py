"""Two independent cooperative operations for PP attention with compact scores."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_compare
from page_compare import replace
from value_compare import compare
from dual_unit import LOCK, ROOT, check

FILES = score_compare.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)


def render():
    code = score_compare.render()
    check(
        sha256(code.encode()).hexdigest()
        == "15d325d8bc6a2fae436d0815cefbd4bc881b76d7d79986eade5f86c06d490fd5",
        "compact scores source",
    )

    def edit(a, b, n=1):
        nonlocal code
        code = replace(code, a, b, n)

    edit(
        "const unsigned scores=qwen4_prefill>>9;",
        """const unsigned share=qwen4_prefill>>11;
    if(share && (share>3 || (qwen4_prefill&2047u)!=1893))return false;
    const unsigned scores=(qwen4_prefill&2047u)>>9;""",
    )
    edit(
        "if (scores==3) launch<2,2,true,1893>",
        """if (share==3) launch<2,2,true,8037>(*st,b,nb);
        else if (share==2) launch<2,2,true,5989>(*st,b,nb);
        else if (share==1) launch<2,2,true,3941>(*st,b,nb);
        else if (scores==3) launch<2,2,true,1893>""",
    )
    edit("(Variant>>9)<=3", "((Variant>>9)<=3 || ((Variant&2047u)==1893 && (Variant>>11)<=3))")
    edit(
        "constexpr uint32_t SLM_BYTES = peaks + (partial_max ? 256u : 0u);",
        """constexpr bool share_rows=(Variant & 2048u)!=0;
    constexpr bool share_probs=(Variant & 4096u)!=0;
    constexpr uint32_t row_off = peaks + (partial_max ? 256u : 0u);
    constexpr uint32_t SLM_BYTES = row_off + (share_rows ? 512u : 0u);
    static_assert(!(share_probs || share_rows) ||
                  (partial_max && compact && G==8 && NTH==4 && SS==128 && pitch==32 && NVFP4));""",
    )

    # No barrier added for row sharing. t publishes before the first
    # existing barrier and retains the row IDs until the end of the step.
    marker = "                if constexpr (partial_max)\n                    slm_block_store<float,16>(peaks+64u*t,peak);"
    edit(
        marker,
        marker
        + """
                if constexpr(share_rows)
                    slm_block_store<int,32>(row_off+128u*t,rowsK);""",
    )
    marker = "const simd<int, 32> rowsV = cell_rows(idsb, a.pt, c0 + 32 * st, n, kvh, a.nkv, a.pshift, a.pmask, fallback);"
    edit(
        marker,
        """simd<int,32> rowsV;
                    if constexpr(share_rows)
                        rowsV=slm_block_load<int,32>(row_off+128u*st);
                    else
                        rowsV=cell_rows(idsb,a.pt,c0+32*st,n,kvh,a.nkv,a.pshift,a.pmask,fallback);""",
    )

    # With partial maxima, no other thread is still reading the score
    # region. Compute P in place for this thread's 32 cells. Never change
    # the order of the 128 additions or pre-multiply by a V scale here.
    edit("bool FourValue=false>", "bool FourValue=false, bool SharedP=false>")
    edit("(Variant&256u)!=0>(", "(Variant&256u)!=0, share_probs>(", 2)
    edit(
        "p_cells[c] = exp2(srow - m_sub);",
        """if constexpr(SharedP) {
                static_assert(Compact && ValueRows && FourValue && GH==8);
                p_cells[c]=srow;
            } else p_cells[c]=exp2(srow - m_sub);""",
    )
    marker = "                const simd<float, 16> m_new = max(m, mx);"
    edit(
        marker,
        marker
        + """
                if constexpr(share_probs) {
                    simd<float,16> peak_copy=m_new;
                    simd<float,64> top;
#pragma unroll
                    for(int j=0;j<8;++j)
                        top.template select<8,1>(8*j)=peak_copy.template select<8,1>(0);
#pragma unroll
                    for(int b=0;b<4;++b){
                        const uint32_t off=S_OFF+1024u*t+256u*b;
                        simd<float,64> values=slm_block_load<float,64>(off);
                        simd<float,64> p=exp2(values-top);
                        slm_block_store<float,64>(off,p);
                    }
                    barrier();
                }""",
    )
    return code


def fixture():
    text = score_compare.fixture()
    check(
        sha256(text.encode()).hexdigest()
        == "6968f89ffa5c84a9a200ec43877e18785e83ecad3de709c7cf5716fd544d3539",
        "compact scores fixture",
    )
    text = replace(text, "357u, 869u, 1381u, 1893u", "1893u, 3941u, 5989u, 8037u")
    return replace(text, "357 + 512 * arm", "1893 + 2048 * arm")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(FILES, render, fixture)
