"""PP control and independent four-cell K/V formats for expanded NVFP4 scratch."""

import hashlib
import value_expand
from dual_unit import check


# With two KV heads and four cells a contiguous run of four rows cannot cross
# the intervening head. An arbitrary selection must use the per-row formula.
K = r"""if constexpr (FourKey) {
                        static_assert(ExpandedKey && Paired && QL==2 && NVFP4 && !Compact && !Partial);
                        auto data=reinterpret_cast<const int*>(a.kq);
                        if constexpr(FAST) {
#pragma unroll
                            for(int h=0;h<2;++h){
                                size_t page=size_t(rows[4*h])>>2;
                                A.template select<32,1>(32*h)=block_load<int,32>(data+256*page+32*s);
                            }
                        } else {
#pragma unroll
                            for(int j=0;j<8;++j){
                                size_t row=rows[j];
                                const auto* x=data+256*(row>>2)+32*s+8*(row&3);
                                A.template select<8,1>(8*j)=block_load<int,8>(x);
                            }
                        }
                    } else """
V = r"""if constexpr (FourValue) {
                    static_assert(ValueRows && ExpandedValue && NVFP4 && G==8 && PL==2);
                    auto data=reinterpret_cast<const int*>(a.vq);
                    if constexpr(FAST) {
                        size_t page=size_t(rowsV[4*k4])>>2;
                        B.template select<16,1>(16*k4)=block_load<int,16>(data+256*page+64*t+16*nt);
                    } else {
                        simd<int8_t,64> column;
#pragma unroll
                        for(int j=0;j<4;++j){
                            size_t row=rowsV[4*k4+j];
                            simd<int,16> tile=block_load<int,16>(data+256*(row>>2)+64*t+16*nt);
                            column.template select<16,4>(j)=tile.template bit_cast_view<int8_t>().template select<16,4>(int(row&3));
                        }
                        B.template select<16,1>(16*k4)=column.template bit_cast_view<int>();
                    }
                } else """


def render():
    s = value_expand.render()
    check(
        hashlib.sha256(s.encode()).hexdigest()
        == "55985c60b905898d2d4670e7a5c6c66b97c1dc6e73970a6d0fe32c696914e9dd",
        "wide comparison input",
    )

    def edit(old, new, count=1):
        nonlocal s
        check(s.count(old) == count, old)
        s = s.replace(old, new)

    edit("bool ExpandedKey>", "bool ExpandedKey, bool FourKey>")
    edit("bool ExpandedValue=false>", "bool ExpandedValue=false, bool FourValue=false>")
    edit("(Variant&32u)!=0>(", "(Variant&32u)!=0, (Variant&128u)!=0>(", 2)
    edit("(Variant&64u)!=0>(", "(Variant&64u)!=0, (Variant&256u)!=0>(", 2)
    edit("if constexpr (ExpandedKey) {", K + "if constexpr (ExpandedKey) {")
    edit("if constexpr (ExpandedValue) {", V + "if constexpr (ExpandedValue) {")
    edit("Variant<=101", "(Variant<=101 || ((Variant&127)==101 && Variant<=485))")
    edit(
        "const unsigned expanded = qwen4_prefill==101",
        """const unsigned pages=qwen4_prefill>>7;
    if(pages && ((qwen4_prefill&127)!=101 || pages>3 || ps!=4 || s.n_head_kv!=2))return false;
    const unsigned expanded = (qwen4_prefill&127)==101""",
    )
    edit(
        "if (expanded==3) launch<2, 2, true, 101>",
        """if (pages==3) launch<2,2,true,485>(*st,b,nb);
        else if (pages==2) launch<2,2,true,357>(*st,b,nb);
        else if (pages==1) launch<2,2,true,229>(*st,b,nb);
        else if (expanded==3) launch<2, 2, true, 101>""",
    )
    return s
