"""G25 serial decode T5..8. Keep the subgroup kernels' original reduction trees."""

LOAD = r"""
using HCTile = row_hc::prefill::Tile;
inline sycl::uint4 hc_decode_eight(const HCTile* src, int row, int stride, int group) {
    const auto& block = src[(row / 16) * stride + group / 4];
    const int r = row % 16;
    const float scale = float(block.scale[r]);
    sycl::uint4 words;
#pragma unroll
    for (int j=0; j<4; ++j) {
        const auto* bytes = block.values[2*(group%4)+j/2][r];
        uint32_t pair = 0;
#pragma unroll
        for (int k=0; k<2; ++k) {
            const float w = float(bytes[2*(j%2)+k])*scale;
            const auto bits = sycl::bit_cast<uint32_t>(w);
            const auto bf = (bits + 0x7fffu + ((bits>>16)&1u)) >> 16;
            pair |= bf << (16*k);
        }
        words[j] = pair;
    }
    return words;
}

inline const HCTile* hc_decode_source(const GrMulti& m, bool up) {
    auto& c = *row_tg::selector::active;
    const int layer = up ? c.up_layer : c.down_layer;
    int& count = up ? c.up_count : c.down_count;
    const auto* bank = row_hc::live;
    if (!bank || m.T<5 || m.T>8 || layer!=count/2)
        throw std::logic_error("wide HC capture");
    const int matrix = (count%2)*2 + int(up);
    const auto* expected = bank->tg + matrix*row_hc::prefill::elements;
    for (int t=0; t<m.T; ++t)
        if ((up ? m.a[t].w_up : m.a[t].w_down)!=expected)
            throw std::logic_error("wide HC view");
    ++count;
    return bank->layer(layer).matrix[matrix];
}
"""

DOWN = r"""
        else if (row_tg::selector::active && row_tg::selector::active->down_layer>=0) {
            if (big) throw std::logic_error("wide HC GRF");
            auto* weights = hc_decode_source(m,false);
            st->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float,1> tl(sycl::range<1>(kFusedGrMaxT*GRS_COLS),cgh);
                const sycl::nd_range<3> nr(sycl::range(1,1,GRS_SLICES*THREADS),sycl::range(1,1,THREADS));
                cgh.parallel_for(nr,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    gr_down_sliced_kernel<false,true>(m,tl.get_multi_ptr<sycl::access::decorated::no>().get(),weights);
                });
            });
        }
"""

UP = r"""
    if (row_tg::selector::active && row_tg::selector::active->up_layer>=0) {
        if (C!=16 || gr_up_ilp()) throw std::logic_error("wide HC shape");
        auto* weights = hc_decode_source(m,true);
        if (m.cached_norm || m.cached_lo) {
            st->parallel_for(r,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                gr_up_multi_kernel<C,false,false,true,true>(m,weights);
            });
        } else {
            if (grf) throw std::logic_error("wide HC up GRF");
            st->parallel_for(r,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                gr_up_multi_kernel<C,false,false,false,true>(m,weights);
            });
        }
        return;
    }
"""


def render(text):
    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(old)
        text = text.replace(old, new)

    sig = "__dpct_inline__ void gr_down_sliced_kernel(GrMulti m, float* tile"
    change("template <bool MORE = false>\n"+sig,
           LOAD+"template <bool MORE = false, bool Packed = false>\n"+sig+", const HCTile* weights=nullptr")
    line = "wv[cc] = ok ? reinterpret_cast<const sycl::uint4*>(wrow + c0)[q + 4 * cc] : sycl::uint4(0, 0, 0, 0);"
    change(line, "wv[cc] = Packed && r<LR ? hc_decode_eight(weights,r,D/32,sl*16+cc*4+q) : "+line.removeprefix("wv[cc] = "))
    sig = "__dpct_inline__ void gr_up_multi_kernel(GrMulti m"
    change("bool REUSE = false>\n"+sig,
           "bool REUSE = false, bool Packed = false>\n"+sig+", const HCTile* weights=nullptr")
    start = text.index(sig)
    wa = "const sycl::uint4 wa = *(w4 + lane);"
    at = text.index(wa,start)
    if at > text.index("const sycl::uint4 wb",start):
        raise ValueError("up weight read")
    text = text[:at]+"const sycl::uint4 wa = Packed ? hc_decode_eight(weights,i,LR/32,lane) : *(w4 + lane);"+text[at+len(wa):]
    line = 'if(gf_enabled(st,m) && gf_phase("down")) gf_dispatch_down(st,m);'
    change(line, line+DOWN)
    start = text.index("void launch_gr_up_cols(")
    at = text.index("    if (m.cached_norm || m.cached_lo)",start)
    return text[:at]+UP+text[at:]
