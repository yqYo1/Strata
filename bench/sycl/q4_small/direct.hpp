#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

// GPU-only prefill. One subgroup consumes one Q4_K output row directly.
// A 128-byte payload is four nibble pairs of 32-element scale groups.
namespace small_prefill {
constexpr int plane = 512 * 2048 / 256 * 144;

template<bool Gu, int Rows>
void project(sycl::queue& q, const uint8_t* packed, const uint16_t* activation,
             float* dst, int rows) {
    constexpr int width = Gu ? 2048 : 512;
    constexpr int outputs = Gu ? 1024 : 2048;
    auto x = reinterpret_cast<const sycl::half*>(activation);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(outputs * 32), sycl::range<1>(128)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        int row = it.get_global_linear_id() / 32;
        auto sg = it.get_sub_group();
        int lane = sg.get_local_linear_id();
        int stream = Gu ? (row & 1) : 2;
        int weight_row = Gu ? row / 2 : row;
        auto src = packed + stream * plane + weight_row * (width/256) * 144;
        float sum[Rows] = {};
        int pair = lane / 8, col = (lane % 8) * 4;
        for (int b = 0; b < width/256; ++b) {
            const auto* block = src + b*144;
            auto dm = reinterpret_cast<const sycl::half*>(block);
            float unit = float(dm[0]), minimum = float(dm[1]);
            uint32_t word = reinterpret_cast<const uint32_t*>(block+16)[lane];
#pragma unroll
            for (int hi=0; hi<2; ++hi) {
                int group = 2*pair + hi;
                int index = group & 3;
                uint32_t lo = block[4+index], mid = block[8+index], both = block[12+index];
                int scale = group<4 ? lo&63 : (both&15) | ((lo>>6)<<4);
                int offset = group<4 ? mid&63 : (both>>4) | ((mid>>6)<<4);
                float d = unit*scale, z = minimum*offset;
                int base = b*256 + group*32 + col;
#pragma unroll
                for (int c=0; c<4; ++c) {
                    int quant = (word >> (8*c+4*hi)) & 15;
                    float w = float(sycl::half(d*quant-z));
#pragma unroll
                    for (int m=0; m<Rows; ++m) {
                        if (m<rows) sum[m] = sycl::fma(float(x[m*width+base+c]), w, sum[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m=0; m<Rows; ++m) {
            float y = sycl::reduce_over_group(sg, sum[m], sycl::plus<float>());
            if (m<rows && lane==0) dst[m*outputs+row] = y;
        }
    });
}

template<bool Gu>
void dispatch(sycl::queue& q, const uint8_t* p, const uint16_t* x, float* y, int rows) {
    if(rows==1) project<Gu,1>(q,p,x,y,rows);
    else if(rows==2) project<Gu,2>(q,p,x,y,rows);
    else if(rows<=4) project<Gu,4>(q,p,x,y,rows);
    else project<Gu,8>(q,p,x,y,rows);
}
}
