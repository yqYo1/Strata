#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace row_hc::decode {
namespace es = sycl::ext::intel::esimd;
namespace math = sycl::ext::intel::experimental::esimd;
using F = es::simd<float, 16>;
using U = es::simd<std::uint32_t, 16>;

SYCL_ESIMD_FUNCTION inline F round_weight(F x) {
    U u = x.bit_cast_view<std::uint32_t>();
    U rounded = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return rounded.bit_cast_view<float>();
}

// One 128-column slab of sixteen HC down rows. Follow the G25
// accumulation tree, including the four interleaved 8-column sums.
template<int T, bool Packed>
inline void down(sycl::queue& q, const prefill::Tile* src, const std::uint16_t* ref,
                 const float* x, float* out) {
    q.parallel_for(sycl::nd_range<1>(64 * 16, 4), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
        const int id = item.get_global_id(0);
        const int slab = id / 16, row = id % 16;
        es::simd<float, 128> a[T];
        F sums[T][4];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            a[t] = es::block_load<float, 128>(x + t * 8192 + slab * 128);
#pragma unroll
            for (int j = 0; j < 4; ++j) sums[t][j] = 0.f;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            es::simd<std::uint32_t, 128> words[2];
            F scale;
            if constexpr (Packed) {
                const auto* tile = src + row * 256 + slab * 4 + k;
                scale = es::block_load<sycl::half, 16>(tile->scale);
                words[0] = es::block_load<std::uint32_t, 128>(
                    reinterpret_cast<const std::uint32_t*>(tile->values));
            } else {
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    words[b] = es::load_2d<std::uint32_t, 8, 16, 1, true, false>(
                        reinterpret_cast<const std::uint32_t*>(ref), 16383, 255, 16383,
                        slab * 64 + k * 16 + b * 8, row * 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                F dot[T];
#pragma unroll
                for (int t = 0; t < T; ++t) dot[t] = 0.f;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = j * 8 + c;
                    F w;
                    if constexpr (Packed) {
                        U v = words[0].select<16, 1>((col / 4) * 16);
                        es::simd<int, 16> signed_bits = v << (24 - 8 * (col % 4));
                        F values = signed_bits >> 24;
                        w = round_weight(values * scale);
                    } else {
                        U pair = words[col / 16].select<16, 1>((col % 16 / 2) * 16);
                        U bits = (col & 1) ? (pair & 0xffff0000u) : (pair << 16);
                        w = bits.bit_cast_view<float>();
                    }
#pragma unroll
                    for (int t = 0; t < T; ++t)
                        dot[t] = math::fma(w, F(a[t][32 * k + col]), dot[t]);
                }
#pragma unroll
                for (int t = 0; t < T; ++t) sums[t][j] += dot[t];
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            F s = (sums[t][0] + sums[t][1]) + (sums[t][2] + sums[t][3]);
            es::block_store<float, 16>(out + (id * T + t) * 16, s);
        }
    });
}
}
