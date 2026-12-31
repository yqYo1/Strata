#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace row_pp::upmix {
namespace es = sycl::ext::intel::esimd;
namespace ex = sycl::ext::intel::experimental::esimd;
using Precision = es::xmx::dpas_argument_type;
constexpr int tokens = 2048, channels = 4, width = 2048, inner = 256;
constexpr int dim = channels * width;

// The row-major products upstream and downstream of this operation
// are unchanged. Only the full Qwen4 PP chunk has this contract.
struct Chunk {
    const uint16_t *low, *up;
    const float *residual, *scales, *norm;
    float *gates, *mixed;
    uint16_t *bf, *fp;
};

// The transposed 2D load of pairs of BF16s gives a complete
// 16-by-16 VNNI panel of W^T without a separate reorder pass.
// Each work item owns all four channel scores for its output.
template<int rows, bool fused, int grf = 256>
void project(sycl::queue &q, Chunk p) {
    static_assert(rows == 16 && (grf == 128 || grf == 256));
    using Tile = es::simd<float, 128>;
    constexpr int strips = rows / 8, groups = tokens / rows * (width / 16);
    constexpr int pitch = inner * 2 - 1;
    constexpr int wide = dim * 4 - 1, f32 = width * 4 - 1, f16 = width * 2 - 1;
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<grf>};
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(groups, 4), props,
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
            const int i = it.get_global_linear_id();
            const int d0 = i / (tokens / rows) * 16;
            const int t0 = i % (tokens / rows) * rows;
            Tile gates[strips][channels];
#pragma unroll
            for (int r = 0; r < strips; ++r)
#pragma unroll
                for (int c = 0; c < channels; ++c) gates[r][c] = 0.0f;

            const int *low = reinterpret_cast<const int *>(p.low);
            const int *up = reinterpret_cast<const int *>(p.up);
#pragma unroll 2
            for (int k = 0; k < inner / 2; k += 8) {
                es::simd<int, 8 * rows> x =
                    ex::lsc_load_2d<int, 8, rows>(low, pitch, tokens - 1, pitch, k, t0);
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    es::simd<int, 128> w = ex::lsc_load_2d<int, 8, 16, 1, true>(
                        up, pitch, dim - 1, pitch, k, c * width + d0);
#pragma unroll
                    for (int r = 0; r < strips; ++r) {
                        es::simd<int, 64> a = x.template select<64, 1>(64 * r);
                        gates[r][c] = es::xmx::dpas<8, 8, float, float, int, int,
                            Precision::bf16, Precision::bf16>(gates[r][c], w, a);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < strips; ++r) {
                const int t = t0 + r * 8;
                if constexpr (!fused) {
#pragma unroll
                    for (int c = 0; c < channels; ++c)
                        ex::lsc_store_2d<float, 16, 8>(p.gates, wide, tokens - 1, wide,
                                                        c * width + d0, t, gates[r][c]);
                } else {
                    Tile sum(0.0f);
                    es::simd<float, 32> scales = es::block_load<float, 32>(p.scales + t * channels);
#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        const int d = c * width + d0;
                        Tile x = ex::lsc_load_2d<float, 16, 8>(p.residual, wide, tokens - 1, wide, d, t);
                        es::simd<float, 16> w = es::block_load<float, 16>(p.norm + d);
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            es::simd<float, 16> v = x.select<16, 1>(16 * k);
                            float a = scales[channels * k + c];
                            x.select<16, 1>(16 * k) = (v * a) * w;
                        }
                        Tile den = es::exp<float, 128>(-gates[r][c]) + 1.0f;
                        Tile factor = es::div_ieee<float, 128>(Tile(1.0f), den);
                        sum = ex::fma<float, 128>(x, factor, sum);
                    }
                    sum *= 0.25f;
                    ex::lsc_store_2d<float, 16, 8>(p.mixed, f32, tokens - 1, f32, d0, t, sum);
                    es::simd<uint32_t, 128> u = sum.bit_cast_view<uint32_t>();
                    es::simd<uint16_t, 128> bf = ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                    es::simd<sycl::half, 128> fp = sum;
                    es::simd<uint16_t, 128> hf = fp.bit_cast_view<uint16_t>();
                    ex::lsc_store_2d<uint16_t, 16, 8>(p.bf, f16, tokens - 1, f16, d0, t, bf);
                    ex::lsc_store_2d<uint16_t, 16, 8>(p.fp, f16, tokens - 1, f16, d0, t, hf);
                }
            }
        });
    });
}
} // namespace row_pp::upmix
