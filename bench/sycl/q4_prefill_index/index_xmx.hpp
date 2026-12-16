// SPDX-License-Identifier: MIT
// B570 Qwen4 long prefill. Transform transient GEMM operands, never the index cache.
// Every key in this prefix is causally complete for every query in the batch.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <stdexcept>

namespace strata::prefill::index_xmx {
namespace e = sycl::ext::intel::esimd;
using e::simd;
using Half = sycl::half;
using Dot = simd<float, 128>;

constexpr int queries = 256;
constexpr int heads = queries * 4;
constexpr int dim = 128;
constexpr int packed_query_words = heads * dim;
constexpr int max_tile = 32768;
constexpr int tile_heads = 16;
constexpr int tile_keys = 32;

template<bool Tail> class Pack;
template<bool Correct, bool Fused> class Product;

// Store each row as 64 words of half pairs followed by 64 words
// of scaled remainders. There are two 64-element jobs per row.
// The geometry is used only on finite inputs in the screened range.
template<bool Tail = false>
inline void pack(sycl::queue& q, const float* src, uint32_t* out, int rows, int live = 0) {
    if (!src || !out || uintptr_t(src) % 16 || uintptr_t(out) % 64 ||
        rows < 16 || rows > max_tile || rows % 16 || (Tail && (live < 1 || live > rows)))
        throw std::invalid_argument("Qwen4 prefill index pack geometry");
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Pack<Tail>>(sycl::nd_range<1>(size_t(rows) * 2, 16),
                             [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int i = int(it.get_global_linear_id());
            const int offset = (i / 2) * dim + (i & 1) * 32;
            simd<float, 64> x = 0.f;
            if (!Tail || i < 2 * live) x = e::block_load<float, 64>(src + 64 * i);
            simd<Half, 64> hi = x;
            simd<float, 64> rounded = hi;
            simd<Half, 64> lo = (x - rounded) * 2048.f;
            e::block_store<uint32_t, 32>(out + offset, hi.bit_cast_view<uint32_t>().read());
            e::block_store<uint32_t, 32>(out + offset + 64, lo.bit_cast_view<uint32_t>().read());
        });
    });
}

SYCL_ESIMD_FUNCTION inline Dot multiply(Dot accum, simd<Half, 256> k, simd<Half, 128> q) {
    return e::xmx::dpas<8, 8, float, float, Half, Half>(accum, k, q);
}

// A holds eight query heads by K. For B, transpose pairs of adjacent
// K coordinates as dwords into [8 pairs][16 keys][2 halves].
template<bool Transpose>
SYCL_ESIMD_FUNCTION inline simd<Half, 256> load_rows(const uint32_t* p, int rows, int row, int x) {
    auto words = e::load_2d<uint32_t, 8, 16, 1, Transpose>(p, 511, rows - 1, 511, x, row);
    return words.template bit_cast_view<Half>().read();
}

// A thread computes four queries and 32 complete keys, with four FP32
// heads per query. Unfused writes the head-major dot tensor for B's
// reducer. Fused writes the final scores into the original padded rows.
template<bool Correct, bool Fused>
inline void product(sycl::queue& q, const uint32_t* qa, const uint32_t* kb,
                    int keys, int first, float* dst, int ld) {
    if (!qa || !kb || !dst || uintptr_t(qa) % 64 || uintptr_t(kb) % 64 ||
        uintptr_t(dst) % (Fused ? 4 : 16) || keys < 128 || keys > max_tile ||
        keys % 128 || first < 0 || first > 262144 - keys ||
        (Fused ? (ld < first + keys || ld > 262146) : (ld != keys)))
        throw std::invalid_argument("Qwen4 prefill index product geometry");
    const int cols = keys / tile_keys;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Product<Correct, Fused>>(
            sycl::nd_range<1>(size_t(heads / tile_heads) * cols, 16), props,
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int tid = int(it.get_global_linear_id());
                // One group covers a contiguous 4 by 4 grid of microtiles.
                const int group = tid / 16;
                const int col = ((group % (cols / 4)) * 4 + tid % 4) * tile_keys;
                const int row = ((group / (cols / 4)) * 4 + (tid / 4) % 4) * tile_heads;
                Dot sum[2][2], diff[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        sum[i][j] = 0.f;
                        if constexpr (Correct) diff[i][j] = 0.f;
                    }
                }
#pragma unroll 2
                for (int x = 0; x < 64; x += 8) {
                    auto a = load_rows<false>(qa, heads, row, x);
                    simd<Half, 256> al;
                    if constexpr (Correct) al = load_rows<false>(qa, heads, row, x + 64);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto b = load_rows<true>(kb, keys, col + j * 16, x);
                        simd<Half, 256> bl;
                        if constexpr (Correct) bl = load_rows<true>(kb, keys, col + j * 16, x + 64);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const simd<Half, 128> aq = a.template select<128, 1>(128 * i);
                            sum[i][j] = multiply(sum[i][j], b, aq);
                            if constexpr (Correct) {
                                const simd<Half, 128> low = al.template select<128, 1>(128 * i);
                                diff[i][j] = multiply(diff[i][j], b, low);
                                diff[i][j] = multiply(diff[i][j], bl, aq);
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        Dot dots = sum[i][j];
                        if constexpr (Correct) dots += diff[i][j] * (1.f / 2048.f);
                        const int start = row + i * 8, b = col + j * 16;
                        if constexpr (Fused) {
#pragma unroll
                            for (int t = 0; t < 2; ++t) {
                                simd<float, 16> v = 0.f;
#pragma unroll
                                for (int h = 0; h < 4; ++h) {
                                    simd<float, 16> d = dots.template select<16, 1>((4 * t + h) * 16);
                                    simd<float, 16> positive = 0.f;
                                    positive.merge(d, d > 0.f);
                                    v += positive;
                                }
                                // max_blocks includes two spare columns. Odd rows
                                // need not be 16-byte aligned.
                                e::block_store<float, 16>(dst + (start / 4 + t) * ld + first + b, v,
                                                          e::properties{e::alignment<4>});
                            }
                        } else {
#pragma unroll
                            for (int h = 0; h < 8; ++h) {
                                simd<float, 16> v = dots.template select<16, 1>(h * 16);
                                e::block_store<float, 16>(dst + (start + h) * ld + b, v);
                            }
                        }
                    }
                }
            });
    });
}
}  // namespace strata::prefill::index_xmx
