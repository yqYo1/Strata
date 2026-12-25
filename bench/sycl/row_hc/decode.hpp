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
template<int T, bool Packed, int Pitch = 256, int Slots = T>
SYCL_ESIMD_FUNCTION inline void down_tile(const prefill::Tile* src, const std::uint16_t* ref,
                                          const float* x, float* out, int id) {
#pragma clang fp contract(off)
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
            if constexpr (Pitch == 256)
                es::block_store<float, 16>(out + (id * T + t) * 16, s);
            else {
                U rows(row * 16, 1);
                es::scatter<float,16>(out, (rows + (slab * Slots + t) * Pitch) * 4u, s);
            }
        }
}

template<int T, bool Packed>
inline void down(sycl::queue& q, const prefill::Tile* src, const std::uint16_t* ref,
                 const float* x, float* out) {
    q.parallel_for(sycl::nd_range<1>(64 * 16, 4), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        down_tile<T,Packed>(src,ref,x,out,item.get_global_id(0));
    });
}
}

namespace row_hc::decode {
// Reduce every fourth group of eight, pairing groups separated by
// 16, then 8, then 4. Each leaf consumes two adjacent groups.
template<int T, bool Packed, int Start, int Step>
SYCL_ESIMD_FUNCTION inline es::simd<float, T * 32>
pair_sum(const prefill::Tile* src, const std::uint16_t* ref, const float* x, int row) {
#pragma clang fp contract(off)
    if constexpr (Step < 32) {
        auto a = pair_sum<T, Packed, Start, Step * 2>(src, ref, x, row);
        auto b = pair_sum<T, Packed, Start + Step, Step * 2>(src, ref, x, row);
        return a + b;
    } else {
        es::simd<std::uint32_t, 128> words;
        F scale;
        if constexpr (Packed) {
            const auto* tile = src + row * 8 + Start / 4;
            scale = es::block_load<sycl::half, 16>(tile->scale);
            words.select<64, 1>(0) = es::block_load<std::uint32_t, 64>(
                reinterpret_cast<const std::uint32_t*>(tile->values + (Start % 4) * 2));
        } else {
            words = es::load_2d<std::uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const std::uint32_t*>(ref), 511, 8191, 511, Start * 4, row * 16);
        }
        es::simd<float, T * 32> result;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            es::simd<float, 8> a[T];
            F dot[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                a[t] = es::block_load<float, 8>(x + t * 256 + 8 * (Start + p));
                dot[t] = 0.f;
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                F w;
                if constexpr (Packed) {
                    U v = words.select<16, 1>((p * 2 + c / 4) * 16);
                    es::simd<int, 16> s = v << (24 - 8 * (c % 4));
                    F value = s >> 24;
                    w = round_weight(value * scale);
                } else {
                    U pair = words.select<16, 1>((p * 4 + c / 2) * 16);
                    U bits = (c & 1) ? (pair & 0xffff0000u) : (pair << 16);
                    w = bits.bit_cast_view<float>();
                }
#pragma unroll
                for (int t = 0; t < T; ++t) dot[t] = math::fma(w, F(a[t][c]), dot[t]);
            }
#pragma unroll
            for (int t = 0; t < T; ++t)
                result.template select<16, 1>((p * T + t) * 16) = dot[t];
        }
        return result;
    }
}

template<int T, bool Packed>
inline void up(sycl::queue& q, const prefill::Tile* src, const std::uint16_t* ref,
               const float* x, float* out) {
    auto body = [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
        const int row = item.get_global_id(0);
        auto a = pair_sum<T, Packed, 0, 4>(src, ref, x, row);
        auto b = pair_sum<T, Packed, 2, 4>(src, ref, x, row);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            F even = a.template select<16, 1>(16 * t) + b.template select<16, 1>(16 * t);
            F odd = a.template select<16, 1>(16 * (t + T)) + b.template select<16, 1>(16 * (t + T));
            es::block_store<float, 16>(out + t * 8192 + row * 16, even + odd);
        }
    };
    const sycl::nd_range<1> grid(512, 4);
    q.parallel_for(grid, body);
}

template<int T>
struct Inputs {
    const float* row[T];
};

// One work-item per residue modulo four in the eight-column tree.
// Leaves are disjoint. Preserve the three inner tree levels independently.
template<int T, bool Packed, int Start, int Step>
SYCL_ESIMD_FUNCTION inline es::simd<float, T * 16>
quarter(const prefill::Tile* src, const std::uint16_t* ref, Inputs<T> x, int row, int lane) {
#pragma clang fp contract(off)
    if constexpr (Step < 32) {
        auto a = quarter<T, Packed, Start, Step * 2>(src, ref, x, row, lane);
        auto b = quarter<T, Packed, Start + Step, Step * 2>(src, ref, x, row, lane);
        return a + b;
    } else {
        es::simd<std::uint32_t, 64> words;
        F scale;
        if constexpr (Packed) {
            const auto* tile = src + row * 8 + Start / 4;
            scale = es::block_load<sycl::half, 16>(tile->scale);
            words.select<32, 1>(0) = es::block_load<std::uint32_t, 32>(
                reinterpret_cast<const std::uint32_t*>(tile->values + lane * 2));
        } else {
            words = es::load_2d<std::uint32_t, 4, 16, 1, true, false>(
                reinterpret_cast<const std::uint32_t*>(ref), 511, 8191, 511, (Start + lane) * 4, row * 16);
        }
        es::simd<float, 8> a[T];
        F dot[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            a[t] = es::block_load<float, 8>(x.row[t] + 8 * (Start + lane));
            dot[t] = 0.f;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            F w;
            if constexpr (Packed) {
                U v = words.select<16, 1>((c / 4) * 16);
                es::simd<int, 16> s = v << (24 - 8 * (c % 4));
                F value = s >> 24;
                w = round_weight(value * scale);
            } else {
                U pair = words.select<16, 1>((c / 2) * 16);
                U bits = (c & 1) ? (pair & 0xffff0000u) : (pair << 16);
                w = bits.bit_cast_view<float>();
            }
#pragma unroll
            for (int t = 0; t < T; ++t) dot[t] = math::fma(w, F(a[t][c]), dot[t]);
        }
        es::simd<float, T * 16> result;
#pragma unroll
        for (int t = 0; t < T; ++t)
            result.template select<16, 1>(t * 16) = dot[t];
        return result;
    }
}

template<int T, bool Packed>
inline void split_up(sycl::queue& q, const prefill::Tile* src, const std::uint16_t* ref,
                     Inputs<T> x, float* out) {
    static_assert(T >= 1 && T <= 4);
    q.parallel_for(sycl::nd_range<1>(512 * 4, 4), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
        es::slm_init<4 * T * 64>();
        const int row = item.get_group(0);
        const int lane = item.get_local_id(0);
        auto part = quarter<T, Packed, 0, 4>(src, ref, x, row, lane);
        if constexpr (T == 3) {
            es::slm_block_store<float, 32>(lane * T * 64, part.template select<32, 1>(0));
            es::slm_block_store<float, 16>(lane * T * 64 + 128, part.template select<16, 1>(32));
        } else es::slm_block_store<float, T * 16>(lane * T * 64, part);
        es::barrier();
        if (lane < T) {
            F a = es::slm_block_load<float, 16>(lane * 64);
            F b = es::slm_block_load<float, 16>((T + lane) * 64);
            F c = es::slm_block_load<float, 16>((2 * T + lane) * 64);
            F d = es::slm_block_load<float, 16>((3 * T + lane) * 64);
            es::block_store<float, 16>(out + lane * 8192 + row * 16, (a + c) + (b + d));
        }
    });
}
}
