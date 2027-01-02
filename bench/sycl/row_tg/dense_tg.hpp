#pragma once
// G25 Qwen4 serial TG only. The three dense K sizes, complete
// output tiles and widths are checked before capture.
#include <cstdint>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

namespace row_tg::dense {
namespace xe = sycl::ext::intel::esimd;
template <int Mask, int Blocks, int Width, bool Pair = false> class Dot;

template <int Mask, int Blocks, int Width, bool Pair = false>
static void issue(sycl::queue &q, const uint8_t *w, const uint8_t *x, float *out, int n, int actual,
                  const uint8_t *second_w = nullptr, float *second_out = nullptr) {
#pragma clang fp contract(off)
    static_assert((Width == 0) == !(Mask & 4));
    static_assert(!(Mask & 8) || Width == 2);
    static_assert(Blocks == 16 || Blocks == 64 || Blocks == 128);
    constexpr int T = (Mask & 8) ? 2 : 4;
    const int active = Width ? Width : actual;
    constexpr int Workers = 8;
    static_assert(!Pair || (Blocks == 64 && (Mask == 0 || Mask == 4)));
    q.parallel_for<Dot<Mask, Blocks, Width, Pair>>(
        sycl::nd_range<1>(size_t(n / 16) * (Pair ? 2 : 1) * Workers, Workers),
        [=](sycl::nd_item<1> item) [[intel::sycl_explicit_simd]] {
            xe::slm_init<Workers * T * 64>();
            const int lane = item.get_local_linear_id();
            const int group = item.get_group_linear_id();
            const bool second = Pair && group >= 32;
            const int base = 16 * (Pair ? (group & 31) : group);
            const uint8_t *tile = (second ? second_w : w) + size_t(base) * Blocks * 34;
            float *dst = second ? second_out : out;
            xe::simd<uint32_t, 16> col(base, 1);
            auto valid = col < uint32_t(n);
            xe::simd<float, 16> sum[T];
#pragma unroll
            for (int r = 0; r < T; ++r)
                sum[r] = 0.f;
            for (int i = lane; i < Blocks; i += Workers) {
                const auto *weights = tile + i * 544;
                auto raw = xe::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(weights));
                xe::simd<float, 16> wd = raw.template bit_cast_view<sycl::half>().read();
                auto data = xe::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t *>(weights + 32));
                xe::simd<int8_t, 512> b = data.template bit_cast_view<int8_t>();
                xe::simd<uint32_t, T * 8> words = 0;
                xe::simd<float, T> ad = 0.f;
#pragma unroll
                for (int r = 0; r < T; ++r) {
                    if (r < active) {
                        const auto *a = x + (r * Blocks + i) * 36;
                        words.template select<8, 1>(r * 8) =
                            xe::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(a + 4));
                        xe::simd<uint16_t, 1> h = reinterpret_cast<const uint16_t *>(a)[0];
                        xe::simd<float, 1> ds = h.template bit_cast_view<sycl::half>().read();
                        ad[r] = ds[0];
                    }
                }
                xe::simd<int8_t, T * 32> a = words.template bit_cast_view<int8_t>();
                xe::simd<int32_t, T * 16> zero = 0;
                auto product = xe::xmx::dpas<8, T, int32_t>(zero, b, a);
#pragma unroll
                for (int r = 0; r < T; ++r) {
                    if (r < active) {
                        const float d = ad[r];
                        const xe::simd<float, 16> scale = wd * d;
                        xe::simd<int32_t, 16> part = product.template select<16, 1>(r * 16);
                        xe::simd<float, 16> dot = part;
                        xe::simd<float, 16> term = scale * dot;
                        if constexpr (Mask == 16) {
                            // Diagnostic reproducer for the fully unmasked update.
                            sum[r] = sum[r] + term;
                        } else if constexpr (Mask & 1) {
                            // Keep the original FP32 product boundary. Only the
                            // second mask on the running sum is redundant.
                            term.merge(0.f, !valid);
                            sum[r] = sum[r] + term;
                        } else {
                            term.merge(0.f, !valid);
                            const xe::simd<float, 16> next = sum[r] + term;
                            sum[r].merge(next, valid);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < T; ++r)
                if (r < active)
                    xe::slm_block_store<float, 16>((T * lane + r) * 64, sum[r]);
            xe::barrier();
            if (lane < active) {
                xe::simd<float, 16> part[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    part[j] = xe::slm_block_load<float, 16>((T * j + lane) * 64);
#pragma unroll
                for (int step = 4; step; step >>= 1) {
#pragma unroll
                    for (int j = 0; j < step; ++j)
                        part[j] += part[j + step];
                }
                if constexpr (Mask & 2)
                    xe::block_store<float, 16>(dst + lane * n + base, part[0]);
                else
                    xe::scatter<float, 16>(dst, (col + uint32_t(lane) * uint32_t(n)) * 4u, part[0], valid);
            }
        });
}

template <int Mask, int Width>
static void project(sycl::queue &q, const void *weights, const void *xq, float *out, int k, int n, int rows) {
    static_assert((Mask >= 0 && Mask < 8) || (Mask >= 12 && Mask <= 15));
    static_assert(Width == 0 || (Width >= 2 && Width <= 4));
    const auto *w = static_cast<const uint8_t *>(weights);
    const auto *x = static_cast<const uint8_t *>(xq);
    if (!w || !x || !out || rows < 2 || rows > 4 || (Width && rows != Width) ||
        (reinterpret_cast<uintptr_t>(out) & 15u) || n <= 0 || n % 16)
        throw std::invalid_argument("TG dense tile");
    if (k == 2048 && (n == 512 || n == 4096 || n == 8192))
        issue<Mask, 64, Width>(q, w, x, out, n, rows);
    else if (k == 4096 && n == 2048)
        issue<Mask, 128, Width>(q, w, x, out, n, rows);
    else if (k == 512 && n == 2048)
        issue<Mask, 16, Width>(q, w, x, out, n, rows);
    else
        throw std::invalid_argument("TG dense shape");
}

template <int Width>
static void pair(sycl::queue &q, const void *w0, const void *w1, const void *xq,
                 float *y0, float *y1, int k, int n, int rows) {
    static_assert(Width == 0 || (Width >= 2 && Width <= 4));
    if (!w0 || !w1 || w0 == w1 || !xq || !y0 || !y1 || k != 2048 || n != 512 ||
        rows < 2 || rows > 4 || (Width && rows != Width))
        throw std::invalid_argument("TG dense pair");
    const auto a = reinterpret_cast<uintptr_t>(y0), b = reinterpret_cast<uintptr_t>(y1);
    if (((a | b) & 15u) || (a > b ? a-b : b-a) < sizeof(float) * rows * n)
        throw std::invalid_argument("TG dense pair output");
    issue<Width ? 4 : 0, 64, Width, true>(q, static_cast<const uint8_t *>(w0),
        static_cast<const uint8_t *>(xq), y0, n, rows, static_cast<const uint8_t *>(w1), y1);
}
} // namespace row_tg::dense
