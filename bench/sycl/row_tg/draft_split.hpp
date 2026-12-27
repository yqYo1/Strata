// Original row_tg serial draft test. M = 8, N-strip = 16.
// Convert once while loading the drafter. This is the only weight
// layout for a converted projection. The component keeps a second
// copy solely to compare to the linked control in one process.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace row_tg::draft_projection {
namespace vec = sycl::ext::intel::esimd;
namespace ops = sycl::ext::intel::experimental::esimd;
using Precision = vec::xmx::dpas_argument_type;
using I = std::int32_t;
using F16 = vec::simd<float, 16>;
using F128 = vec::simd<float, 128>;
using Dot = vec::simd<I, 128>;

static std::vector<uint8_t> split_pack(const std::vector<uint8_t> &raw, int rows, int k) {
    if ((k != 2048 && k != 6144) || rows % 16 || raw.size() != size_t(k) * rows / 32 * 18)
        throw std::logic_error("split input shape");
    std::vector<uint8_t> packed(raw.size());
    const int nb = k / 32;
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < nb; ++block) {
            const auto *src = raw.data() + (row * nb + block) * 18;
            int tile = (row / 16) * nb + block;
            auto *scale = packed.data() + rows * k / 2 + 32 * tile + 2 * (row % 16);
            scale[0] = src[0];
            scale[1] = src[1];
            for (int byte = 0; byte < 16; ++byte) {
                int j = (byte * 2) % 16;
                int shift = byte < 8 ? 0 : 4;
                int lo = ((src[2 + j] >> shift) & 15) ^ 8;
                int hi = ((src[3 + j] >> shift) & 15) ^ 8;
                packed[tile * 256 + (byte / 4) * 64 + (row % 16) * 4 + byte % 4] = uint8_t(lo + 16 * hi);
            }
        }
    }
    return packed;
}

struct Pair {
    const uint8_t *weight;
    float *output;
};

// Every thread computes exactly four FP32 partial tiles, indexed
// by the two block IDs which first meet at the XOR16 stage and
// the two signed half-blocks in each. One work-group covers 16
// output rows for all eight tokens, including their reduction.
template <int K>
static void draft_split(sycl::queue &q, Pair a, Pair b, int nrows, int count, const int8_t *x,
                        const float *d) {
    constexpr int nb = K / 32;
    constexpr int steps = K / 512;
    constexpr int threads = 8;
    constexpr int width = 16;
    constexpr int shared = threads * 2 * 8 * width * sizeof(float);
    static_assert(shared == 8192 && (K == 2048 || K == 6144));
    if ((K == 2048 && (nrows != 6144 || count != 2)) || (K == 6144 && (nrows != 2048 || count != 1)))
        throw std::logic_error("split dimensions");
    q.parallel_for(
        sycl::nd_range<1>(nrows / width * count * threads, threads),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            vec::slm_init<shared>();
            const int t = int(it.get_local_linear_id());
            const int group = int(it.get_group_linear_id());
            const Pair chosen = (group < nrows / width) ? a : b;
            const int strip = group % (nrows / width);
            const auto *w = reinterpret_cast<const uint32_t *>(chosen.weight) + strip * nb * 64;
            const auto *scale =
                reinterpret_cast<const uint16_t *>(chosen.weight + nrows * K / 2) + strip * nb * 16;
            F128 low0(0.f), high0(0.f), low1(0.f), high1(0.f);
#pragma unroll 1
            for (int step = 0; step < steps; ++step) {
#pragma unroll
                for (int which = 0; which < 2; ++which) {
                    int block = step * 16 + t + which * 8;
                    vec::simd<I, 64> act;
                    auto tile = vec::block_load<uint32_t, 64>(w + block * 64);
                    auto d16 = vec::block_load<uint16_t, 16>(scale + block * 16);
                    auto dw = vec::convert<float>(d16.template bit_cast_view<sycl::half>().read());
                    vec::simd<uint32_t, 8> indices(4u * block, 4u * nb);
                    auto dx = vec::gather<float, 8>(d, indices);
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        act.template select<8, 1>(8 * row) =
                            vec::block_load<I, 8>(reinterpret_cast<const I *>(x + row * K + 32 * block));
                    // Zero alternate sixteen K positions in registers. Keep
                    // the original half-block scaling and FP32 FMA order.
                    vec::simd<uint32_t, 64> lo(0), hi(0);
                    lo.template select<32, 1>(0) = tile.template select<32, 1>(0);
                    hi.template select<32, 1>(32) = tile.template select<32, 1>(32);
                    Dot left = vec::xmx::dpas<8, 8, I, I, uint32_t, I, Precision::s4, Precision::s8>(
                        Dot(0), lo, act);
                    Dot right = vec::xmx::dpas<8, 8, I, I, uint32_t, I, Precision::s4, Precision::s8>(
                        Dot(0), hi, act);
                    F128 weight;
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        weight.template select<16, 1>(16 * row) = dw * float(dx[row]);
                    if (!which) {
                        low0 = ops::fma<float, 128>(weight, vec::convert<float>(left), low0);
                        high0 = ops::fma<float, 128>(weight, vec::convert<float>(right), high0);
                    } else {
                        low1 = ops::fma<float, 128>(weight, vec::convert<float>(left), low1);
                        high1 = ops::fma<float, 128>(weight, vec::convert<float>(right), high1);
                    }
                }
            }
            F128 low = low0 + low1;
            F128 high = high0 + high1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                vec::slm_block_store<float, 64>(t * 1024 + j * 256,
                                                low.template select<64, 1>(64 * j).read());
                vec::slm_block_store<float, 64>(t * 1024 + 512 + j * 256,
                                                high.template select<64, 1>(64 * j).read());
            }
            vec::barrier();
            F16 output(0.f);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                F16 reduced[4];
#pragma unroll
                for (int block = 0; block < 4; ++block) {
                    int first = 1024 * block + 512 * half + 64 * t;
                    reduced[block] = vec::slm_block_load<float, 16>(first) +
                                     vec::slm_block_load<float, 16>(first + 4096);
                }
                F16 sum = (reduced[0] + reduced[2]) + (reduced[1] + reduced[3]);
                if (!half)
                    output = sum;
                else
                    output += sum;
            }
            vec::block_store<float, 16>(chosen.output + t * nrows + strip * width, output);
        });
}
} // namespace row_tg::draft_projection
