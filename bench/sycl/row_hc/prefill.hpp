#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

namespace row_hc::prefill {
// Qwen4 HC down/up in attention then FFN order, with separate source
// addresses so the existing dense table does not have to be reordered.
constexpr int elements = 8192 * 256;
struct Tile {
    sycl::half scale[16];
    std::int8_t values[8][16][4];
};
static_assert(sizeof(Tile) == 544);

struct Layer {
    const Tile* matrix[4];
};

template<class Phase = void, bool DownOnly = false, bool UpOnly = false, bool VectorStore = false>
inline void expand(sycl::queue& queue, Layer layer, std::uint16_t* dst) {
    static_assert(!(DownOnly && UpOnly));
    constexpr int matrices = DownOnly || UpOnly ? 2 : 4;
    queue.parallel_for(sycl::range<1>(matrices * elements / 32), [=](sycl::id<1> id) {
        const int g = id[0];
        const int m = (g / (elements / 32)) * (4 / matrices) + int(UpOnly);
        const int block = g % (elements / 32);
        const int stride = (m & 1) ? 8 : 256;
        const int lane = block & 15;
        const int tile = block >> 4;
        const auto& src = layer.matrix[m][tile];
        const float d = float(src.scale[lane]);
        const int row = 16 * (tile / stride) + lane;
        auto* out = dst + m * elements + (row * stride + tile % stride) * 32;
        std::uint16_t values[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            // Finite half scale times signed byte is exact in float.
            // Preserve the sign of zero and round halfway cases to even.
            const float x = float(src.values[i / 4][lane][i % 4]) * d;
            const auto u = sycl::bit_cast<std::uint32_t>(x);
            const std::uint16_t bf = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
            if constexpr (VectorStore) values[i] = bf;
            else out[i] = bf;
        }
        if constexpr (VectorStore) {
            // The PP buffer and each 32-value output block are 64-byte aligned.
#pragma unroll
            for (int j = 0; j < 32; j += 8)
                __builtin_memcpy(__builtin_assume_aligned(out + j,16), values + j,16);
        }
    });
}
}
