// Serial TG. Keep each lane's uncached host transaction contiguous with
// its neighbor. The optional second stripe has the same issue geometry.
#pragma once
#include "strata/sycl_doorbell.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <type_traits>

namespace row_tg::join {
template<int width>
inline void contiguous(sycl::queue& q, const float* hits, const float* mapped,
                       const int32_t* rows, const int32_t* count, const float* weights,
                       const float* shared, float* out, int n) {
    static_assert(width == 1 || width == 2 || width == 4);
    constexpr int parallel = 2048 / width;
    constexpr int parts = width == 4 ? 2 : 1;
    using V = std::conditional_t<width == 1, float, sycl::float2>;
    using Bits = std::conditional_t<width == 1, uint32_t, uint64_t>;
    constexpr int pitch = parts * parallel;
    const V* gpu = reinterpret_cast<const V*>(hits);
    const Bits* cpu = reinterpret_cast<const Bits*>(mapped);
    const V* skip = reinterpret_cast<const V*>(shared);
    V* dst = reinterpret_cast<V*>(out);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(n) * parallel, 128), [=](sycl::nd_item<1> it) {
            const int idx = int(it.get_global_id(0));
            const int token = idx / parallel;
            const int lane = int(it.get_local_id(0));
            const int row = lane < *count ? rows[lane] : -1;
            const unsigned bit = row >= 0 && row / 8 == token ? 1u << (row & 7) : 0u;
            const unsigned mask = sycl::reduce_over_group(it.get_group(), bit, sycl::bit_or<unsigned>());
            V sum[parts]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = 8 * token + k;
                const V w(weights[r]);
#pragma unroll
                for (int p = 0; p < parts; ++p) {
                    const int j = r * pitch + p * parallel + (idx % parallel);
                    V v;
                    if (mask & (1u << k)) v = V(0.f) + gpu[j];
                    else v = sycl::bit_cast<V>(strata::sys_load_mapped(cpu + j));
                    if (k == 0) sum[p] = v * w;
                    else sum[p] = sycl::fma(v, w, sum[p]);
                }
            }
#pragma unroll
            for (int p = 0; p < parts; ++p) {
                const int i = token * pitch + p * parallel + idx % parallel;
                dst[i] = sum[p] + skip[i];
            }
        });
    });
}
}  // namespace row_tg::join
