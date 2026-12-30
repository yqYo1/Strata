#pragma once

#include <cmath>
#include <cstdint>
#include <sycl/sycl.hpp>

// Serial DFlash2 decode only. Each subgroup keeps at most 16 winners.
// Discarding anything lower is safe even on ties: 16 entries in this
// subgroup already precede it in the same total order as the next merge.
namespace row_tg::top16 {

inline std::uint32_t ordered(float v) {
    const auto u = sycl::bit_cast<std::uint32_t>(v);
    const auto mag = u & 0x7fffffffU;
    if (mag > 0x7f800000U || u == 0xff800000U)
        return 0; // NaN never wins. Negative infinity is the empty marker.
    if (!mag) return 0x80000000U;
    return u ^ (u >> 31 ? 0xffffffffU : 0x80000000U);
}

struct Item {
    std::uint32_t key;
    int index;
};

template<int N>
inline Item pick(sycl::sub_group sg, Item (&a)[N]) {
    std::uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) best = sycl::max(best, a[i].key);
    best = sycl::reduce_over_group(sg, best, sycl::maximum<std::uint32_t>());
    int id = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (a[i].key == best) id = sycl::min(id, a[i].index);
    id = sycl::reduce_over_group(sg, id, sycl::minimum<int>());
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (a[i].index == id) a[i].key = 0;
    return {best, best ? id : -1};
}

// The two stages use the original scratch layout. Only stage 2 sees
// the optional index map. The tie break always uses the unremapped ID.
template<bool final>
inline void stage(sycl::queue& q, const float* logits, int n, int rows, const int* map,
                  float* cval, int* cidx, float* val, int* tok) {
    constexpr int blocks = final ? 1 : 64;
    constexpr int each = final ? 4 : 16;
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<Item, 1> retained(128, hd);
        hd.parallel_for(sycl::nd_range<1>(std::size_t(rows) * blocks * 256, 256),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const int group = int(it.get_group(0));
            const int row = group / blocks;
            const int tid = int(it.get_local_id(0));
            const int lane = int(sg.get_local_linear_id());
            const int warp = int(sg.get_group_linear_id());
            const int len = (n + 63) / 64;
            const int base = (group % blocks) * len;
            const float* src = logits + row * n;
            Item a[each];
#pragma unroll
            for (int j = 0; j < each; ++j) {
                const int slot = tid + 256 * j;
                if constexpr (final) {
                    const int k = row * 1024 + slot;
                    const int id = cidx[k];
                    a[j] = {id < 0 ? 0U : ordered(cval[k]), id};
                } else {
                    const int id = base + slot;
                    a[j] = {slot < len && id < n ? ordered(src[id]) : 0U, id};
                }
            }
            for (int j = 0; j < 16; ++j) {
                const auto winner = pick(sg, a);
                if (!lane) retained[8 * j + warp] = winner;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (warp) return;

            Item b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = retained[lane + i * 32];
            int index = -1;
            for (int k = 0; k < 16; ++k) {
                const auto winner = pick(sg, b);
                if (lane == k) index = winner.index;
            }
            if (lane < 16) {
                const int out = group * 16 + lane;
                // Reload the exact bits, including the sign of a selected zero.
                const float v = index < 0 ? -INFINITY : src[index];
                if constexpr (final) {
                    val[out] = v;
                    tok[out] = index < 0 ? 0 : (map ? map[index] : index);
                } else {
                    cval[out] = v;
                    cidx[out] = index;
                }
            }
        });
    });
}
} // namespace row_tg::top16
