#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace row_pp::upmix {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using BF = sycl::ext::oneapi::bfloat16;
using SG = sycl::sub_group;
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

template <class U>
inline auto global_ptr(U *p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(p);
}

// One subgroup owns all four channel scores for a rectangle of
// (token, hidden column) pairs. Separate address ranges per subgroup.
// The control writes the original T by 8192 matrix to global memory.
template <int rows, bool fused>
void project(sycl::queue &q, Chunk p) {
    static_assert(rows == 8 || rows == 16 || rows == 32);
    constexpr int strips = rows / 8, lanes = 16, teams = 4;
    constexpr int area = rows * channels * lanes;
    constexpr int groups = tokens / rows / teams * (width / lanes);
    static_assert(tokens % (rows * teams) == 0 && width % lanes == 0);
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> tile(sycl::range<1>(fused ? teams * area : 1), h);
        h.parallel_for(sycl::nd_range<1>(groups * teams * lanes, teams * lanes),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int team = sg.get_group_linear_id();
            const int group = it.get_group(0);
            const int t0 = ((group % (tokens / rows / teams)) * teams + team) * rows;
            const int d0 = group / (tokens / rows / teams) * lanes;
            auto x = global_ptr(reinterpret_cast<const BF *>(p.low) + t0 * inner);
            auto w = global_ptr(reinterpret_cast<const BF *>(p.up) + d0 * inner);
            jm::joint_matrix<SG, float, jm::use::accumulator, 8, lanes> g[strips][channels];
#pragma unroll
            for (int r = 0; r < strips; ++r)
#pragma unroll
                for (int c = 0; c < channels; ++c)
                    jm::joint_matrix_fill(sg, g[r][c], 0.0f);
            for (int k = 0; k < inner; k += 16) {
                jm::joint_matrix<SG, BF, jm::use::a, 8, 16, jm::layout::row_major> a[strips];
#pragma unroll
                for (int r = 0; r < strips; ++r)
                    jm::joint_matrix_load(sg, a[r], x + r * 8 * inner + k, inner);
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    jm::joint_matrix<SG, BF, jm::use::b, 16, lanes, jm::layout::col_major> b;
                    jm::joint_matrix_load(sg, b, w + c * width * inner + k, inner);
#pragma unroll
                    for (int r = 0; r < strips; ++r)
                        jm::joint_matrix_mad(sg, g[r][c], a[r], b, g[r][c]);
                }
            }
#pragma unroll
            for (int r = 0; r < strips; ++r) {
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    if constexpr (fused) {
                        auto ptr = tile.template get_multi_ptr<sycl::access::decorated::no>()
                                   + team * area + (c * rows + r * 8) * lanes;
                        jm::joint_matrix_store(sg, g[r][c], ptr, lanes, jm::layout::row_major);
                    } else {
                        auto ptr = global_ptr(p.gates + (t0 + r * 8) * dim + c * width + d0);
                        jm::joint_matrix_store(sg, g[r][c], ptr, dim, jm::layout::row_major);
                    }
                }
            }
            if constexpr (fused) {
                sycl::group_barrier(sg);
                const int lane = sg.get_local_linear_id();
                const int d = d0 + lane;
#pragma unroll 4
                for (int r = 0; r < rows; ++r) {
                    const int t = t0 + r;
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        const float gate = tile[team * area + (c * rows + r) * lanes + lane];
                        const float a = p.residual[t * dim + c * width + d] * p.scales[t * channels + c];
                        const float value = a * p.norm[c * width + d];
                        const float factor = 1.0f / (1.0f + sycl::native::exp(-gate));
                        sum = sycl::fma(value, factor, sum);
                    }
                    const int i = t * width + d;
                    const float s = sum * 0.25f;
                    p.mixed[i] = s;
                    const uint32_t u = sycl::bit_cast<uint32_t>(s);
                    p.bf[i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                    auto half = sycl::vec<float, 1>(s).convert<sycl::half, sycl::rounding_mode::rte>();
                    p.fp[i] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(half[0]));
                }
            }
        });
    });
}
} // namespace row_pp::upmix
