#pragma once

#include "strata/kernels/qsa_select.hpp"

#include <sycl/sycl.hpp>
#include <cstdint>
#include <stdexcept>

// Qwen4 prompt selection only. The score producer and the decode selector
// retain the original paths. Each work-group owns one complete query.
namespace strata::kernels::prefill_select {

constexpr int group = 256;
constexpr int lanes = 16;
constexpr int teams = group / lanes;
constexpr int limit = 1536;

inline uint32_t rank_key(float x) {
    const float normalized = x + 0.0f;
    if (sycl::isnan(normalized)) return 0;
    const auto raw = sycl::bit_cast<uint32_t>(normalized);
    return raw >> 31 ? ~raw : raw ^ 0x80000000u;
}

// A monotone coarse bucket only. Clamping can change which rows fit the
// short list, never the order used to decide the winning cells.
constexpr int lower = 0xbd000000u >> 19;
inline int band(uint32_t key) {
    return sycl::clamp(int(key >> 19) - lower, 0, 255);
}

struct Cut {
    int digit;
    int above;
    int through;
};

template<int Mode>
void submit(sycl::queue& q, const float* scores, const int32_t* steps, int queries,
            int stride, int capacity, int32_t* ids, int32_t* packed_counts) {
    static_assert(Mode >= 1 && Mode <= 4);
    static_assert(group == 256 && lanes == 16 && limit * 4 > 2051);
    if (!scores || !steps || !ids || stride < 1 || stride > 262146 ||
        queries < 1 || queries > 256 || capacity != 2051)
        throw std::invalid_argument("invalid Qwen4 prefill selection geometry");
    q.submit([&](sycl::handler& h) {
        constexpr bool can_pack = Mode == 2 || Mode == 3;
        constexpr int hist_size = teams * 256;
        constexpr int counts = hist_size;
        constexpr int cut = counts + teams * 2;
        constexpr int list = cut + 3;
        constexpr int words = list + (can_pack ? limit * 2 : 0);
        static_assert(words * sizeof(uint32_t) <= 32 * 1024);
        sycl::local_accessor<uint32_t, 1> scratch(words, h);
        h.parallel_for(sycl::nd_range<1>(size_t(queries) * group, group),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto wg = it.get_group();
            const auto sg = it.get_sub_group();
            const int t = int(it.get_local_linear_id());
            const int lane = int(sg.get_local_linear_id());
            const int team = int(sg.get_group_linear_id());
            const int row = int(it.get_group(0));
            const int32_t* step = steps + row * kStepCount;
            const int cells = step[kStepNKv], width = step[kStepWidth];
            const float* src = scores + size_t(row) * stride;
            int32_t* dst = ids + size_t(row) * capacity;
            if (cells <= width) {
                for (int i = t; i < cells; i += group) dst[i] = i;
                if (!t && packed_counts) packed_counts[row] = -1;
                return;
            }
            // The spare pooled row has weight zero at exact multiples of
            // four. Only the last actual block can have a partial weight.
            const int blocks = (cells + 3) / 4;
            auto weight = [=](int b) { return sycl::min(4, cells - 4 * b); };
            int length = blocks;
            bool local = false;
            auto index = [&](int i) {
                if constexpr (can_pack) {
                    if (local) return int(scratch[list + limit + i]);
                }
                return i;
            };
            auto key = [&](int i) {
                if constexpr (can_pack) {
                    if (local) return scratch[list + i];
                }
                return rank_key(src[i]);
            };
            // Cell ranks, including a possible last block of 1, 2 or 3
            // cells. The threshold digit is unique because need is positive.
            auto select_digit = [&](uint32_t prefix, uint32_t mask, int shift, int need) {
                for (int i = t; i < hist_size; i += group) scratch[i] = 0;
                sycl::group_barrier(wg);
                using Counter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                    sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
                const int span = (length + group - 1) / group * lanes;
                for (int i = team * span + lane; i < sycl::min(length, (team + 1) * span); i += lanes) {
                    const auto k = key(i);
                    if ((k & mask) != prefix) continue;
                    const int d = shift == 32 ? band(k) : int((k >> shift) & 255u);
                    Counter(scratch[team * 256 + d]).fetch_add(uint32_t(weight(index(i))));
                }
                sycl::group_barrier(wg);
                const int d = 255 - t;
                int sum = 0;
                for (int j = 0; j < teams; ++j) sum += int(scratch[j * 256 + d]);
                const int end = sycl::inclusive_scan_over_group(wg, sum, sycl::plus<int>());
                if (end - sum < need && need <= end) {
                    scratch[cut] = d;
                    scratch[cut + 1] = end - sum;
                    scratch[cut + 2] = end;
                }
                sycl::group_barrier(wg);
                return Cut{int(scratch[cut]), int(scratch[cut + 1]), int(scratch[cut + 2])};
            };

            int above = 0, shift = 24;
            uint32_t prefix = 0, mask = 0;
            if constexpr (Mode != 1) {
                const Cut coarse = select_digit(0, 0, Mode == 2 ? 24 : 32, width);
                const int count = (coarse.through + 3) / 4;
                if (can_pack && count <= limit) {
                    // Team ranges and the ballot inside each range are
                    // ordered by original block ID, including tied scores.
                    int qualifying = 0;
                    for (int b = coarse.digit + lane; b < 256; b += lanes)
                        qualifying += int(scratch[team * 256 + b]);
                    const int total = sycl::reduce_over_group(sg, qualifying, sycl::plus<int>());
                    if (!lane) scratch[counts + team] = (total + 3) / 4;
                    sycl::group_barrier(wg);
                    int offset = 0;
                    for (int j = 0; j < team; ++j) offset += int(scratch[counts + j]);
                    const int span = (blocks + group - 1) / group * lanes;
                    const int last = sycl::min(blocks, (team + 1) * span);
                    for (int base = team * span; base < last; base += lanes) {
                        const int b = base + lane;
                        const auto k = b < last ? rank_key(src[b]) : 0u;
                        const bool take = b < last && (Mode == 2 ? int(k >> 24) : band(k)) >= coarse.digit;
                        const uint32_t bit = 1u << lane;
                        const auto chosen = sycl::reduce_over_group(sg, take ? bit : 0u, sycl::plus<uint32_t>());
                        if (take) {
                            const int pos = offset + int(sycl::popcount(chosen & (bit - 1)));
                            scratch[list + pos] = k;
                            scratch[list + limit + pos] = b;
                        }
                        offset += int(sycl::popcount(chosen));
                    }
                    sycl::group_barrier(wg);
                    length = count;
                    local = true;
                }
                if constexpr (Mode == 2) {
                    prefix = uint32_t(coarse.digit) << 24;
                    mask = 0xff000000u;
                    above = coarse.above;
                    shift = 16;
                } else if (coarse.digit != 0 && coarse.digit != 255) {
                    prefix = uint32_t(coarse.digit + lower) << 19;
                    mask = 0xfff80000u;
                    above = coarse.above;
                    shift = 11;
                }
                // Clamped buckets may contain unrelated high bits, so
                // they use all four exact radix passes on the safe view.
            }
            if (!t && packed_counts) packed_counts[row] = local ? length : 0;
            for (;;) {
                const Cut next = select_digit(prefix, mask, shift, width - above);
                prefix |= uint32_t(next.digit) << shift;
                mask |= 255u << shift;
                above += next.above;
                if (!shift) break;
                // For a 19-bit suffix the last digit overlaps five bits
                // fixed by the preceding pass. They are identical in this bin.
                shift = sycl::max(0, shift - 8);
            }
            const int ties = width - above;
            const int span = (length + group - 1) / group * lanes;
            const int first = team * span, last = sycl::min(length, first + span);
            int gt = 0, eq = 0;
            for (int i = first + lane; i < last; i += lanes) {
                const int w = weight(index(i));
                const uint32_t k = key(i);
                if (k > prefix) gt += w;
                if (k == prefix) eq += w;
            }
            gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
            eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
            if (!lane) {
                scratch[counts + team] = gt;
                scratch[counts + teams + team] = eq;
            }
            sycl::group_barrier(wg);
            int larger = 0, equal = 0;
            for (int j = 0; j < team; ++j) {
                larger += int(scratch[counts + j]);
                equal += int(scratch[counts + teams + j]);
            }
            for (int base = first; base < last; base += lanes) {
                const int i = base + lane;
                const int b = i < last ? index(i) : 0;
                const int w = i < last ? weight(b) : 0;
                const auto k = w ? key(i) : 0u;
                // At most 64 cells in a subgroup. Pack two independent
                // exclusive offsets into one scan, with no carry.
                const int value = k > prefix ? w : (k == prefix ? w << 8 : 0);
                if (!sycl::any_of_group(sg, value != 0)) continue;
                const int end = sycl::inclusive_scan_over_group(sg, value, sycl::plus<int>());
                const int before = end - value;
                const int prior = equal + (before >> 8);
                const int pos = larger + (before & 255) + sycl::min(prior, ties);
                const int take = (value & 255) + sycl::clamp(ties - prior, 0, value >> 8);
                for (int j = 0; j < take; ++j) dst[pos + j] = 4 * b + j;
                const int sum = sycl::group_broadcast(sg, end, uint32_t(lanes - 1));
                larger += sum & 255;
                equal += sum >> 8;
            }
        });
    });
}

}  // namespace strata::kernels::prefill_select
