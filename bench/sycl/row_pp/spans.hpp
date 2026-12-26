#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace row_prefill_trial {

// The first and last missing experts bound the useful upload interval.
// Omitting one internal resident run saves its length at the cost of one
// more copy. Keep the largest 18 gaps for a maximum of 19 copies.
struct PrefillSpans {
    static constexpr int limit = 19;
    struct Gap { int first, length; };
    std::array<Gap,127> gaps{};
    int n = 0;
    int extra = 0;

    PrefillSpans(const int* misses, int count) {
        if (count < 0 || count > 256) throw std::logic_error("PP miss count");
        int previous = -1;
        for (int i = 0; i < count; ++i) {
            const int id = misses[i];
            if (id <= previous || id >= 256) throw std::logic_error("PP miss order");
            if (i && id > previous + 1) gaps[n++] = {previous + 1, id - previous - 1};
            previous = id;
        }
        if (n < limit) return;
        std::sort(gaps.begin(), gaps.begin()+n, [](Gap a, Gap b) {
            if (a.length != b.length) return a.length > b.length;
            return a.first < b.first;
        });
        for (int i = limit-1; i < n; ++i) extra += gaps[i].length;
    }

    // Only the temporary PP slab and its index change. Physical resident
    // pointers are neither written through nor returned to the slot pool.
    template<class Batch>
    void pack(Batch& batch, const std::uint8_t* slab, std::size_t stride) const {
        if (!extra) return;
        std::array<bool,256> upload{};
        for (int i = 0; i < batch.count; ++i) upload[batch.misses[i]] = true;
        for (int i = limit-1; i < n; ++i)
            std::fill_n(upload.begin()+gaps[i].first, gaps[i].length, true);
        const int expected = batch.count + extra;
        batch.count = 0;
        for (int e = 0; e < 256; ++e) {
            if (!upload[e]) continue;
            batch.records[e] = slab + stride*batch.count;
            batch.misses[batch.count++] = e;
        }
        if (batch.count != expected) throw std::logic_error("PP packed count");
    }
};

} // namespace row_prefill_trial
