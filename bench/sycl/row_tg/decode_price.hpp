#pragma once
#include "strata/spec/qwen4_decode_budget.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace row_engine::decode_price {

// Only the diagnostic arms price one additional verification row.
// They advance by the exact same accepted prefix. The omitted row's
// output can never become the next anchor in either replay.
struct Decision {
    int natural, width, advance;
    constexpr int clamp(int hits) const { return std::min(hits, advance - 1); }
};

constexpr Decision choose(int mode, int offered) {
    const int cap = offered - int(mode >= 2 && offered >= 3);
    return {offered, mode == 3 ? cap : offered, cap};
}

constexpr bool check_widths() {
    for (int w = 1; w <= 8; ++w) {
        auto full = choose(2, w), shorter = choose(3, w), observe = choose(1, w);
        if (full.width != w || observe.width != w || shorter.width != std::min(w, std::max(2, w - 1)))
            return false;
        for (int hits = 0; hits < w; ++hits) {
            const int limit = std::min(hits, shorter.width - 1);
            if (full.clamp(hits) != limit || shorter.clamp(limit) != limit || observe.clamp(hits) != hits)
                return false;
        }
    }
    return true;
}

static_assert(check_widths());

// Brute-force a terminal position, including a matched stop and a stop
// in the prediction immediately following the final matching proposal.
// Output positions after a rejection are not part of the public prefix.
constexpr bool check_prefixes() {
    strata::qwen4_decode::Budget budget;
    if (!budget.configure("3"))
        return false;
    constexpr int64_t eos[2] = {61, 63};
    for (int w = 1; w <= 8; ++w) {
        const Decision full = choose(2, w), short_path = choose(3, w);
        for (int matches = 0; matches < w; ++matches) {
            const int k = std::min(matches, short_path.width - 1);
            for (int stop = -1; stop < w; ++stop) {
                int32_t target[8] = {2, 3, 4, 5, 6, 7, 8, 9};
                if (stop >= 0)
                    target[stop] = int32_t(eos[stop % 2]);
                const auto a = budget.prefix(full.clamp(matches), target, eos, true);
                const auto b = budget.prefix(short_path.clamp(k), target, eos, true);
                const auto c = budget.prefix(matches, target, eos, true);
                const int bonus = stop >= 0 && stop < k ? stop : k;
                const int raw = stop >= 0 && stop < matches ? stop : matches;
                if (a.last != bonus || b.last != bonus || c.last != raw || a.accepted != b.accepted ||
                    a.accepted != bonus + int(bonus < k) || c.accepted != raw + int(raw < matches) ||
                    a.last >= short_path.width || target[a.last] != target[b.last])
                    return false;
                // The only possible difference in emitted length is
                // the single omitted prediction of a fully matched row.
                if (c.last != a.last &&
                    (matches != w - 1 || c.last != a.last + 1 || stop == a.last || w < 3))
                    return false;
            }
        }
    }
    return true;
}
static_assert(check_prefixes());

struct Window {
    int64_t at;
    int natural, width, matched, accepted, committed, eos, forced, hot, limit;
    // One-based first EOS output index. 0 = none, -1 = omitted.
    int full_eos = -1;
    int64_t pending, missed, entries, resident;
    std::array<int64_t, 5> ns;
    double reach_ms, pool_ms, host_ms;
    std::array<float, 7> probs;
    // Compare draft histories, including the omitted row, without retaining IDs.
    uint64_t sequence = 14695981039346656037ull;
    void mix(int32_t value) { sequence = (sequence ^ uint32_t(value)) * 1099511628211ull; }
};

struct Trace {
    using TP = std::chrono::steady_clock::time_point;
    static constexpr size_t max_rows = 8192;
    int mode = 0;
    std::vector<Window> rows;
    bool overflow = false;

    Trace() {
        const char *v = std::getenv("STRATA_ROW_TG_PRICE");
        if (!v)
            return;
        if (*v < '0' || *v > '3' || v[1])
            throw std::runtime_error("invalid width fixture");
        mode = *v - '0';
        if (mode)
            rows.reserve(max_rows);
    }
    bool paired() const { return mode >= 2; }

    template <class Snapshot>
    void note(Window w, const std::array<TP, 6> &t, const Snapshot &a, const Snapshot &b) {
        if (rows.size() >= max_rows) {
            overflow = true;
            return;
        }
        for (size_t i = 0; i < w.ns.size(); ++i)
            w.ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t[i + 1] - t[i]).count();
        w.reach_ms = b.wait - a.wait;
        w.pool_ms = b.pool - a.pool;
        w.host_ms = b.host - a.host;
        w.missed = b.misses - a.misses;
        w.entries = b.entries - a.entries;
        w.resident = b.hits - a.hits;
        rows.push_back(w);
    }

    // Delay formatting and I/O until after TG, the commit drain and the
    // counters. No raw tokens, vocabulary or prompt content are emitted.
    void report() const {
        if (!mode)
            return;
        for (const auto &x : rows) {
            std::fprintf(stderr, "ROWPRICE %lld %d %d %d %d %d %d %d %d %d %lld %lld %lld %lld",
                         (long long)x.at, x.natural, x.width, x.matched, x.accepted, x.committed, x.eos,
                         x.forced, x.hot, x.limit, (long long)x.pending, (long long)x.missed,
                         (long long)x.entries, (long long)x.resident);
            for (auto value : x.ns)
                std::fprintf(stderr, " %lld", (long long)value);
            std::fprintf(stderr, " %.9f %.9f %.9f", x.reach_ms, x.pool_ms, x.host_ms);
            for (float value : x.probs)
                std::fprintf(stderr, " %a", (double)value);
            std::fprintf(stderr, " %016llx %d", (unsigned long long)x.sequence, x.full_eos);
            std::fputc('\n', stderr);
        }
        std::fprintf(stderr, "ROWPRICEEND %d %zu %d\n", mode, rows.size(), int(overflow));
    }
};
} // namespace row_engine::decode_price
