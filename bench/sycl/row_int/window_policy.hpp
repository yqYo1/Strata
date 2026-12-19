#pragma once
#include <cstdio>
#include <cstdlib>

namespace row_engine {
// Decode only. Use accepted drafts per verification as well as acceptance
// fraction so that short, accurate drafts do not imply high reuse.
struct WindowPolicy {
    const char* cost = std::getenv("STRATA_ROW_DRAFT_COST");
    const bool cost_trace = std::getenv("STRATA_ROW_COST_TRACE") != nullptr;
    int decisions = 0, longer = 0, shorter = 0;

    int choose(int base, const float* probabilities) {
        if (*cost < '0' || *cost > '2' || cost[1]) std::abort();
        ++decisions;
        if (*cost == '0' || base == 1) return base;
        // Summary, queue 3. Only compare windows with a draft.
        constexpr double verify_ms[] = {22.69,27.15,31.15,36.50,41.83,45.28,51.27};
        double expected = 1, prefix = 1, best = 0;
        int selected = 2;
        for (int i=0; i<7; ++i) {
            const double p = probabilities[i];
            if (!(p >= 0 && p <= 1)) std::abort();
            prefix *= p;
            expected += prefix;
            const double ms = verify_ms[i] + 5.20;
            const double score = *cost == '1' ? expected/ms : expected - 0.0758*ms;
            if (!i || score > best) { best = score; selected = i+2; }
        }
        longer += selected > base;
        shorter += selected < base;
        return selected;
    }
    const bool keep_first = std::getenv("STRATA_ROW_KEEP_FIRST") != nullptr;
    int extended = 0, extra_hits = 0;
    const char* setting = std::getenv("STRATA_ROW_POLICY");
    const bool trace = std::getenv("STRATA_QWEN4_DECODE_ROUTES") != nullptr;
    int windows = 0, accepted = 0, offered = 0, wide = 0, batches = 0;

    int decide(int hits, int proposals, bool eligible) {
        if (!setting || setting[0] < '1' || setting[0] > '3' || setting[1] ||
            !eligible || hits < 0 || hits > proposals || proposals > 7)
            std::abort();
        const int mask = setting[0] - '0';
        ++windows;
        accepted += hits;
        offered += proposals;
        const bool high = windows >= 8 && accepted >= 4 * windows && 20 * accepted >= 17 * offered;
        wide += high;
        const int interval = high && (mask & 1) ? 1 : 4;
        const int limit = windows % interval ? 0 : high && (mask & 2) ? 96 : 16;
        batches += limit != 0;
        if (trace) std::fprintf(stderr,"ROWSTEP %d %d %d %d\n",windows,hits,proposals,limit);
        return limit;
    }

    void report() const {
        if (cost) std::fprintf(stderr,"ROWCHOICE %s %d %d %d\n",cost,decisions,longer,shorter);
        if (keep_first) std::fprintf(stderr,"ROWKEEP %d %d\n",extended,extra_hits);
        if (setting) std::fprintf(stderr,"ROWPOLICY %s %d %d %d %d %d\n",
                                  setting,windows,accepted,offered,wide,batches);
    }
};
}
