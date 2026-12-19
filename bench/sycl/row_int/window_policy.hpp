#pragma once
#include <cstdio>
#include <cstdlib>

namespace row_engine {
// Decode only. Use accepted drafts per verification as well as acceptance
// fraction so that short, accurate drafts do not imply high reuse.
struct WindowPolicy {
    const bool profile_width = std::getenv("STRATA_ROW_WIDTHS") != nullptr;
    struct Width {
        int histogram[8]{};
        double prepare{}, verify{}, commit{}, draft{};
    } widths[8]{};

    void measure(int t, int hits, double prepare, double verify, double commit, double draft) {
        if (t < 1 || t > 8 || hits < 0 || hits >= t) std::abort();
        auto& w = widths[t-1];
        ++w.histogram[hits];
        w.prepare += prepare;
        w.verify += verify;
        w.commit += commit;
        w.draft += draft;
    }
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
        if (profile_width) for (int i = 0; i < 8; ++i) {
            const auto& w = widths[i];
            std::fprintf(stderr,"ROWWIDTH %d %.6f %.6f %.6f %.6f",i+1,
                         w.prepare,w.verify,w.commit,w.draft);
            for (int n : w.histogram) std::fprintf(stderr," %d",n);
            std::fprintf(stderr,"\n");
        }
        if (setting) std::fprintf(stderr,"ROWPOLICY %s %d %d %d %d %d\n",
                                  setting,windows,accepted,offered,wide,batches);
    }
};
}
