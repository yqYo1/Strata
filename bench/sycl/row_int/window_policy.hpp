#pragma once
#include <cstdio>
#include <cstdlib>

namespace row_engine {
// Decode only. Use accepted drafts per verification as well as acceptance
// fraction so that short, accurate drafts do not imply high reuse.
struct WindowPolicy {
    // Per request, count proposals and accepted prefixes in the last
    // sixteen completed noninitial verification windows.
    struct DraftHistory {
        struct Sample { int accepted, offered; };
        Sample recent[16]{};
        int size=0, hits=0, offers=0, index=0;
        int levels[3]{};
        const bool enabled = std::getenv("STRATA_ROW_ADAPT_CONF") != nullptr;
        const bool audit = std::getenv("STRATA_ROW_CHECK_CONF") != nullptr;

        int threshold() const {
            if (!enabled || size<16 || !offers) return 4;
            if (4*hits>=3*offers) return 3;
            if (20*hits<11*offers) return 5;
            return 4;
        }

        void observe(int accepted, int offered, const float* scores) {
            if (accepted<0 || accepted>offered || offered>7) std::abort();
            const int level=threshold();
            ++levels[level-3];
            if (audit) {
                std::fprintf(stderr,"ROWCONF %d %d %d",level,accepted,offered);
                for (int j=0; j<7; ++j) std::fprintf(stderr," %a",double(scores[j]));
                std::fprintf(stderr,"\n");
            }
            auto& old=recent[index];
            hits+=accepted-old.accepted;
            offers+=offered-old.offered;
            old={accepted,offered};
            index=(index+1)%16;
            if (size<16) ++size;
        }
    } history;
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
        if (history.enabled || history.audit)
            std::fprintf(stderr,"ROWLEVELS %d %d %d\n",history.levels[0],history.levels[1],history.levels[2]);
        if (keep_first) std::fprintf(stderr,"ROWKEEP %d %d\n",extended,extra_hits);
        if (setting) std::fprintf(stderr,"ROWPOLICY %s %d %d %d %d %d\n",
                                  setting,windows,accepted,offered,wide,batches);
    }
};
}
