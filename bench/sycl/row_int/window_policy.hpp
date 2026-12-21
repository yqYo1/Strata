#pragma once
#include <cstdio>
#include <cstdlib>

namespace row_engine {
bool active();
// Decode only. Use accepted drafts per verification as well as acceptance
// fraction so that short, accurate drafts do not imply high reuse.
struct WindowPolicy {
    const char* keep = std::getenv("STRATA_ROW_KEEP_FIRST");
    int extended = 0, extra_hits = 0;
    const char* setting = std::getenv("STRATA_ROW_POLICY");
    const bool trace = std::getenv("STRATA_QWEN4_DECODE_ROUTES") != nullptr;
    int windows = 0, accepted = 0, offered = 0, wide = 0, batches = 0;
    // Request-local history. No token ids, vocabulary or checkpoint metadata.
    struct Sample { int hits, proposals; };
    Sample history[16]{};
    int recent_hits=0, recent_proposals=0;
    bool high=false;
    const bool automatic;
    long long last_hits=0, last_misses=0;
    const bool miss_cap=std::getenv("STRATA_ROW_MISS_CAP") &&
                         std::getenv("STRATA_ROW_MISS_CAP")[0]=='1';
    const bool audit=std::getenv("STRATA_ROW_CHECK_POLICY")!=nullptr;

    explicit WindowPolicy(bool eligible) : automatic(eligible && !setting) {}

    bool keep_first() const {
        return keep ? keep[0]!='0' : automatic && !high;
    }

    float decode_decay(float configured,bool fixed) const {
        return automatic && !fixed && windows>=16 && !high ? 0.98f : configured;
    }

    int update(int hits,int proposals,int interval,int cap,bool fixed_interval,bool fixed_cap,bool ready,
               long long cache_hits=0,long long cache_misses=0) {
        auto& slot=history[windows%16];
        recent_hits+=hits-slot.hits;
        recent_proposals+=proposals-slot.proposals;
        slot={hits,proposals};
        ++windows;
        const int size=windows<16?windows:16;
        high=size>=8 && recent_hits>=4*size && 20*recent_hits>=17*recent_proposals;
        wide+=high;
        if (!fixed_interval && interval>0) interval=high?1:4;
        // Count complete routes since the last scheduled batch, even if
        // that batch found no profitable swaps. CPU counters are request-relative.
        const auto resident=cache_hits-last_hits, missed=cache_misses-last_misses;
        const bool pressure=missed>0 && resident>=0 && 3*missed>=resident;
        const bool widen=miss_cap && pressure && windows>=16 && windows<=128;
        if (!fixed_cap && cap>0) cap=(high || widen)?96:16;
        const int limit=ready && interval>0 && cap>0 && windows%interval==0 ? cap:0;
        if (audit) std::fprintf(stderr,"ROWCACHE %d %lld %lld\n",windows,resident,missed);
        if (limit) { last_hits=cache_hits; last_misses=cache_misses; }
        batches+=limit!=0;
        if (audit) std::fprintf(stderr,"ROWRECENT %d %d %d %d %d %d %d %d\n",
            windows,hits,proposals,int(high),interval,cap,limit,int(keep_first()));
        return limit;
    }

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
        if (automatic) std::fprintf(stderr,"ROWAUTO %d %d %d %d %d\n",
                                    windows,wide,batches,extended,extra_hits);
        if (keep && keep_first()) std::fprintf(stderr,"ROWKEEP %d %d\n",extended,extra_hits);
        if (setting) std::fprintf(stderr,"ROWPOLICY %s %d %d %d %d %d\n",
                                  setting,windows,accepted,offered,wide,batches);
    }
};
}
