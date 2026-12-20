// Host regression for the serial DFlash2 policy. Run with an empty environment.
#include <initializer_list>
#include "window_policy.hpp"
#include "decode_pair_score.hpp"

using row_engine::WindowPolicy;

static void check(bool ok) {
    if (!ok) std::abort();
}

// Recompute from the entire prefix, independently of the rolling counters.
static void replay(int interval, int cap, bool fixed_interval, bool fixed_cap) {
    WindowPolicy policy(true);
    check(policy.automatic && policy.keep_first());
    WindowPolicy::Sample samples[112]{};
    int wide = 0, batches = 0, last_high = 15;
    for (int i = 0; i < 112; ++i) {
        auto& sample = samples[i];
        switch (i / 16) {
        case 0: case 2: case 6: sample = {7, 7}; break;
        case 1: sample = {0, 7}; break;
        case 3: sample = {1, 1}; break; // Perfect rate with little progress.
        case 4: sample = {0, 0}; break;
        case 5: sample = {i % 4 == 0 ? 5 : 4, 5}; break; // Exactly 85%.
        }
        const int n = i + 1;
        const int size = n < 16 ? n : 16;
        int accepted = 0, offered = 0;
        for (int j = n - size; j < n; ++j) {
            accepted += samples[j].hits;
            offered += samples[j].proposals;
        }
        const bool high = n >= 8 && accepted >= 4 * size && accepted * 100 >= offered * 85;
        if (high && n>=16) last_high=n;
        const int every = fixed_interval ? interval : high ? 1 : 4;
        const int budget = fixed_cap ? cap : high ? 96 : 16;
        const bool ready = n % 5 != 0;
        const int expected = ready && every && n % every == 0 ? budget : 0;
        const int limit = policy.update(sample.hits, sample.proposals, interval, cap,
                                        fixed_interval, fixed_cap, ready);
        check(policy.decode_pair_score()==(n-last_high>=4));
        wide += high;
        batches += expected > 0;
        check(limit == expected && policy.windows == n && policy.wide == wide &&
              policy.batches == batches && policy.keep_first() == !high &&
              policy.recent_hits == accepted && policy.recent_proposals == offered);
        check(policy.decode_decay(0.7f,false)==(n>=16 && !high ? 0.98f : 0.7f));
        for(float value:{0.f,0.7f,0.85f,1.f}) check(policy.decode_decay(value,true)==value);
        if (n == 7 || n == 19 || n == 64 || n == 80) check(!policy.high);
        if (n == 8 || n == 18 || n == 46 || n == 96) check(policy.high);
    }
}

int main() {
    using row_engine::DecodePairScore;
    float scores[256]{}, other[256]{};
    const int32_t ids[]={-1,0,63,64,127,128,191,192,255,256,63,255,255,63,63};
    {
        DecodePairScore policy(scores);
        for(bool next:{false,true,true,false,true}) {
            policy.set(next);
            check(DecodePairScore::active(scores)==next && !DecodePairScore::active(other));
        }
        for(int layer=1;layer<=2;++layer) {
            row_engine::decode_score_pairs(scores,ids,sizeof(ids)/sizeof(*ids));
            for(int e=0;e<256;++e) {
                int count=0;
                for(auto id:ids) count+=id==e;
                check(scores[e]==layer*((count+1)/2));
            }
        }
    }
    check(!DecodePairScore::active(scores));
    for (int interval : {4, 3, 0})
        for (int cap : {96, 23, 0})
            replay(interval, cap, interval != 4, cap != 96);
    replay(4, 96, true, true); // Explicit values equal to defaults stay fixed.
    WindowPolicy next(true), disabled(false);
    check(next.windows == 0 && next.keep_first() && !disabled.keep_first());
    check(next.decode_decay(0.7f,false)==0.7f);
    for(int i=1;i<=19;++i) {
        next.update(0,7,4,96,false,false,true);
        check(next.decode_decay(0.7f,false)==(i>=16 ? 0.98f : 0.7f));
        check(next.decode_pair_score()==(i==19));
    }
    for(int i=0;i<16;++i) next.update(7,7,4,96,false,false,true);
    check(next.high && !next.decode_pair_score());
    disabled.low_streak=4;
    check(!disabled.decode_pair_score());
    disabled.windows=16;
    check(disabled.decode_decay(0.7f,false)==0.7f);
}
