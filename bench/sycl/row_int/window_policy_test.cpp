// Host regression for the serial DFlash2 policy. Run with an empty environment.
#include <initializer_list>
#include "window_policy.hpp"

using row_engine::WindowPolicy;

static void check(bool ok) {
    if (!ok) std::abort();
}

// Recompute from the entire prefix, independently of the rolling counters.
static void replay(int interval, int cap, bool fixed_interval, bool fixed_cap) {
    WindowPolicy policy(true);
    check(policy.automatic && policy.keep_first());
    WindowPolicy::Sample samples[112]{};
    int wide = 0, batches = 0;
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
        const int every = fixed_interval ? interval : high ? 1 : 4;
        const int budget = fixed_cap ? cap : high ? 96 : 16;
        const bool ready = n % 5 != 0;
        const int expected = ready && every && n % every == 0 ? budget : 0;
        const int limit = policy.update(sample.hits, sample.proposals, interval, cap,
                                        fixed_interval, fixed_cap, ready);
        wide += high;
        batches += expected > 0;
        check(limit == expected && policy.windows == n && policy.wide == wide &&
              policy.batches == batches && policy.keep_first() == !high &&
              policy.recent_hits == accepted && policy.recent_proposals == offered);
        if (n == 7 || n == 19 || n == 64 || n == 80) check(!policy.high);
        if (n == 8 || n == 18 || n == 46 || n == 96) check(policy.high);
    }
}

int main() {
    for (int interval : {4, 3, 0})
        for (int cap : {96, 23, 0})
            replay(interval, cap, interval != 4, cap != 96);
    replay(4, 96, true, true); // Explicit values equal to defaults stay fixed.
    WindowPolicy next(true), disabled(false);
    check(next.windows == 0 && next.keep_first() && !disabled.keep_first());
}
