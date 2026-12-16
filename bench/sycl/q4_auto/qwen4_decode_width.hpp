#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace strata::qwen4_decode {

// Per request. Costs include the head which produced these candidates
// and verification of the prefix retained by the confidence rule.
class CandidateCount {
    struct Sample {
        double ms = 0;
        int tokens = 0;
    };
    struct History {
        std::array<Sample, 16> ring{};
        int used = 0;
        int cursor = 0;
        double ms = 0;
        int tokens = 0;
        void add(Sample next) {
            const auto old = ring[cursor];
            ring[cursor] = next;
            cursor = (cursor + 1) % int(ring.size());
            if (used < int(ring.size())) ++used;
            ms += next.ms - old.ms;
            tokens += next.tokens - old.tokens;
        }
    };
    History costs_[2];
    int arm_ = 1;
    int batch_ = 0;
    unsigned age_[2]{};
    int warmup_ = 4;
    int wide_hits_ = 0;

public:
    static constexpr int narrow = 3;
    static constexpr int wide = 7;

    int next() const { return arm_ ? wide : narrow; }

    // Ignore censored tails, terminal steps, and cancelled work at the caller.
    void observe(int proposed, int verified, int committed, double ms) {
        if (proposed != next() || verified < 1 || verified > proposed+1 ||
            committed < 1 || committed > verified || !(ms>0) || !std::isfinite(ms)) return;
        if (warmup_ > 0) { --warmup_; return; }
        costs_[arm_].add({ms,committed});
        age_[arm_] = 0;
        ++age_[1-arm_];
        if (arm_) wide_hits_ += committed > narrow+1;
        if (++batch_ < 8) return;
        batch_ = 0;

        // Avoid a short-window probe on sustained high-yield continuations.
        const bool productive = arm_ && wide_hits_ >= 6;
        wide_hits_ = 0;
        if (productive) return;
        const auto &active = costs_[arm_], &other = costs_[1-arm_];
        if (other.used < 8 || age_[1-arm_] >= 64 ||
            other.ms * active.tokens < active.ms * other.tokens) arm_ = 1-arm_;
    }
};

} // namespace strata::qwen4_decode
