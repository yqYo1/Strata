#pragma once

#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace row_tg::admission {
inline int research_mode() {
    const char *value = std::getenv("STRATA_TG_RAMP");
    if (!value)
        return 0;
    const std::string text(value);
    for (int k : {0, 1, 2, 3})
        if (text == std::to_string(k))
            return k;
    throw std::logic_error("invalid TG cache policy");
}

// These are request-local TG decisions. Use only actual prompt reuse:
// a full reread in a long-lived worker still has a cold input.
struct Policy {
    int promotion;
    bool retain;
};

inline Policy choose(int mode, bool automatic, bool reused) {
    return {(automatic && !reused && (mode & 1)) ? 42 : 0, automatic && reused && (mode & 2) != 0};
}

// The dispatcher only calls this for ordinary groups on automatic,
// low-acceptance TG epochs. Use original ranks, even when a higher
// ranked pair did not pass the margin test.
template <class Changes, class Usage> bool select(Changes &changes, const Usage &usage, int mode) {
    if (mode != 42 || usage.size() != 40 * 256)
        return false;
    std::size_t accepted = 0;
    for (std::size_t rank = 0; rank < changes.size() && accepted < 48; ++rank) {
        const auto candidate = changes[rank];
        const int margin = rank < 16 ? 2 : 4;
        const float hot = usage[256 * candidate.layer + candidate.in];
        const float cold = usage[256 * candidate.victim_layer + candidate.out];
        const float gain = hot - cold;
        if (!(4.f * gain * gain >= float(margin * margin) * (hot + cold)))
            continue;
        changes[accepted++] = candidate;
    }
    changes.resize(accepted);
    return true;
}
} // namespace row_tg::admission
