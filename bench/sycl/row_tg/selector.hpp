#pragma once

namespace row_tg::selector {
// Graph recording happens on the caller thread. Keep the selection
// scoped to Verifier::run on the serial generation loop, including
// capture. A PP verifier call never enters this scope.
struct Capture;
inline thread_local Capture* active = nullptr;
struct Capture {
    const int mask;
    int scores = 0, scans = 0;
    int up_layer = -1, up_count = 0;
    int down_layer = -1, down_count = 0;
    Capture* const previous;
    explicit Capture(int mode): mask(mode), previous(active) {
        active=mode>=0 ? this : nullptr;
    }
    ~Capture() { active=previous; }
    Capture(const Capture&)=delete;
    Capture& operator=(const Capture&)=delete;
};

inline bool transposed(bool original) {
    if (!active) return original;
    ++active->scores;
    return active->mask < 4 && (active->mask & 2);
}
inline bool scan(bool original) {
    if (!active) return original;
    ++active->scans;
    return active->mask >= 4 || (active->mask & 1);
}
}
