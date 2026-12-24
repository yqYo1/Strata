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
    explicit Capture(int mode): mask(mode) {
        if (mode>=0) active=this;
    }
    ~Capture() { active=nullptr; }
    Capture(const Capture&)=delete;
    Capture& operator=(const Capture&)=delete;
};

inline bool transposed(bool original) {
    if (!active) return original;
    ++active->scores;
    return active->mask & 2;
}
inline bool scan(bool original) {
    if (!active) return original;
    ++active->scans;
    return active->mask & 1;
}
}
