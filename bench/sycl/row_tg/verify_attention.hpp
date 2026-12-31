// One immutable policy per process. The verifier's PP graph never
// inherits the TG specialization, even on a warm cache continuation.
#pragma once
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cstdlib>
#include <stdexcept>

namespace row_tg::attention {
inline int setting() {
    static const int policy = []() {
        const char *s = std::getenv("STRATA_ROW_TG_QSA");
        if (!s) return -1;  // shared, linked worker
        if (*s < '0' || *s > '9' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_QSA");
        return int(*s - '0');
    }();
    return policy;
}

struct Window;
inline thread_local Window *current = nullptr;

struct Window {
    const int mode;
    const int width;
    int count = 0;
    bool valid = true;

    Window(int t, bool decode) : mode(setting()), width(t) {
        if (current) throw std::logic_error("nested TG verification");
        if (decode && t >= 1 && t <= 4 && mode >= 0)
            current = this;
    }
    ~Window() { current = nullptr; }
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    int mask() const {
        if (mode == 0) return -2;  // separate graph, linked worker
        if (mode == 1) return -1;  // regenerated original
        // The combined K+V substitution without scales was inconclusive
        // at T=1. Omit the K intervention across all T=1 comparisons.
        return (mode - 2) & (width == 1 ? 6 : 7);
    }
};

void enqueue(const float *query, const strata::kernels::QsaAttnPools &pools,
             const int32_t *ids, const int32_t *steps, int64_t cap,
             const strata::kernels::QsaShapes &shape, float *scratch,
             float *out, int64_t n, void *stream);
}  // namespace row_tg::attention
