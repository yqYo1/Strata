// Serial Qwen4 decode only. No graph or state in the PP path is replaced.
#pragma once

#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>

namespace row_tg::gr {
inline int setting() {
    static const int mode = [] {
        const char *s = std::getenv("STRATA_ROW_TG_GR");
        if (!s) return -1;
        if (*s < '0' || *s > '3' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_GR");
        return int(*s - '0');
    }();
    return mode;
}

constexpr int layers = 40, lanes = 128, row_bytes = 2048 / 32 * 36;
class Compare;

// Captured pointers remain valid until after the verifier and all its graphs
// have been destroyed. No allocation, copy or device comparison in timed runs.
struct Audit {
    static constexpr int words = 2 * layers * lanes;
    std::optional<sycl::queue> copy;
    uint32_t *device = nullptr;
    uint32_t steps = 0;

    explicit Audit(sycl::queue &q) {
        const char *s = std::getenv("STRATA_ROW_TG_GR_CHECK");
        if (!s) return;
        if (setting() <= 0 || s[0] != '1' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_GR_CHECK");
        copy.emplace(q);
        device = sycl::malloc_device<uint32_t>(words, q);
        if (!device) throw std::bad_alloc();
        try {
            q.memset(device, 0, words * sizeof(*device)).wait_and_throw();
        } catch (...) {
            sycl::free(device, q);
            throw;
        }
    }
    Audit(const Audit &) = delete;
    Audit &operator=(const Audit &) = delete;
    ~Audit() { if (device) sycl::free(device, *copy); }

    void check(int width, int mode) {
        if (!device) return;
        // Verifier::run already waited for the window on the compute queue.
        std::array<uint32_t, words> counts;
        copy->memcpy(counts.data(), device, sizeof(counts)).wait_and_throw();
        ++steps;
        for (int i = 0; i < words; ++i) {
            const int half = (i / lanes) & 1;
            const uint32_t expected = mode & (1 << half) ? steps : 0;
            if (counts[i] != expected) {
                std::fprintf(stderr, "ROWGRFAULT %d %d %d %d %d %u %u\n",
                             width, mode, i / (2 * lanes), half, i % lanes, counts[i], expected);
                throw std::runtime_error("Q8_1 bytes or graph coverage");
            }
        }
        std::fprintf(stderr, "ROWGRCHECK %d %d %u\n", width, mode, steps);
    }
};

struct Window;
inline thread_local Window *current = nullptr;

struct Window {
    const int mode, width;
    Audit &audit;
    int made[2]{}, used[2]{};
    bool valid = true;
    bool armed = false;
    bool submitted = false;

    Window(int t, bool decode, Audit &a) : mode(setting()), width(t), audit(a) {
        if (current) throw std::logic_error("nested TG verification");
        if (decode && t >= 1 && t <= 4 && mode >= 0) current = this;
    }
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;
    ~Window() { current = nullptr; }
    bool wants(int half) const { return mode & (1 << half); }
    bool covered(int t) const {
        if (!valid || armed || width != t) return false;
        for (int h = 0; h < 2; ++h) {
            const int required = wants(h) ? layers : 0;
            if (made[h] != required || used[h] != required) return false;
        }
        return true;
    }
    void complete() {
        if (current == this && audit.device) audit.check(width, mode);
    }
};
}  // namespace row_tg::gr
