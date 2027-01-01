// Serial Qwen4 verification. Separate dispatch from the read_windows graph,
// even for a request that changes the set of previously captured widths.
#pragma once
#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>

namespace row_tg::projection {
constexpr int ops = 250, columns = 665600;
inline int setting() {
    static const int policy = [] {
        const char *s = std::getenv("STRATA_ROW_TG_DENSE");
        if (!s) return -1;
        if (*s < '0' || *s > '8' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_DENSE");
        return int(*s - '0');
    }();
    return policy;
}
inline int select(int mode, int t) {
    if (t < 2 || t > 4 || mode <= 0) return -1;
    return mode & (1 << (t - 2)) ? 4 : 0;
}

class Compare;
struct Audit {
    std::optional<sycl::queue> copy;
    // 0 keeps the original operator in a separate graph. Mode 8
    // uses the regenerated dynamic operator. Bits 1, 2 and 4
    // specialize T2, T3 and T4 respectively on that same base.
    // Independent serial output reused on the same in-order queue. One
    // count per output stripe makes an omitted comparison visible.
    static constexpr int lanes = 128, words = ops * lanes;
    uint32_t *device = nullptr;
    uint32_t steps = 0;
    float *other() const { return reinterpret_cast<float *>(device + words); }
    explicit Audit(sycl::queue &q) {
        const char *s = std::getenv("STRATA_ROW_TG_DENSE_CHECK");
        if (!s) return;
        if (setting() <= 0 || *s != '1' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_DENSE_CHECK");
        copy.emplace(q);
        device = sycl::malloc_device<uint32_t>(words + 8192 * 4, q);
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
        if (!device || select(mode, width) < 0) return;
        std::array<uint32_t, words> counts;
        copy->memcpy(counts.data(), device, sizeof(counts)).wait_and_throw();
        ++steps;
        for (int i = 0; i < words; ++i) {
            if (counts[i] != steps) {
                std::fprintf(stderr, "ROWDENSEFAULT %d %d %d %d %u %u\n", width, mode,
                             i / lanes, i % lanes, counts[i], steps);
                throw std::runtime_error("TG dense output or visit mismatch");
            }
        }
        std::fprintf(stderr, "ROWDENSECHECK %d %d %u\n", width, mode, steps);
    }
};

struct Window;
inline thread_local Window *current = nullptr;

struct Window {
    const int mode, width, mask;
    Audit &audit;
    int layer = 0, calls = 0, made = 0, total = 0, issued = 0;
    bool armed = false, valid = true;
    const void *input = nullptr;
    void *stream = nullptr;
    Window(int t, bool decode, Audit &a) : mode(setting()), width(t), mask(select(mode, t)), audit(a) {
        if (current) throw std::logic_error("nested serial TG");
        if (decode && t >= 2 && t <= 4 && mode >= 0)
            current = this;
    }
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;
    ~Window() { current = nullptr; }

    void begin(int l, int n, int tb, int grp, void *q) {
        valid &= !armed && layer == l && width == n && !tb && !grp;
        stream = q;
        input = nullptr;
        calls = 0;
        armed = true;
    }
    void finish() {
        valid &= armed && calls == (layer % 4 == 3 ? 7 : 6);
        armed = false;
        ++layer;
    }
    // Called only after the live cache has resolved the SoA tile. Check
    // issuance order as well as K, N and the shared activation pointers.
    int admit(int t, int k, int n, const void *x, void *q) {
        const bool attn = layer % 4 == 3;
        const int role = calls++;
        int in = 2048, out = 512;
        const int part = role - (attn ? 3 : 2);
        bool reuse = false;
        if (part < 0) {
            reuse = role != 0;
            if (attn) out = role == 2 ? 8192 : 512;
            else out = role == 0 ? 8192 : 4096;
        } else if (!part) {
            in = 4096;
            out = 2048;
        } else if (part < 3) {
            reuse = part == 2;
        } else {
            in = 512;
            out = 2048;
        }
        valid &= armed && issued < ops && t == width && stream == q && part <= 3 &&
                 k == in && n == out && x && (!reuse || input == x);
        if (!valid) throw std::runtime_error("TG dense layer contract");
        total += n;
        input = x;
        made += mask >= 0;
        return issued++;
    }
    bool covered(int t) const {
        return valid && !armed && layer == 40 && issued == ops && total == columns &&
               t == width && made == (mask >= 0 ? ops : 0);
    }
    void complete() {
        if (current == this && audit.device) audit.check(width, mode);
    }
};
} // namespace row_tg::projection
