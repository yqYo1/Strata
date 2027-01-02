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

namespace row_tg::grid {
constexpr int ops = 250, columns = 665600;
inline int setting() {
    static const int policy = [] {
        const char *s = std::getenv("STRATA_ROW_TG_PAIR");
        if (!s) return -1;
        if (*s < '0' || *s > '5' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_PAIR");
        return int(*s - '0');
    }();
    return policy;
}
inline int select(int mode, int t) {
    // Mode 0 isolates split cost. 1..4 are dynamic and static
    // columns, each with separate or paired shared gate and up.
    // 5 adds QSA K/V only on the selected T4 path.
    if (t < 2 || t > 4 || mode <= 0) return -1;
    if (mode <= 2) return mode == 1 ? 0 : 2;
    if (mode == 3) return 4;
    return mode == 5 && t == 4 ? 7 : 6;
}

class PairCompare;
struct Audit {
    std::optional<sycl::queue> owner;
    static constexpr int lanes = 128, targets = 100, words = targets * lanes;
    static constexpr int edge = 64, length = 4 * 512, stride = length + edge * 2;
    uint32_t *device = nullptr;
    uint32_t steps = 0;
    // Reference and candidate each have two independently guarded
    // outputs. Include inactive rows and both red zones in the check.
    float *image(int i) const {
        return device ? reinterpret_cast<float *>(device + words + i * stride + edge) : nullptr;
    }
    explicit Audit(sycl::queue &q) {
        const char *s = std::getenv("STRATA_ROW_TG_PAIR_CHECK");
        if (!s) return;
        if (setting() <= 0 || *s != '1' || s[1])
            throw std::invalid_argument("STRATA_ROW_TG_PAIR_CHECK");
        owner.emplace(q);
        device = sycl::malloc_device<uint32_t>(words + 4 * stride, q);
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
    ~Audit() { if (device) sycl::free(device, *owner); }
    void check(sycl::queue &q, int width, int mode) {
        if (!device || select(mode, width) < 0) return;
        std::array<uint32_t, words> counts;
        q.memcpy(counts.data(), device, sizeof(counts)).wait_and_throw();
        ++steps;
        for (int i = 0; i < words; ++i) {
            if (counts[i] != steps) {
                std::fprintf(stderr, "ROWPAIRFAULT %d %d %d %d %u %u\n", width, mode,
                             i / lanes, i % lanes, counts[i], steps);
                throw std::runtime_error("TG pair output, guard or visit mismatch");
            }
        }
        std::fprintf(stderr, "ROWPAIRCHECK %d %d %u\n", width, mode, steps);
    }
};

struct Window;
inline thread_local Window *current = nullptr;

struct Window {
    const int mode, width, mask;
    Audit &audit;
    int layer = 0, calls = 0, made = 0, total = 0, issued = 0;
    int pairs = 0, kind = 0;
    const void *pending = nullptr;
    float *first_y = nullptr;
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
        valid &= armed && !pending && calls == (layer % 4 == 3 ? 7 : 6);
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
        ++issued;
        kind = 0;
        if (mask < 0 || n != 512) return -1;
        if (made >= Audit::targets) throw std::logic_error("TG grid count");
        const int bit = part < 0 ? 1 : 2;
        const bool second = part < 0 ? role == 1 : part == 2;
        if (mask & bit) kind = second ? 2 : 1;
        if ((kind == 2) != bool(pending) || (made & 1) != int(second))
            throw std::logic_error("TG grid order");
        return made++;
    }
    bool covered(int t) const {
        return valid && !armed && layer == 40 && issued == ops && total == columns &&
               !pending && t == width && made == (mask >= 0 ? Audit::targets : 0) &&
               pairs == (mask < 0 ? 0 : 40 * bool(mask & 2) + 10 * bool(mask & 1));
    }
    void complete(sycl::queue &q) {
        if (current == this && audit.device) audit.check(q, width, mode);
    }
};
} // namespace row_tg::grid
