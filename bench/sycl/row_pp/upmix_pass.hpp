#pragma once

#include "upmix.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>

// Serial Qwen4 layer-major PP only. A Pass lives for one macro window.
// Only service counters run without the optional numerical audit.
namespace row_pp::upmix {
class Pass {
    static constexpr int cols = tokens * width;
    static constexpr int scores = cols * channels;
    static constexpr int injections = tokens * channels;
    static constexpr size_t words = scores + 2 * cols + injections;

    sycl::queue &q;
    const int choice;
    const bool audit;
    float *storage = nullptr;
    int complete = 0, tail = 0, checked = 0;

    static int select(const char *name, int high) {
        const char *p = std::getenv(name);
        if (!p || !*p || p[1] || *p < '0' || *p > '0' + high)
            throw std::logic_error("PP channel control");
        return *p - '0';
    }
    unsigned *flag() const { return reinterpret_cast<unsigned *>(storage + words); }

public:
    Pass(sycl::queue &stream, bool compatible)
        : q(stream), choice(select("STRATA_ROW_PP_MIX", 3)), audit(select("STRATA_ROW_PP_MIX_CHECK", 1)) {
        if (audit && !choice) throw std::logic_error("missing PP channel candidate");
        if (choice && (!compatible || !q.is_in_order() || std::getenv("STRATA_ROW_TRACE_CHUNKS")))
            throw std::logic_error("unsupported PP channel path");
        if (audit) {
            storage = static_cast<float *>(sycl::malloc_device((words + 1) * sizeof(float), q));
            if (!storage) throw std::bad_alloc();
        }
    }
    Pass(const Pass &) = delete;
    ~Pass() {
        if (storage) {
            q.wait();
            sycl::free(storage, q);
        }
    }

    // A zero return takes the original projection, injection and mix.
    int mode(int rows) {
        if (rows < 1 || rows > tokens) throw std::logic_error("PP channel height");
        if (rows == tokens) {
            ++complete;
            return choice;
        }
        ++tail;
        return 0;
    }
    bool checking() const { return audit; }

    // In an audit run the old sequence has just written the real outputs.
    // Preserve them, then force the new sequence to initialize every word.
    void save(const Chunk &p, float *inj) {
        if (!audit) throw std::logic_error("unexpected PP reference");
        q.memcpy(storage, p.gates, scores * 4);
        q.memcpy(storage + scores, p.mixed, cols * 4);
        q.memcpy(storage + scores + cols, p.bf, cols * 2);
        q.memcpy(reinterpret_cast<uint16_t *>(storage + scores + cols) + cols, p.fp, cols * 2);
        q.memcpy(storage + scores + 2 * cols, inj, injections * 4);
        q.memset(p.gates, 255, scores * 4);
        q.memset(p.mixed, 255, cols * 4);
        q.memset(p.bf, 255, cols * 2);
        q.memset(p.fp, 255, cols * 2);
        q.memset(inj, 255, injections * 4);
        q.memset(flag(), 255, sizeof(unsigned));
    }
    void compare(Chunk p, const float *inj, int l, int c, int half) {
        if (!audit) return;
        const float *ref = storage;
        const auto *bf = reinterpret_cast<const uint16_t *>(ref + scores + cols);
        const auto *fp = bf + cols;
        auto *bad = flag();
        const bool fused = choice == 3;
        q.parallel_for(sycl::range<1>(scores), [=](sycl::id<1> it) {
            const unsigned i = it[0];
            auto bits = [](float v) { return sycl::bit_cast<unsigned>(v); };
            auto same = [=](float a, float b) { return sycl::isfinite(a) && bits(a) == bits(b); };
            unsigned key = ~0u;
            if (!sycl::isfinite(ref[i]) || bits(p.gates[i]) != (fused ? ~0u : bits(ref[i])))
                key = i;
            else if (i < injections && !same(inj[i], ref[scores + 2 * cols + i]))
                key = scores + i;
            else if (i < cols) {
                const unsigned start = scores + injections;
                if (!same(p.mixed[i], ref[scores + i])) key = start + i;
                else if (p.bf[i] != bf[i] || (bf[i] & 0x7f80) == 0x7f80) key = start + cols + i;
                else if (p.fp[i] != fp[i] || (fp[i] & 0x7c00) == 0x7c00) key = start + 2 * cols + i;
            }
            if (key != ~0u) {
                using Min = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed,
                    sycl::memory_scope::device, sycl::access::address_space::global_space>;
                Min(*bad).fetch_min(key);
            }
        });
        unsigned first = ~0u;
        q.memcpy(&first, bad, sizeof(first)).wait_and_throw();
        if (first != ~0u) {
            std::fprintf(stderr, "ROWMIXDIFF %d %d %d %d %u\n", choice, l, c, half, first);
            throw std::runtime_error("PP channel reference");
        }
        ++checked;
    }
    void finish(int64_t pos, int64_t n) const {
        if (complete != 80 * (n / tokens) || tail != 80 * int(n % tokens != 0) ||
            checked != (audit ? complete : 0))
            throw std::logic_error("PP channel coverage");
        std::fprintf(stderr, "ROWMIX %d %d %lld %lld %d %d %d\n",
                     choice, int(audit), (long long)pos, (long long)n, complete, tail, checked);
    }
};
} // namespace row_pp::upmix
