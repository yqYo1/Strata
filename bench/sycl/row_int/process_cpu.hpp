#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <sys/resource.h>

namespace row_trial {

// Serial GEN only. No samples inside a layer, token or verification window.
class ProcessCpu {
    using Clock = std::chrono::steady_clock;
    struct Sample {
        Clock::time_point wall;
        rusage cpu;
    };
    Sample samples_[5];
    unsigned count_ = 0;
    long long read_ns_ = 0;
    const bool enabled_ = std::getenv("STRATA_ROW_PROCESS_CPU") != nullptr;

    static long long us(timeval t) {
        return t.tv_sec * 1000000LL + t.tv_usec;
    }

public:
    void mark() {
        if (!enabled_) return;
        if (count_ >= 5) throw std::logic_error("extra phase boundary");
        Sample& s = samples_[count_++];
        const auto begin = Clock::now();
        if (getrusage(RUSAGE_SELF, &s.cpu) != 0)
            throw std::runtime_error("process CPU unavailable");
        const auto end = Clock::now();
        s.wall = begin + (end - begin) / 2;
        read_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
    }

    void report() const {
        if (!enabled_) return;
        if (count_ != 5) throw std::logic_error("missing phase boundary");
        constexpr const char* phases[] = {"pp", "refill", "gap", "tg"};
        for (unsigned i = 0; i < 4; ++i) {
            const auto& a = samples_[i].cpu;
            const auto& b = samples_[i + 1].cpu;
            const auto wall = samples_[i + 1].wall - samples_[i].wall;
            std::fprintf(stderr, "ROWPROCESS %s %lld %lld %lld %ld %ld\n", phases[i],
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(wall).count()),
                         us(b.ru_utime) - us(a.ru_utime), us(b.ru_stime) - us(a.ru_stime),
                         b.ru_nvcsw - a.ru_nvcsw, b.ru_nivcsw - a.ru_nivcsw);
        }
        std::fprintf(stderr, "ROWPROCESS read_ns %lld\n", read_ns_);
    }
};

} // namespace row_trial
