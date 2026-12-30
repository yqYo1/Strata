#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace row_tg::pool_test {
// Owned by the serial generation. The prefix verifier has no view.
struct Policy {
    int mask;
    bool audit;
    std::uint64_t windows=0, calls=0, jobs=0, entries=0, paired=0, extra=0;
    std::uint64_t tail[4]={};
    inline static thread_local Policy* current=nullptr;

    Policy():mask(-1),audit(std::getenv("STRATA_ROW_POOL_CHECK")!=nullptr) {
        const char* v=std::getenv("STRATA_ROW_TG_POOL");
        if(current || !v || *v<'0' || *v>'3' || v[1]) throw std::logic_error("TG policy");
        mask=*v-'0';
    }

    void finish() const {
        if(current) throw std::logic_error("TG policy scope");
        std::fprintf(stderr,
            "ROWTGPOOL %d %d %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
            mask, int(audit), (unsigned long long)windows, (unsigned long long)calls,
            (unsigned long long)jobs, (unsigned long long)entries, (unsigned long long)paired,
            (unsigned long long)extra, (unsigned long long)tail[1],
            (unsigned long long)tail[2], (unsigned long long)tail[3]);
    }
};

struct Window {
    explicit Window(Policy& p) {
        if(Policy::current) throw std::logic_error("nested TG dispatch");
        ++p.windows;
        Policy::current=&p;
    }
    Window(const Window&)=delete;
    ~Window() { Policy::current=nullptr; }
};
}
