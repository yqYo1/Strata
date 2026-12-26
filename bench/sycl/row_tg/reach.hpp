#pragma once
#include <chrono>
#include <cstdio>
#include <ctime>

namespace row_tg::reach {
struct Cell {
    long long count{}, wall{}, cpu{}, host{}, slow{}, worst{};
};

struct Report {
    Cell layers[8][40]{};
    int errors{};
    void print() const {
        for (int t=0;t<8;++t) for (int l=0;l<40;++l) {
            const auto& c=layers[t][l];
            if (c.count)
                std::fprintf(stderr,"ROWREACH %d %d %lld %lld %lld %lld %lld %lld\n",
                    t+1,l,c.count,c.wall,c.cpu,c.host,c.slow,c.worst);
        }
        std::fprintf(stderr,"ROWREACH_END %d\n",errors);
    }
};

// Only the calling thread servicing the serial decode graph observes
// this pointer. The verifier is also used by PP outside this scope.
inline thread_local Report* current = nullptr;
struct Window {
    explicit Window(Report* value) { current=value; }
    ~Window() { current=nullptr; }
};

inline long long cpu_ns() {
    timespec value{};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID,&value)) {
        ++current->errors;
        return 0;
    }
    return value.tv_sec*1000000000LL+value.tv_nsec;
}

template<class Duration>
inline void record(int width,int layer,int groups,Duration wait,long long cpu,double host_ms) {
    if (width<1 || width>8 || layer<0 || layer>=40 || groups!=1 || cpu<0 || host_ms<0) {
        ++current->errors;
        return;
    }
    auto& c=current->layers[width-1][layer];
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(wait).count();
    ++c.count;
    c.wall+=ns;
    c.cpu+=cpu;
    c.host+=static_cast<long long>(host_ms*1e6+0.5);
    c.slow+=ns>=2000000;
    if (ns>c.worst) c.worst=ns;
}
}
