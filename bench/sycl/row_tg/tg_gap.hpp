#pragma once
#include "strata/kernels/cpu/pool.hpp"
#include <atomic>
#include <cstdio>
#include <condition_variable>
#include <mutex>
#include <cstdlib>
#include <stdexcept>

// Host-only scope for the post-verification portion of serial decode.
// Callbacks in the host pool do not enter this API.
namespace strata::kernels::cpu::tg_gap {
void begin(ExpertPool&);
unsigned finish(ExpertPool&) noexcept;
constexpr unsigned interrupted=32;

struct Record {
    unsigned rounds=0, gaps=0, arrived=0, lost=0;
    unsigned worker[5]{};

    void add(unsigned mask) noexcept {
        ++gaps;
        if(mask>=interrupted) { ++lost; return; }
        for(int i=0;i<5;++i) {
            const unsigned bit=(mask>>i)&1;
            worker[i]+=bit;
            arrived+=bit;
        }
    }
    bool report(int mode,long long windows) const {
        if(mode<0) return true;
        std::fprintf(stderr,"ROWTGGAP %d %lld %u %u %u %u %u %u %u %u %u\n",
                     mode,windows,rounds,gaps,arrived,lost,worker[0],worker[1],
                     worker[2],worker[3],worker[4]);
        return !lost && rounds==windows && gaps==(mode ? rounds : 0u);
    }
};

class Interval {
    Record& record_;
    ExpertPool* pool_;
public:
    Interval(Record& r,ExpertPool& pool,int mode):record_(r),pool_(mode==1 ? &pool : nullptr) {
        if(pool_) begin(*pool_);
        if(mode>=0) ++record_.rounds;
    }
    Interval(const Interval&)=delete;
    Interval& operator=(const Interval&)=delete;
    void wake() noexcept {
        if(!pool_) return;
        record_.add(finish(*pool_));
        pool_=nullptr;
    }
    ~Interval() { wake(); }
};
}
