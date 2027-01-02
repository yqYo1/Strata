// Capture another graph solely when TG selects this verifier width.
// T1 always stays on the fitted graph, including self commit.
#pragma once
#include "tg_step_meter.hpp"
#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>

namespace row_tg::step_trial {
inline int setting() {
    static const int mode=[] {
        auto p=std::getenv("STRATA_ROW_TG_STEP");
        if(!p) return -1;
        if(*p<'0' || (*p>'4' && *p!='8') || p[1]) throw std::invalid_argument("STRATA_ROW_TG_STEP");
        return int(*p-'0');
    }();
    return mode;
}

// 0 captures the original pair in an independent TG graph. 1 uses
// the entire policy, the remaining modes isolate one selected width.
inline int select(int mode,int width) {
    if(mode<0 || width<2 || (width>4 && width!=8)) return -1;
    if(mode!=1 && mode!=width) return 0;
    return width==8 ? 2 : 6;
}

struct Audit {
    static constexpr int layers=30, row=4096, words=row/32*9, base=64,
                         capacity=8*(row+words);
    std::optional<sycl::queue> owner;
    uint32_t* state=nullptr;
    uint32_t steps=0;

    explicit Audit(sycl::queue& q) {
        auto p=std::getenv("STRATA_ROW_TG_STEP_CHECK");
        if(!p) return;
        if(setting()<=0 || *p!='1' || p[1]) throw std::invalid_argument("TG step audit");
        owner.emplace(q);
        state=sycl::aligned_alloc_device<uint32_t>(64,base+capacity,q);
        if(!state) throw std::bad_alloc();
        try {
            q.memset(state,0,base*4).wait_and_throw();
        } catch(...) {
            sycl::free(state,q);
            throw;
        }
    }
    Audit(const Audit&)=delete;
    Audit& operator=(const Audit&)=delete;
    ~Audit() { if(state) sycl::free(state,*owner); }

    void check(sycl::queue& q,int width,int mode) {
        std::array<uint32_t,layers> counts;
        q.memcpy(counts.data(),state,sizeof(counts)).wait_and_throw();
        ++steps;
        for(int i=0;i<layers;++i) if(counts[i]!=steps) {
            std::fprintf(stderr,"ROWSTEPFAULT %d %d %d %u %u\n",width,mode,i,counts[i],steps);
            throw std::runtime_error("TG step projection or visit mismatch");
        }
        std::fprintf(stderr,"ROWSTEPCHECK %d %d %u\n",width,mode,steps);
    }
};


struct Window;
inline thread_local Window* current = nullptr;

struct Window {
    const int mode, width, mask;
    Audit& audit;
    int calls = 0;
    const void* stream = nullptr;
    const void* storage = nullptr;
    Window(int t, bool decode, Audit& a):mode(setting()),width(t),mask(select(mode,t)),audit(a) {
        if(current || t<1 || t>8) throw std::logic_error("invalid TG step width");
        if(decode && mode>=0 && select(1,t)>=0) current=this;
    }
    Window(const Window&)=delete;
    Window& operator=(const Window&)=delete;
    ~Window() { current=nullptr; }

    void issue(int l, int t, int tb, int te, int channels, int hk, int hv, bool self, bool qf,
               const void* q, const void* x) {
        if(!calls) { stream=q; storage=x; }
        if(l!=calls+calls/3 || t!=width || t<2 || tb!=0 || te!=t || channels!=8192 ||
           hk!=16 || hv!=32 || self || qf || stream!=q || storage!=x || !q || !x)
            throw std::logic_error("TG step schedule");
        ++calls;
    }
    void complete(sycl::queue& q) {
        if(current==this && audit.state && mask>0) audit.check(q,width,mode);
    }
};
} // namespace row_tg::step_trial
