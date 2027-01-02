// The alternate graph belongs to serial TG only. PP, FILL and the original
// graph keep their original input transform even at the same verifier width.
#pragma once
#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>

namespace row_tg::input_trial {
inline int setting() {
    static const int mode=[] {
        auto p=std::getenv("STRATA_ROW_TG_INPUT");
        if(!p) return -1;
        if(*p<'0' || *p>'3' || p[1]) throw std::invalid_argument("STRATA_ROW_TG_INPUT");
        return int(*p-'0');
    }();
    return mode;
}

inline int select(int mode,int t) {
    if(mode==2) return t==1 || t==3 || t==4 ? 2 : 0;
    return mode==3 && t>6 ? 1 : mode;
}

struct Audit {
    static constexpr int layers=40, row=584, capacity=8*row, base=64;
    std::optional<sycl::queue> owner;
    uint32_t* state=nullptr;
    uint32_t steps=0;

    explicit Audit(sycl::queue& q) {
        auto p=std::getenv("STRATA_ROW_TG_INPUT_CHECK");
        if(!p) return;
        if(setting()<=0 || *p!='1' || p[1]) throw std::invalid_argument("TG input audit");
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
            std::fprintf(stderr,"ROWINPUTFAULT %d %d %d %u %u\n",width,mode,i,counts[i],steps);
            throw std::runtime_error("TG input, guard or visit mismatch");
        }
        std::fprintf(stderr,"ROWINPUTCHECK %d %d %u\n",width,mode,steps);
    }
};

struct Window;
inline thread_local Window* current=nullptr;

struct Window {
    const int mode,width,mask;
    Audit& audit;
    int calls=0;
    const void* stream=nullptr;
    const void* storage=nullptr;
    Window(int n,bool decode,Audit& a):mode(setting()),width(n),mask(select(mode,n)),audit(a) {
        if(current || n<1 || n>8) throw std::logic_error("invalid input window");
        if(decode && mode>=0) current=this;
    }
    Window(const Window&)=delete;
    Window& operator=(const Window&)=delete;
    ~Window() { current=nullptr; }

    void issue(int l,int n,bool staged,const void* q,const void* x) {
        if(!calls) { stream=q; storage=x; }
        if(l!=calls/2 || n!=width || int(staged)!=calls%2 || stream!=q || storage!=x || !x || !q)
            throw std::logic_error("TG input schedule");
        ++calls;
    }
    void complete(sycl::queue& q) {
        if(current==this && audit.state && mask) audit.check(q,width,mode);
    }
};
} // namespace row_tg::input_trial
