// Disjoint host-clock samples around the existing serial TG protocol.
// Only constructed for attribution. No change to a captured graph.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <time.h>

namespace row_tg::step_meter {
using Ns = long long;
struct Pair {
    Ns wall, cpu;
    static Ns read(clockid_t id) {
        timespec v{};
        if(clock_gettime(id,&v)) throw std::runtime_error("TG region clock");
        return Ns(v.tv_sec)*1000000000+v.tv_nsec;
    }
    static Pair now() {
        return {read(CLOCK_MONOTONIC),read(CLOCK_THREAD_CPUTIME_ID)};
    }
    Pair since(Pair a) const {
        if(wall<a.wall || cpu<a.cpu) throw std::logic_error("TG clock order");
        return {wall-a.wall,cpu-a.cpu};
    }
};

struct Bin {
    Ns wall{},cpu{},peak{},long_wall{},long_cpu{};
    unsigned count{},slow{};
    void add(Pair d) {
        wall+=d.wall;
        cpu+=d.cpu;
        ++count;
        if(d.wall>peak) peak=d.wall;
        if(d.wall>=1000000) {
            ++slow;
            long_wall+=d.wall;
            long_cpu+=d.cpu;
        }
    }
};

struct Meter {
    // Verifier entry and capture, staging, launch, then for each
    // layer gap, sequence polling, payload, pool, release, then
    // terminal wait and return. Bin 205 is an independent total.
    static constexpr int total=205;
    Bin bins[8][2][total+1]{};
    Pair first{},last{};
    Bin* series=nullptr;
    int next=0;
    unsigned windows=0;
    Ns cost=0;
    static std::unique_ptr<Meter> create(bool decode) {
        auto p=std::getenv("STRATA_ROW_TG_REGIONS");
        if(!p) return {};
        if(std::strcmp(p,"1")) throw std::invalid_argument("TG region option");
        if(!decode) return {};
        auto m=std::make_unique<Meter>();
        Pair a=Pair::now(),b=a;
        for(int i=0;i<8192;++i) b=Pair::now();
        m->cost=b.since(a).wall;
        return m;
    }
    void begin(int n) {
        if(series || n<1 || n>8) throw std::logic_error("TG meter window");
        series=bins[n-1][bins[n-1][0][total].count!=0];
        next=0;
        first=last=Pair::now();
    }
    void at(int index) {
        Pair now=Pair::now();
        if(!series || index>=total || index!=next++) throw std::logic_error("TG region order");
        series[index].add(now.since(last));
        last=now;
    }
    void end() {
        at(total-1);
        series[total].add(last.since(first));
        series=nullptr;
        ++windows;
    }
    void print() const {
        if(series || !windows || !cost) throw std::logic_error("TG incomplete regions");
        unsigned n=0;
        for(int t=0;t<8;++t) for(int r=0;r<2;++r) {
            const auto& parts=bins[t][r];
            const auto& sum=parts[total];
            if(!sum.count) continue;
            Ns wall=0,cpu=0;
            n+=sum.count;
            for(int i=0;i<=total;++i) {
                const auto& b=parts[i];
                if(b.count!=sum.count) throw std::logic_error("TG region count");
                if(i<total) { wall+=b.wall; cpu+=b.cpu; }
                std::fprintf(stderr,"ROWREG %d %d %d %u %lld %lld %lld %u %lld %lld\n",
                             t+1,r,i,b.count,b.wall,b.cpu,b.peak,b.slow,b.long_wall,b.long_cpu);
            }
            if(sum.wall!=wall || sum.cpu!=cpu) throw std::logic_error("TG region accounting");
        }
        if(n!=windows) throw std::logic_error("TG region extent");
        std::fprintf(stderr,"ROWREGEND %u %lld\n",windows,cost);
    }
};

inline thread_local Meter* active=nullptr;
struct Observe {
    explicit Observe(Meter* meter,int t) {
        if(active) throw std::logic_error("nested serial TG");
        if(meter) meter->begin(t);
        active=meter;
    }
    Observe(const Observe&)=delete;
    Observe& operator=(const Observe&)=delete;
    ~Observe() { active=nullptr; }
    void end() {
        if(active) active->end();
        active=nullptr;
    }
};
} // namespace row_tg::step_meter
