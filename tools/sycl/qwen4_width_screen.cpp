// Independent finite synthetic rows for the Unbound CPU pool schedule screen.
#include "strata/kernels/cpu/pool.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>


using namespace strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

struct Layer {
    NativeFmt fmt;
    std::vector<uint8_t> weights, acts;
    std::vector<ExpertJobMulti> jobs;
    std::vector<float> result, expected;

    void init(int index, int count, std::mt19937& rng) {
        std::string err;
        const bool q8 = index < 10 || index == 39;
        if (!native_fmt(q8 ? 8 : 12, 14, 2048, 512, fmt, err)) throw std::runtime_error(err);
        if (fmt.bytes != (q8 ? 754u : 498u)*4096) throw std::runtime_error("format");
        weights.resize(count*fmt.bytes);
        jobs.resize(count);
        acts.resize(8*kNativeActBytes);
        result.resize(count*8*2048);
        for (int t=0; t<8; ++t) {
            float x[2048];
            for (auto& v:x) v = (int(rng()%1024)-512)/512.f;
            native_quant_act(fmt,x,acts.data()+t*kNativeActBytes);
        }
        for (int e=0; e<count; ++e) {
            auto* b = weights.data()+e*fmt.bytes;
            for (size_t i=0; i<fmt.bytes; ++i) b[i]=uint8_t(rng());
            auto scale = [&](size_t at) {
                const uint16_t h = 0x1000 + rng()%1024;
                std::memcpy(b+at,&h,2);
            };
            for (size_t i=0; i<fmt.down_off; i+=q8 ? 34 : 144) {
                scale(i);
                if (!q8) scale(i+2);
            }
            for (size_t i=fmt.down_off; i<fmt.bytes; i+=210) scale(i+208);
            auto& job=jobs[e];
            job.blob=b;
            job.nt = count==7 ? 1 + ((e+index)%7<2) : 1 + (e+index)%8;
            for (int t=0; t<job.nt; ++t) {
                job.nact[t]=acts.data()+t*kNativeActBytes;
                job.out[t]=result.data()+(8*e+t)*2048;
            }
        }
    }
    void run(ExpertPool& pool) {
        pool.run_split_multi_native(fmt,jobs.data(),int(jobs.size()));
    }
};

int main() {
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    std::mt19937 rng(560012);

    std::vector<Layer> layers(40);
    for (int i=0;i<40;++i) layers[i].init(i,7,rng);
    auto measure = [&](std::vector<Layer>& work,ExpertPool& pool,bool reference) {
        for (auto& l:work) std::fill(l.result.begin(),l.result.end(),1234.f);
        auto start=Clock::now();
        for (auto& l:work) l.run(pool);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        for (auto& l:work) {
            if (reference) {
                for (auto& j:l.jobs) for (int t=0;t<j.nt;++t)
                    for (int i=0;i<2048;++i)
                        if (!std::isfinite(j.out[t][i]) || j.out[t][i]==1234.f) throw std::runtime_error("oracle");
                l.expected=l.result;
            } else if (std::memcmp(l.result.data(),l.expected.data(),l.result.size()*sizeof(float)))
                throw std::runtime_error("mismatch");
        }
        return ms;
    };
    std::vector<Layer> edges(6);
    int counts[]={1,2,5,6,8,13};
    for(int i=0;i<6;++i) edges[i].init(3*i,counts[i],rng);
    {
        ExpertPool pool(5,true,true);
        const auto affinity = pin_current_thread(0);
        if (!affinity.valid) return 4;
        measure(edges,pool,true);
        measure(layers,pool,true);
        restore_thread_affinity(affinity);
    }
    constexpr int order[][3] = {{6,4,5},{4,5,6},{5,6,4},{6,5,4},{5,4,6},{4,6,5}};
    for(int r=0;r<12;++r) for(int cores:order[r%6]) {
        ExpertPool pool(cores-1,true,true);
        if (pool.workers()!=cores-1 || !pool.host_works()) return 2;
        const auto affinity = pin_current_thread(0);
        if (!affinity.valid) return 4;
        measure(edges,pool,false);
        measure(layers,pool,false);
        double ms=measure(layers,pool,false);
        restore_thread_affinity(affinity);
        if(ms<5) return 3;
        std::printf("%d %d %.6f\n",r,cores,ms);
    }
}
