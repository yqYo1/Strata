// Compare the retained Unbound one-token AVX2 row kernels outside the pool.
#include "strata/kernels/cpu/native_expert.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    std::mt19937 rng(5600);
    using namespace strata::kernels::cpu;
    NativeFmt f;
    std::string err;
    if (!native_fmt(8, 14, 2048, 512, f, err)) return 2;
    constexpr int count = 32;
    std::vector<uint8_t> weights(count*f.bytes), a(f.act_bytes);
    std::vector<float> x(2048), y(512*count);
    for (float& v:x) v = (int(rng()%1024)-512)/512.f;
    native_quant_act(f,x.data(),a.data());
    if (f.gu_row!=2176 || f.down_off!=512*2176*2) return 3;
    for (int i=0;i<count;++i) {
        auto blob = weights.data()+i*f.bytes;
        for (size_t b=0;b<f.down_off;b+=34) {
            const uint16_t d = 0x2000 + rng()%1024;
            std::memcpy(blob+b,&d,2);
            for(int j=2;j<34;++j) blob[b+j]=uint8_t(rng());
        }
    }
    const void* act=a.data();
    auto run = [&] {
        for (int i=0;i<count;++i) {
            float* out=y.data()+512*i;
            for(int r=0;r<512;r+=32)
                native_gu_rows(f,weights.data()+i*f.bytes,&act,1,&out,r,r+32);
        }
    };
    run();
    const auto ref=y;
    if (!std::all_of(ref.begin(),ref.end(),[](float v){return std::isfinite(v);})) return 4;
    for(int r=0;r<12;++r) {
        const auto t=Clock::now();
        run();
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
        if(ms<1. || std::memcmp(y.data(),ref.data(),y.size()*sizeof(float))) return 5;
        std::fprintf(stderr,"%.6f ",ms);
    }
    std::fwrite(ref.data(),sizeof(float),ref.size(),stdout);
}
