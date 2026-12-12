// Compare the retained Unbound one-token AVX2 row kernels outside the pool.
#include "strata/quant/dot.hpp"
#include "strata/quant/act.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    using namespace strata::quant;
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    std::mt19937 rng(5600);
    for (int n : {2048,512}) for (int type : {12,8,14}) {
        if (type == 14 && n == 2048) continue;
        const auto* one = dot_kernel(Type(type),Arith::Avx2);
        const auto* four = dot_x4_kernel(Type(type),Arith::Avx2);
        if (!one || !four || one->act != four->act) return 2;
        const auto* act = act_kernel(one->act,Arith::Avx2);
        if (!act) return 3;
        const size_t stride = row_bytes(type,n);
        const size_t rows = 4 * ((64u << 20) / (4*stride));
        std::vector<uint8_t> weights(rows*stride), a(row_bytes(int(one->act),n));
        std::vector<float> x(n), y(rows), ref(rows);
        for (float& v:x) v = (int(rng()%1024)-512)/512.f;
        act->fn(x.data(),a.data(),n);
        for (auto& v:weights) v = uint8_t(rng());
        const int bytes = type==12 ? 144 : type==14 ? 210 : 34;
        for (size_t b=0; b<weights.size(); b+=bytes) {
            const uint16_t d = 0x2000 + rng()%1024;
            std::memcpy(weights.data()+b+(type==14 ? 208 : 0),&d,2);
            if (type==12) std::memcpy(weights.data()+b+2,&d,2);
        }
        auto run = [&](bool group) {
            if (group) {
                for (size_t r=0;r<rows;r+=4)
                    four->fn(n,y.data()+r,weights.data()+r*stride,stride,a.data());
            } else {
                for (size_t r=0;r<rows;++r)
                    one->fn(n,y.data()+r,weights.data()+r*stride,a.data());
            }
        };
        run(false);
        ref=y;
        if (!std::all_of(ref.begin(),ref.end(),[](float v){return std::isfinite(v);})) return 4;
        run(true);
        if (std::memcmp(y.data(),ref.data(),rows*4)) return 5;
        std::printf("shape %d %d %zu %s %s\n",n,type,rows,one->name,four->name);
        for (int r=0;r<12;++r) for (int j=0;j<2;++j) {
            const int group=(r+j)%2;
            const auto t=Clock::now();
            run(group);
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            if (ms<1. || std::memcmp(y.data(),ref.data(),rows*4)) return 6;
            std::printf("%d %d %d %d %.6f\n",n,type,r,group,ms);
        }
    }
}
