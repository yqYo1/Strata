// Narrow fixture. Only the synchronous single-card path with no staged experts.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Input {
    int32_t id[64], slot[256];
};
struct Output {
    int32_t kind[64], dst[64], tok[64], start[65], groups, entries;
    unsigned long long ptr[64];
};

template<int Mode>
[[gnu::noinline]] void decode_plan(const Input& in, Output& P, int64_t n, int64_t k) {
    auto ids = in.id;
    auto kind = P.kind;
    int64_t distinct[64], first_of[64];
    int nd=0, groups=0, entries=0;
    int16_t first[256], tail[64], next[64];
    if constexpr (Mode & 1) std::fill_n(first,256,-1);
    for (int64_t i=0; i<n; ++i) {
        if constexpr (Mode & 1) {
            const int e=ids[i];
            if (unsigned(e) >= 256) first_of[i]=i;
            else {
                if (first[e]<0) first[e]=int16_t(i);
                first_of[i]=first[e];
            }
        } else {
            // ORIGINAL FIND
        }
        if (first_of[i]==i) distinct[nd++]=i;
        if constexpr (Mode & 2) {
            const int h=first_of[i];
            if (h!=i) next[tail[h]]=int16_t(i);
            tail[h]=int16_t(i);
            next[i]=-1;
        }
    }
    for (int q=0;q<nd;++q) {
        const int64_t i0=distinct[q];
        const int e=ids[i0];
        const int slot=unsigned(e)<256 ? in.slot[e] : -1;
        const int kd=slot<0 ? -1 : 0;
        const auto ptr=0x12340000ull+unsigned(slot)*65536ull;
        if constexpr (Mode & 2) {
            if (kd==0) {
                P.ptr[groups]=ptr;
                P.start[groups]=entries;
            }
            for (int i=int(i0);i>=0;i=next[i]) {
                kind[i]=kd;
                if (kd==0) {
                    P.dst[entries]=i;
                    P.tok[entries]=int(i/k);
                    ++entries;
                }
            }
            if (kd!=0) continue;
        } else {
            // ORIGINAL EMIT
        }
        ++groups;
    }
    P.start[groups]=entries;
    P.groups=groups;
    P.entries=entries;
}

int main() {
    using Clock=std::chrono::steady_clock;
    static_assert(Clock::period::num*1000000 < Clock::period::den);
    using Fn=void(*)(const Input&,Output&,int64_t,int64_t);
    Fn run[]={decode_plan<0>,decode_plan<1>,decode_plan<2>,decode_plan<3>};
    std::mt19937 rng(39017);
    constexpr int samples=512;
    std::vector<Input> inputs(samples);
    std::vector<Output> expected(samples), got(samples);
    for(int t=1;t<=8;++t) for(int shape=0;shape<6;++shape) {
        for(auto& in:inputs) {
            for(int i=0;i<256;++i)
                in.slot[i]=(shape==0 || (shape!=1 && rng()%64<53)) ? i : -1;
            for(int i=0;i<64;++i) {
                if(shape==2) in.id[i]=255;
                else if(shape==3) in.id[i]=i;
                else if(shape==4) in.id[i]=(i%3==0) ? -1 : 256;
                else {
                    auto begin=in.id+(i/8)*8;
                    do in.id[i]=rng()%40;
                    while(std::find(begin,in.id+i,in.id[i])!=in.id+i);
                }
            }
        }
        auto sweep=[&](int mode,auto& out) {
            for(int j=0;j<samples;++j) run[mode](inputs[j],out[j],8*t,8);
        };
        size_t bytes=sizeof(Output)*samples;
        std::memset(expected.data(),0xa5,bytes);
        sweep(0,expected);
        for(int m=1;m<4;++m) {
            std::memset(got.data(),0xa5,bytes);
            sweep(m,got);
            if(std::memcmp(expected.data(),got.data(),bytes)) return 2;
        }
        if (t!=8 || shape!=5) continue;
        for(int r=0;r<12;++r) for(int j=0;j<4;++j) {
            constexpr int order[]={0,1,3,2};
            int mode=(order[j]+r)%4;
            auto start=Clock::now();
            for(int repeat=0;repeat<64;++repeat) {
                sweep(mode,got);
                asm volatile("" : : "g"(got.data()) : "memory");
            }
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if(ms<2 || std::memcmp(expected.data(),got.data(),bytes)) return 3;
            std::printf("%d %d %.6f\n",r,mode,ms);
        }
    }
    std::puts("24576 plans passed");
}
