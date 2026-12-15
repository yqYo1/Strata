// Independent arithmetic fixture for the 5600X. The control calls Strata.
#include "strata/kernels/cpu/kq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Byte = unsigned char;

// Each byte pairs the first and second half of an eight-element group.
// Activation order is fixed once per token. Sum both halves before applying
// the 16-bit multiplier, leaving only one madd per 64 weights.
template<int M, bool trace=false>
void common_group_rows(const Byte *w, const Byte *gain, const float *unit,
                       const int8_t *x, const float *step, float *out, int n, int k, int32_t *raw=nullptr) {
    const auto mask = _mm256_set1_epi8(15);
    const auto bias = _mm256_set1_epi8(8);
    const auto shuffle = _mm256_setr_epi8(
        0,-1,0,-1,1,-1,1,-1,2,-1,2,-1,3,-1,3,-1,
        4,-1,4,-1,5,-1,5,-1,6,-1,6,-1,7,-1,7,-1);
    for (int i=0; i<n; ++i) {
        __m256i sum[M];
        for (auto &v : sum) v = _mm256_setzero_si256();
        for (int j=0; j<k; j+=64) {
            auto p = _mm256_loadu_si256((const __m256i*)(w+(i*k+j)/2));
            auto a = _mm256_sub_epi8(_mm256_and_si256(p, mask), bias);
            auto b = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p,4), mask), bias);
            auto g = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(
                _mm_loadl_epi64((const __m128i*)(gain+(i*k+j)/8))), shuffle);
            for (int m=0; m<M; ++m) {
                auto ptr = (const __m256i*)(x+m*k+j);
                auto lo = _mm256_sign_epi8(_mm256_loadu_si256(ptr), a);
                auto hi = _mm256_sign_epi8(_mm256_loadu_si256(ptr+1), b);
                auto pair = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(a), lo),
                                             _mm256_maddubs_epi16(_mm256_abs_epi8(b), hi));
                sum[m] = _mm256_add_epi32(sum[m], _mm256_madd_epi16(g, pair));
            }
        }
        for (int m=0; m<M; ++m) {
            auto v = _mm_add_epi32(_mm256_castsi256_si128(sum[m]), _mm256_extracti128_si256(sum[m],1));
            v = _mm_hadd_epi32(v, v);
            int32_t dot = _mm_cvtsi128_si32(_mm_hadd_epi32(v,v));
            if constexpr(trace) raw[m*n+i] = dot;
            out[m*n+i] = float(dot)*unit[i]*step[m];
        }
    }
}

template<int M>
void run(int k, int experts, bool reverse, bool stress=false) {
    int n = (1048576/k)*experts;
    std::mt19937 gen(k+M);
    std::vector<block_q4_K> q(n*k/256);
    std::vector<block_q8_K> act(M*k/256);
    std::vector<Byte> codes(n*k/2), gain(n*k/8);
    std::vector<int8_t> x(M*k);
    std::vector<float> out(n*M), ref(n*M), unit(n, 1.f/64);
    std::array<float,M> step;
    const void *a[M];
    float *y[M];
    for (int m=0;m<M;++m) {
        step[m] = (m+1)/128.f;
        a[m] = act.data()+m*k/256;
        y[m] = out.data()+m*n;
        for (int j=0;j<k;++j) {
            auto &b=act[(m*k+j)/256];
            b.d=step[m];
            int val=int(gen()%255)-127;
            b.qs[j%256]=val;
            b.bsums[j%256/16]+=val;
            x[m*k+j/64*64+j%8/4*32+j%64/8*4+j%4]=val;
        }
    }
    for (int i=0;i<n;++i) {
        int dots[M]={};
        for (int j=0;j<k;j+=32) {
            auto &b=q[(i*k+j)/256];
            b.data.data.d=_cvtss_sh(1.f/64,0);
            b.data.data.dmin=_cvtss_sh(8.f/64,0);
            int s=j%256/32;
            int g=gen()%15+1;
            if (s<4) b.scales[s]=b.scales[s+4]=g;
            else b.scales[s+4]=g*17;
            for (int z=0;z<32;++z) {
                if(stress && z%8==0 && (j<k-64 || z%16==0)) g=gen()%15+1;
                int val=gen()%16;
                int t=i*k+j+z;
                b.qs[(s/2)*32+z]|=val<<(4*(s%2));
                codes[t/8*4+t%4]|=val<<(4*(t%8/4));
                gain[t/8]=g;
                for (int m=0;m<M;++m)
                    dots[m]+=(val-8)*g*act[(m*k+j)/256].qs[j%256+z];
            }
        }
        for (int m=0;m<M;++m) ref[m*n+i]=float(dots[m])*unit[i]*step[m];
    }
    auto call=[&](int mode){
        if (!mode) strata::kernels::cpu::kq256_rows(12,(const Byte*)q.data(),k/256*144,k,a,M,y,0,n);
        else common_group_rows<M>(codes.data(),gain.data(),unit.data(),x.data(),step.data(),out.data(),n,k);
        asm volatile("" ::: "memory");
    };
    auto verify=[&]{
        for (size_t i=0;i<out.size();++i)
            if (!(std::abs(out[i]-ref[i])<=0.002f)) throw std::runtime_error("cpu dot");
    };
    for(int mode=stress?1:0;mode<2;++mode) {
        std::fill(out.begin(),out.end(),NAN);
        call(mode);
        verify();
    }
    if(stress) return;
    int repeats=experts==1?256:2;
    for (int j=0;j<4;++j) {
        int mode=(j==1||j==2)^reverse;
        auto t=Clock::now();
        for(int i=0;i<repeats;++i) call(mode);
        auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        verify();
        if(us<1000) throw std::runtime_error("short sample");
        std::printf("cpu %d %d %d %d %.3f\n", k,M,experts,mode,us/repeats);
    }
}
}
void cpu(bool reverse) {
    for (int k : {2048,512}) {
        run<1>(k,1,reverse,true);
        run<4>(k,1,reverse,true);
    }
    for (int k : {2048,512}) for (int e : {1,128}) {
        run<1>(k,e,reverse);
        run<4>(k,e,reverse);
    }
}

// Consume exactly the GPU fixture, reordering bytes only. One expert, M=8.
void common_compare_cpu(int n, int k, const uint32_t *packed, const uint16_t *gains,
                        const int32_t *x, const float *unit, const float *step,
                        float *out, int32_t *raw) {
    std::vector<Byte> w(n*k/2), g(n*k/8);
    std::vector<int8_t> act(k*8);
    for (int i=0;i<n;++i) for (int j=0;j<k;j+=8) {
        int b=i/16*(k/32)+j/32;
        uint32_t word=packed[b*64+j%32/8*16+i%16];
        std::memcpy(w.data()+(i*k+j)/2,&word,4);
        g[(i*k+j)/8]=(gains[b*16+i%16]>>(4*(j%32/8)))&15;
    }
    for(int m=0;m<8;++m) for(int j=0;j<k;++j)
        act[m*k+j/64*64+j%8/4*32+j%64/8*4+j%4]=
            reinterpret_cast<const int8_t*>(x)[j/32*256+m*32+j%32];
    for(int m=0;m<8;m+=4)
        common_group_rows<4,true>(w.data(),g.data(),unit,act.data()+m*k,step+m,out+m*n,n,k,raw+m*n);
    for(int m=0;m<8;++m) {
        std::vector<float> one(n);
        std::vector<int32_t> dot(n);
        common_group_rows<1,true>(w.data(),g.data(),unit,act.data()+m*k,step+m,one.data(),n,k,dot.data());
        if(std::memcmp(one.data(),out+m*n,n*4) || std::memcmp(dot.data(),raw+m*n,n*4))
            throw std::runtime_error("AVX2 widths disagree");
    }
}

// Runtime group metadata packs gain in the low nibble and the additive
// correction in the high nibble. Reuse the A8 sums across all output rows.
template<int M, bool trace>
void common_offset_rows(const Byte *w, const Byte *meta, const float *unit,
                        const int8_t *x, const int16_t *sums, const float *step,
                        float *out, int n, int k, int32_t *raw) {
    const auto mask = _mm256_set1_epi8(15);
    const auto shuffle = _mm256_setr_epi8(
        0,-1,0,-1,1,-1,1,-1,2,-1,2,-1,3,-1,3,-1,
        4,-1,4,-1,5,-1,5,-1,6,-1,6,-1,7,-1,7,-1);
    for(int i=0;i<n;++i) {
        __m256i sum[M];
        for(auto &v:sum) v=_mm256_setzero_si256();
        for(int j=0;j<k;j+=128) {
            auto mg=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(meta+(i*k+j)/8)));
            auto coeff=_mm256_sub_epi16(_mm256_srli_epi16(mg,4),
                _mm256_slli_epi16(_mm256_and_si256(mg,_mm256_set1_epi16(15)),3));
            for(int m=0;m<M;++m) {
                auto sx=_mm256_loadu_si256((const __m256i*)(sums+(m*k+j)/8));
                sum[m]=_mm256_add_epi32(sum[m],_mm256_madd_epi16(sx,coeff));
            }
            for(int off : {0,64}) {
                auto bits=_mm256_loadu_si256((const __m256i*)(w+(i*k+j+off)/2));
                auto lo=_mm256_and_si256(bits,mask);
                auto hi=_mm256_and_si256(_mm256_srli_epi16(bits,4),mask);
                auto g=_mm256_and_si256(mask,_mm256_shuffle_epi8(_mm256_broadcastq_epi64(
                    _mm_loadl_epi64((const __m128i*)(meta+(i*k+j+off)/8))),shuffle));
                for(int m=0;m<M;++m) {
                    auto *a=(const __m256i*)(x+m*k+j+off);
                    auto pair=_mm256_add_epi16(_mm256_maddubs_epi16(lo,_mm256_loadu_si256(a)),
                                               _mm256_maddubs_epi16(hi,_mm256_loadu_si256(a+1)));
                    sum[m]=_mm256_add_epi32(sum[m],_mm256_madd_epi16(g,pair));
                }
            }
        }
        for(int m=0;m<M;++m) {
            auto v=_mm_add_epi32(_mm256_castsi256_si128(sum[m]),_mm256_extracti128_si256(sum[m],1));
            v=_mm_hadd_epi32(v,v);
            int dot=_mm_cvtsi128_si32(_mm_hadd_epi32(v,v));
            if constexpr(trace) raw[m*n+i]=dot;
            out[m*n+i]=float(dot)*unit[i]*step[m];
        }
    }
}

void common_packet_cpu(int mode,const uint32_t* bits,const uint16_t* fields,const float* unit,
                       const int8_t* a,const float* step,const int32_t* ref,const float* expected,
                       int batch) {
    constexpr int k=2048,n=512;
    std::vector<Byte> w(n*k/2),meta(n*k/8);
    std::vector<int8_t> x(32*k);
    std::vector<int16_t> sums(32*k/8);
    std::vector<float> y(32*n);
    std::vector<int32_t> raw(32*n);
    for(int i=0;i<n;++i) for(int j=0;j<k;j+=32) {
        int b=i/16*(k/32)+j/32;
        auto field=fields[b*16+i%16];
        int state=0;
        for(int u=0;u<4;++u) {
            int g=(field>>(4*u))&15;
            int add=mode==1?state*(g/2):mode==2?g/2:0;
            if(j<k-64 || u%2) state=g&1;
            meta[(i*k+j)/8+u]=g+16*add;
            std::memcpy(w.data()+(i*k+j)/2+4*u,bits+b*64+16*u+i%16,4);
        }
    }
    auto call=[&]<int M,bool trace>(int t) {
        for(int i=t;i<t+M;++i) for(int j=0;j<k;j+=8) {
            int s=0;
            for(int v=0;v<8;++v) {
                int val=a[i*k+j+v];
                x[i*k+j/64*64+v/4*32+j%64/2+v%4]=val;
                s+=val;
            }
            sums[(i*k+j)/8]=int16_t(s);
        }
        if(mode==0)
            common_group_rows<M,trace>(w.data(),meta.data(),unit,x.data()+t*k,step+t,
                                       y.data()+t*n,n,k,raw.data()+t*n);
        else
            common_offset_rows<M,trace>(w.data(),meta.data(),unit,x.data()+t*k,sums.data()+t*k/8,
                                        step+t,y.data()+t*n,n,k,raw.data()+t*n);
        asm volatile("" ::: "memory");
    };
    auto check=[&](int rows) {
        if(std::memcmp(y.data(),expected,rows*n*4) || std::memcmp(raw.data(),ref,rows*n*4))
            throw std::runtime_error("AVX2 packet mismatch");
    };
    if(!batch) {
        for(int i=0;i<32;++i) call.template operator()<1,true>(i);
        check(32);
        std::fill(y.begin(),y.end(),NAN);
        std::fill(raw.begin(),raw.end(),INT32_MIN);
        for(int i=0;i<32;i+=4) call.template operator()<4,true>(i);
        check(32);
    } else {
        auto measure=[&]<int M>() {
            call.template operator()<M,true>(0);
            check(M);
            auto t=Clock::now();
            for(int i=0;i<batch;++i) call.template operator()<M,false>(0);
            auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            check(M);
            if(us<1000) throw std::runtime_error("short CPU packet");
            std::printf("cpu packet %d %d %.4f\n",M,mode,us/batch);
        };
        measure.template operator()<1>();
        measure.template operator()<4>();
    }
}
