// AVX2 diagnostic, one 128-weight block at a time in increasing K.
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <cstdio>

template<int M, bool five, bool trace>
static void common_rows(const uint8_t* q,const uint8_t* high,const uint8_t* u,
                        const uint16_t* scale,const int8_t* x,const float* step,
                        float* out,const int* ref) {
    alignas(32) int8_t act[M][2048];
    int sums[M][64]{};
    for(int m=0;m<M;++m) for(int t=0;t<2048;++t) {
        int8_t v=x[m*2048+t];
        act[m][t/64*64+t%16+t%64/32*16+t%32/16*32]=v;
        sums[m][t/32]+=v;
    }
    const auto mask=_mm256_set1_epi8(15);
    const auto sel=_mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
                                     4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5);
    const auto bit=_mm256_set1_epi64x(0x8040201008040201ull);
    for(int i=0;i<512;++i) {
        float total[M]{};
        for(int b=0;b<16;++b) {
            int block=i*16+b;
            __m256i dot[M];
            for(auto &v:dot) v=_mm256_setzero_si256();
            for(int j=0;j<4;j+=2) {
                int g=4*block+j;
                auto data=_mm256_loadu_si256((const __m256i*)(q+16*g));
                auto lo=_mm256_and_si256(data,mask);
                auto hi=_mm256_and_si256(_mm256_srli_epi16(data,4),mask);
                if constexpr(five) {
                    auto bits=_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)(high+4*g)));
                    auto extend=[&](__m256i v,__m256i lane){
                        auto set=_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bits,lane),bit),bit);
                        return _mm256_or_si256(v,_mm256_and_si256(set,_mm256_set1_epi8(16)));
                    };
                    lo=extend(lo,sel);
                    hi=extend(hi,_mm256_add_epi8(sel,_mm256_set1_epi8(2)));
                }
                auto gain=_mm256_set_m128i(_mm_set1_epi16(u[g+1]),_mm_set1_epi16(u[g]));
                for(int m=0;m<M;++m) {
                    auto p=(const __m256i*)(act[m]+128*b+32*j);
                    auto pair=_mm256_add_epi16(_mm256_maddubs_epi16(lo,_mm256_load_si256(p)),
                                               _mm256_maddubs_epi16(hi,_mm256_load_si256(p+1)));
                    dot[m]=_mm256_add_epi32(dot[m],_mm256_madd_epi16(pair,gain));
                }
            }
            for(int m=0;m<M;++m) {
                auto s=_mm_add_epi32(_mm256_castsi256_si128(dot[m]),_mm256_extracti128_si256(dot[m],1));
                s=_mm_hadd_epi32(s,s);
                int acc=_mm_cvtsi128_si32(_mm_hadd_epi32(s,s));
                for(int j=0;j<4;++j) acc-=(five?16:8)*sums[m][4*b+j]*u[4*block+j];
                if constexpr(trace) if(acc!=ref[m*8192+block]) throw std::runtime_error("AVX2 dot");
                total[m]+=float(acc)*(_cvtsh_ss(scale[block])*step[16*m+b]);
            }
        }
        for(int m=0;m<M;++m) out[m*512+i]=total[m];
    }
}

void common_check_cpu(const float* input,const int8_t* a,const float* step) {
    for(int i=0;i<32*16;++i) {
        float v[128], peak=0;
        std::memcpy(v,input+128*i,sizeof(v));
        for(int r=1;r<128;r*=2) for(int j=0;j<128;j+=2*r) for(int k=j;k<j+r;++k) {
            float left=v[k],right=v[k+r];
            v[k]=left+right;
            v[k+r]=left-right;
        }
        for(float& f:v) {f*=0.08838834764831845f; peak=std::max(peak,std::abs(f));}
        float d=std::max(peak/127.f,1e-30f);
        if(d!=step[i]) throw std::runtime_error("host scale");
        for(int t=0;t<128;++t)
            if(std::nearbyint(v[t]/d)!=a[i*128+t]) throw std::runtime_error("host activation");
    }
}

void common_cpu(int bits,const uint8_t* q,const uint8_t* high,const uint8_t* u,
                const uint16_t* scale,const int8_t* a,const float* step,const int* ref,
                const float* expected,bool time) {
    auto run=[&]<int M,bool five>(){
        float out[M*512];
        for(int i=0;i<32;i+=M) {
            common_rows<M,five,true>(q,high,u,scale,a+i*2048,step+i*16,out,ref+i*8192);
            if(std::memcmp(out,expected+i*512,sizeof(out))) throw std::runtime_error("AVX2 output");
        }
        if(!time) return;
        auto t=std::chrono::steady_clock::now();
        for(int i=0;i<128;++i) {
            common_rows<M,five,false>(q,high,u,scale,a,step,out,nullptr);
            asm volatile("" ::: "memory");
        }
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
        if(us<1000 || std::memcmp(out,expected,sizeof(out))) throw std::runtime_error("AVX2 batch");
        std::printf("cpu packet %d %d %.4f\n",M,bits,us/128);
    };
    if(bits==4) {
        run.template operator()<1,false>(); run.template operator()<2,false>(); run.template operator()<4,false>();
    } else {
        run.template operator()<1,true>(); run.template operator()<2,true>(); run.template operator()<4,true>();
    }
}
