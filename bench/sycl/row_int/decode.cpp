// Zen 3 decode check. Consume the same 16-channel tiles as prefill.
#include <immintrin.h>
#include <cstdint>
#include <cstring>

using V = int __attribute__((vector_size(32)));
static V load(const uint32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(p)); }
static V fill(int x) { return _mm256_set1_epi32(x); }
static V dot4(V code,int a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(code,fill(a)),_mm256_set1_epi16(1));
}

template<bool six>
static void project(int k, int n, const uint32_t* lo, const uint32_t* hi,
                    const uint8_t* meta, const int8_t* x, int32_t* out) {
    for(int r=0;r<n;r+=8) {
        V acc=fill(0);
        for(int t=0;t<k/32;++t) {
            int w=r/16*(k/32)+t, lane=r%16;
            V m=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(meta+16*w+lane)));
            V gain=_mm256_srli_epi32(m,3);
            V bias=((m&fill(7))^fill(4))-fill(4);
            V dot=fill(0);
            int sum=0;
            for(int p=0;p<4;++p) {
                const int8_t* a=x+t*32+p*8;
                int even=0,odd=0;
                for(int j=0;j<4;++j) {
                    even |= uint32_t(uint8_t(a[2*j]))<<(8*j);
                    odd |= uint32_t(uint8_t(a[2*j+1]))<<(8*j);
                    sum+=a[2*j]+a[2*j+1];
                }
                V code=load(lo+w*64+p*16+lane);
                V u=code&fill(0x0f0f0f0f);
                V v=_mm256_srli_epi32(code,4)&fill(0x0f0f0f0f);
                if constexpr(six) {
                    V h=load(hi+w*32+p/2*16+lane)^fill(0xaaaaaaaa);
                    if(p&1) h=_mm256_srli_epi32(h,16);
                    else h=h&fill(0xffff);
                    h=(h|_mm256_slli_epi32(h,8))&fill(0x00ff00ff);
                    h=(h|_mm256_slli_epi32(h,4))&fill(0x0f0f0f0f);
                    u |= _mm256_slli_epi32(h&fill(0x03030303),4);
                    v |= _mm256_slli_epi32(h&fill(0x0c0c0c0c),2);
                }
                dot+=dot4(u,even)+dot4(v,odd);
            }
            V offset=six ? fill(63)+_mm256_slli_epi32(bias,2) : fill(15)+bias;
            acc+=_mm256_mullo_epi32(gain,dot+dot-_mm256_mullo_epi32(offset,fill(sum)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out+r),acc);
    }
}

void decode_cpu(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true>:project<false>)(k,n,lo,hi,meta,a,out);
}

// Fixed binary tree, full-width sign rotation, one scale per activation.
void decode_prepare(int k,const float* x,const float* sign,float norm,float* rotated,
                    int8_t* a,float* step) {
    for(int i=0;i<k;++i) rotated[i]=x[i]*sign[i];
    for(int span=1;span<k;span*=2)
        for(int start=0;start<k;start+=2*span)
            for(int i=start;i<start+span;++i) {
                float u=rotated[i],v=rotated[i+span];
                rotated[i]=u+v;
                rotated[i+span]=u-v;
            }
    __m256 peak=_mm256_setzero_ps();
    for(int i=0;i<k;i+=8) {
        auto z=_mm256_mul_ps(_mm256_loadu_ps(rotated+i),_mm256_set1_ps(norm));
        _mm256_storeu_ps(rotated+i,z);
        peak=_mm256_max_ps(peak,_mm256_andnot_ps(_mm256_set1_ps(-0.f),z));
    }
    float lanes[8],mx=0;
    _mm256_storeu_ps(lanes,peak);
    for(float v:lanes) if(v>mx) mx=v;
    float d=mx/127.f;
    if(mx && d<1.e-30f) d=1.e-30f;
    *step=d*0x1p-12f;
    for(int i=0;i<k;i+=8) {
        auto v=_mm256_div_ps(_mm256_loadu_ps(rotated+i),_mm256_set1_ps(d?d:1.f));
        auto y=_mm256_cvtps_epi32(v);
        auto s=_mm_packs_epi32(_mm256_castsi256_si128(y),_mm256_extracti128_si256(y,1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(a+i),_mm_packs_epi16(s,s));
    }
}

void decode_finish(int n,const int32_t* raw,const uint16_t* scale,float step,float* out) {
    for(int i=0;i<n;i+=8) {
        auto weight=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scale+i)));
        auto dot=_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(raw+i)));
        _mm256_storeu_ps(out+i,_mm256_mul_ps(_mm256_mul_ps(dot,weight),_mm256_set1_ps(step)));
    }
}

#include <bit>
#include "handoff.hpp"

void decode_handoff(int n,const float* gate,const float* up,float* out) {
    for(int i=0;i<n;++i) out[i]=row_swiglu(gate[i],up[i]);
}
