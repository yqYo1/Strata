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

template<bool six,bool prepare=false,bool delayed=false>
static void project(int k, int n, const uint32_t* lo, const uint32_t* hi,
                    const uint8_t* meta, const int8_t* x, int32_t* out) {
    alignas(64) int packed[2048/4],sums[2048/32];
    if constexpr(prepare) {
        const auto order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                         0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
        for(int t=0;t<k/32;++t) {
            auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x+32*t));
            _mm256_store_si256(reinterpret_cast<__m256i*>(packed+8*t),_mm256_shuffle_epi8(a,order));
            auto pair=_mm256_maddubs_epi16(_mm256_set1_epi8(1),a);
            auto v=_mm256_madd_epi16(pair,_mm256_set1_epi16(1));
            auto h=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
            h=_mm_add_epi32(h,_mm_srli_si128(h,8));
            sums[t]=_mm_cvtsi128_si32(_mm_add_epi32(h,_mm_srli_si128(h,4)));
        }
    }
    for(int r=0;r<n;r+=8) {
        V acc=fill(0);
        for(int t=0;t<k/32;++t) {
            int w=r/16*(k/32)+t, lane=r%16;
            V m=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(meta+16*w+lane)));
            V gain=_mm256_srli_epi32(m,3);
            V bias=((m&fill(7))^fill(4))-fill(4);
            V dot=fill(0), partial=fill(0);
            int sum=prepare?sums[t]:0;
            for(int p=0;p<4;++p) {
                const int8_t* a=x+t*32+p*8;
                int even=0,odd=0;
                if constexpr(prepare) {
                    even=packed[8*t+2*p];
                    odd=packed[8*t+2*p+1];
                } else for(int j=0;j<4;++j) {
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
                if constexpr(delayed) {
                    // At most 4*63*127 or 16*15*127 per signed halfword.
                    V pair=_mm256_add_epi16(_mm256_maddubs_epi16(u,fill(even)),
                                            _mm256_maddubs_epi16(v,fill(odd)));
                    if constexpr(six) dot+=_mm256_madd_epi16(pair,_mm256_set1_epi16(1));
                    else partial=_mm256_add_epi16(partial,pair);
                } else dot+=dot4(u,even)+dot4(v,odd);
            }
            if constexpr(delayed && !six) dot=_mm256_madd_epi16(partial,_mm256_set1_epi16(1));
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

void decode_packed(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                   const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true,true>:project<false,true>)(k,n,lo,hi,meta,a,out);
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

void decode_delayed(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                    const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true,true,true>:project<false,true,true>)(k,n,lo,hi,meta,a,out);
}
