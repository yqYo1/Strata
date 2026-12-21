#pragma once
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"

namespace row_engine::decode_rotation {
// First three levels from our 27fdbd5a69 AVX2 path.
inline __m256 first8(const float* x,const float* sign) {
    auto z=_mm256_mul_ps(_mm256_loadu_ps(x),_mm256_loadu_ps(sign));
    auto peer=_mm256_permute_ps(z,0xb1);
    z=_mm256_blend_ps(_mm256_add_ps(z,peer),_mm256_sub_ps(peer,z),0xaa);
    peer=_mm256_permute_ps(z,0x4e);
    z=_mm256_blend_ps(_mm256_add_ps(z,peer),_mm256_sub_ps(peer,z),0xcc);
    peer=_mm256_permute2f128_ps(z,z,0x01);
    return _mm256_blend_ps(_mm256_add_ps(z,peer),_mm256_sub_ps(peer,z),0xf0);
}

inline void combine(__m256& a,__m256& b) {
    auto u=a;
    a=_mm256_add_ps(u,b);
    b=_mm256_sub_ps(u,b);
}

inline void levels(__m256 (&v)[8]) {
    combine(v[0],v[1]); combine(v[2],v[3]); combine(v[4],v[5]); combine(v[6],v[7]);
    combine(v[0],v[2]); combine(v[1],v[3]); combine(v[4],v[6]); combine(v[5],v[7]);
    combine(v[0],v[4]); combine(v[1],v[5]); combine(v[2],v[6]); combine(v[3],v[7]);
}

// K=512 and K=2048 both have at least nine stages. Keep each
// butterfly's two operands in original order including signed zeros.
template<int K,bool head,bool tail>
inline void prepare(const float* x,const float* sign,float norm,float* rotated,
                    int8_t* a,float* step) {
    static_assert(K==512 || K==2048);
    if constexpr(head) {
        for(int i=0;i<K;i+=64) {
            __m256 v[8];
            for(int j=0;j<8;++j) v[j]=first8(x+i+8*j,sign+i+8*j);
            levels(v);
            for(int j=0;j<8;++j) _mm256_storeu_ps(rotated+i+8*j,v[j]);
        }
    } else {
        for(int i=0;i<K;i+=8) _mm256_storeu_ps(rotated+i,first8(x+i,sign+i));
    }
    constexpr int end=tail?K/8:K;
    for(int span=head?64:8;span<end;span*=2)
        for(int base=0;base<K;base+=2*span)
            for(int i=base;i<base+span;i+=8) {
                auto u=_mm256_loadu_ps(rotated+i),v=_mm256_loadu_ps(rotated+i+span);
                combine(u,v);
                _mm256_storeu_ps(rotated+i,u);
                _mm256_storeu_ps(rotated+i+span,v);
            }
    if constexpr(tail) {
        for(int i=0;i<end;i+=8) {
            __m256 v[8];
            for(int j=0;j<8;++j) v[j]=_mm256_loadu_ps(rotated+i+j*end);
            levels(v);
            for(int j=0;j<8;++j) _mm256_storeu_ps(rotated+i+j*end,v[j]);
        }
    }
    constexpr int k=K;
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
}
