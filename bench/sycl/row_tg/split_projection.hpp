#pragma once
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include "../row_cpu/decode_down.hpp"

// Serial decode split-column projections only. The call sites own full
// 16-column tiles, with one input row or two adjacent input rows.
namespace strata::sycl_backend::qwen4_row::decode::split_trial {
template<int rows>
inline void gate(const Projection& p, Workspace& w, float* y,
                 const int8_t* x, const float* step) {
    static_assert(rows==1 || rows==2);
    constexpr int k=2048;
    if (p.k!=k || p.bits!=4 || !p.tags || p.high || p.n<=0 || p.n>512 || p.n%16)
        throw std::invalid_argument("TG split gate");
    alignas(64) int a[rows*k/4], sums[rows*k/32];
    const V ones=_mm256_set1_epi16(1);
    const V order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                    0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
    for (int t=0;t<rows*k/32;++t) {
        V z=_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x+t*32));
        _mm256_store_si256(reinterpret_cast<__m256i*>(a+t*8),_mm256_shuffle_epi8(z,order));
        V total=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1),z),ones);
        auto v=_mm_add_epi32(_mm256_castsi256_si128(total),_mm256_extracti128_si256(total,1));
        v=_mm_add_epi32(v,_mm_srli_si128(v,8));
        sums[t]=_mm_cvtsi128_si32(_mm_add_epi32(v,_mm_srli_si128(v,4)));
    }
    for (int r=0;r<p.n;r+=8) {
        V acc[rows]={};
        for (int t=0;t<k/32;++t) {
            const int block=r/16*(k/32)+t, lane=r%16;
            V tag=_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(p.tags+16*block+lane)));
            const V gain=_mm256_srli_epi32(tag,3);
            const V origin=fill(11)+((tag&fill(7))^fill(4));
            V half[rows]={};
            for (int j=0;j<4;++j) {
                const V code=load(p.low+64*block+16*j+lane);
                const V lo=code&fill(0x0f0f0f0f);
                const V hi=_mm256_srli_epi32(code,4)&fill(0x0f0f0f0f);
                for (int m=0;m<rows;++m) {
                    const int at=m*(k/4)+8*t+2*j;
                    const V even=_mm256_maddubs_epi16(lo,fill(a[at]));
                    const V odd=_mm256_maddubs_epi16(hi,fill(a[at+1]));
                    // Exactly 16 unsigned nibble x signed byte products per
                    // halfword before widening. Interval [-30720,30480].
                    half[m]=_mm256_add_epi16(half[m],_mm256_add_epi16(even,odd));
                }
            }
            for (int m=0;m<rows;++m) {
                const V twice=_mm256_madd_epi16(half[m],_mm256_set1_epi16(2));
                const V bias=_mm256_mullo_epi32(origin,fill(sums[m*(k/32)+t]));
                acc[m]+=_mm256_mullo_epi32(gain,twice-bias);
            }
        }
        for (int m=0;m<rows;++m)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(w.dot+p.n*m+r),acc[m]);
    }
    for (int m=0;m<rows;++m) decode_finish(p.n,w.dot+p.n*m,p.unit,step[m],y+p.n*m);
}

template<int rows,unsigned setting>
inline void down(const Projection& p, Workspace& w, float* y,
                 const int8_t* x, const float* step) {
    static_assert(setting>=1 && setting<=3);
    if (p.bits!=6) return project_rows<rows>(p,w,y,x,step);
    if (!p.high || !p.tags || p.k!=512 || p.n<=0 || p.n>2048 || p.n%16)
        throw std::invalid_argument("TG split down");
    down_trial::decode_down<rows,setting>(p,w,y,x,step);
}
}
