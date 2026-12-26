#pragma once
#include "mixed_layout.hpp"
#include "qwen4_row_decode.hpp"

namespace strata::sycl_backend::qwen4_row::decode {

// A8 is signed, so use unsigned table values biased by 22 in maddubs.
// The maximum pair magnitude is 2*44*128=11264, within signed short.
// Subtract the bias once per result, after all 64 blocks.
template<int rows>
inline void compact_rows(const Projection& p, Workspace& work, float* out,
                         const int8_t* input, const float* steps) {
    static_assert(rows==1 || rows==2 || rows==4);
    if(p.tags || p.high || p.k!=2048 || p.n<=0 || p.n>512 || p.n%16)
        throw std::invalid_argument("compact projection");
    const auto table=_mm256_setr_epi8(0,6,10,13,15,17,19,21,23,25,27,29,31,34,38,44,
                                      0,6,10,13,15,17,19,21,23,25,27,29,31,34,38,44);
    const auto order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                      0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
    alignas(32) int packed[rows][512];
    int correction[rows];
    for(int m=0;m<rows;m++) {
        V sums={};
        for(int i=0;i<64;i++) {
            auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(input+2048*m+i*32));
            _mm256_store_si256(reinterpret_cast<__m256i*>(packed[m]+8*i),_mm256_shuffle_epi8(a,order));
            sums+=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(22),a),
                                    _mm256_set1_epi16(1));
        }
        correction[m]=0;
        for(int i=0;i<8;i++) correction[m]+=sums[i];
    }
    for(int r=0;r<p.n;r+=8) {
        V acc[rows]={};
        auto src=p.low+r/16*4096+r%16;
        for(int i=0;i<256;i++) {
            auto code=load(src+i*16);
            V even=_mm256_shuffle_epi8(table,code&fill(0x0f0f0f0f));
            V odd=_mm256_shuffle_epi8(table,_mm256_srli_epi32(code,4)&fill(0x0f0f0f0f));
            for(int m=0;m<rows;m++)
                acc[m]+=dot4(even,packed[m][2*i])+dot4(odd,packed[m][2*i+1]);
        }
        for(int m=0;m<rows;m++)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(work.dot+p.n*m+r),acc[m]-fill(correction[m]));
    }
    for(int m=0;m<rows;m++)
        decode_finish(p.n,work.dot+p.n*m,p.unit,steps[m],out+p.n*m);
}
}
