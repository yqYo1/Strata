#pragma once
#include "qwen4_row_layout.hpp"
#include "qwen4_row_handoff.hpp"
#include <cmath>
#include <immintrin.h>
#include <cstdint>
#include <cstring>

namespace strata::sycl_backend::qwen4_row::decode {
using V = int __attribute__((vector_size(32)));
inline V load(const uint32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(p)); }
inline V fill(int x) { return _mm256_set1_epi32(x); }
inline V dot4(V code,int a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(code,fill(a)),_mm256_set1_epi16(1));
}

template<bool six,bool prepare=false,int rows=1>
inline void project(int k, int n, const uint32_t* lo, const uint32_t* hi,
                    const uint8_t* meta, const int8_t* x, int32_t* out) {
    alignas(64) int packed[rows*2048/4],sums[rows*2048/32];
    if constexpr(prepare) {
        const auto order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                         0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
        for(int t=0;t<rows*k/32;++t) {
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
        V acc[rows]={};
        for(int t=0;t<k/32;++t) {
            int w=r/16*(k/32)+t, lane=r%16;
            V m=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(meta+16*w+lane)));
            V gain=_mm256_srli_epi32(m,3);
            V bias=((m&fill(7))^fill(4))-fill(4);
            V dot[rows]={};
            int sum=0;
            for(int p=0;p<4;++p) {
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
                for(int m=0;m<rows;++m) {
                    int even=0,odd=0;
                    if constexpr(prepare) {
                        int index=m*(k/4)+8*t+2*p;
                        even=packed[index];
                        odd=packed[index+1];
                    } else {
                        static_assert(rows==1);
                        const int8_t* a=x+t*32+p*8;
                        for(int j=0;j<4;++j) {
                            even |= uint32_t(uint8_t(a[2*j]))<<(8*j);
                            odd |= uint32_t(uint8_t(a[2*j+1]))<<(8*j);
                            sum+=a[2*j]+a[2*j+1];
                        }
                    }
                    dot[m]+=dot4(u,even)+dot4(v,odd);
                }
            }
            V offset=six ? fill(63)+_mm256_slli_epi32(bias,2) : fill(15)+bias;
            for(int m=0;m<rows;++m) {
                int total=prepare?sums[m*(k/32)+t]:sum;
                acc[m]+=_mm256_mullo_epi32(gain,dot[m]+dot[m]-_mm256_mullo_epi32(offset,fill(total)));
            }
        }
        for(int m=0;m<rows;++m)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out+m*n+r),acc[m]);
    }
}

inline void decode_cpu(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true>:project<false>)(k,n,lo,hi,meta,a,out);
}

inline void decode_packed(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                   const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true,true>:project<false,true>)(k,n,lo,hi,meta,a,out);
}

// Fixed binary tree, full-width sign rotation, one scale per activation.
inline void decode_prepare(int k,const float* x,const float* sign,float norm,float* rotated,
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

inline void decode_finish(int n,const int32_t* raw,const uint16_t* scale,float step,float* out) {
    for(int i=0;i<n;i+=8) {
        auto weight=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scale+i)));
        auto dot=_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(raw+i)));
        _mm256_storeu_ps(out+i,_mm256_mul_ps(_mm256_mul_ps(dot,weight),_mm256_set1_ps(step)));
    }
}


inline void decode_handoff(int n,const float* gate,const float* up,float* out) {
    for(int i=0;i<n;++i) out[i]=row_swiglu(gate[i],up[i]);
}

inline void decode_four(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                 const uint8_t* meta,const int8_t* a,int32_t* out) {
    (bits==6?project<true,true,4>:project<false,true,4>)(k,n,lo,hi,meta,a,out);
}

// Callers supply one workspace per worker, with no allocation in the hot path.
struct alignas(64) Workspace {
    float rotated[2048], gate[4*512], up[4*512], step[4];
    int8_t a[4*2048];
    int32_t dot[4*2048];
};

// A8 is signed, so use unsigned table values biased by 22 in maddubs.
// A pair fits int16, and two pairs still fit (4*44*128=22528).
// Do not combine a third pair before widening to 32 bits.
// Subtract the bias once per result, after all 64 blocks.
template<int rows,unsigned schedule=0>
inline void compact_rows(const Projection& p, Workspace& work, float* out,
                         const int8_t* input, const float* steps) {
    static_assert(rows==1 || rows==2 || rows==4);
    static_assert(schedule<4);
    static_assert(!(schedule&2) || rows<=2);
    constexpr int halves=(schedule&2)?2:1;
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
    for(int r=0;r<p.n;r+=8*halves) {
        V acc[halves][rows]={};
        auto src=p.low+r/16*4096+r%16;
        for(int i=0;i<256;i++) {
            V lhs[rows],rhs[rows];
            for(int m=0;m<rows;m++) {
                lhs[m]=fill(packed[m][2*i]);
                rhs[m]=fill(packed[m][2*i+1]);
            }
            for(int h=0;h<halves;h++) {
                auto code=load(src+i*16+8*h);
                V even=_mm256_shuffle_epi8(table,code&fill(0x0f0f0f0f));
                V odd=_mm256_shuffle_epi8(table,_mm256_srli_epi32(code,4)&fill(0x0f0f0f0f));
                for(int m=0;m<rows;m++) {
                    auto a=_mm256_maddubs_epi16(even,lhs[m]);
                    auto b=_mm256_maddubs_epi16(odd,rhs[m]);
                    if constexpr(schedule&1) {
                        auto pair=_mm256_madd_epi16(_mm256_add_epi16(a,b),_mm256_set1_epi16(1));
                        acc[h][m]=_mm256_add_epi32(acc[h][m],pair);
                    } else {
                        // __m256i uses four long long lanes. Keep carries within each dot.
                        auto x=_mm256_madd_epi16(a,_mm256_set1_epi16(1));
                        auto y=_mm256_madd_epi16(b,_mm256_set1_epi16(1));
                        acc[h][m]=_mm256_add_epi32(acc[h][m],_mm256_add_epi32(x,y));
                    }
                }
            }
        }
        for(int h=0;h<halves;h++) for(int m=0;m<rows;m++)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(work.dot+p.n*m+r+8*h),
                                acc[h][m]-fill(correction[m]));
    }
    for(int m=0;m<rows;m++)
        decode_finish(p.n,work.dot+p.n*m,p.unit,steps[m],out+p.n*m);
}

template<int rows>
inline void project_rows(const Projection& p, Workspace& w, float* output,
                         const int8_t* a, const float* steps) {
    static_assert(rows == 1 || rows == 2 || rows == 4);
    if(!p.tags) return compact_rows<rows>(p,w,output,a,steps);
    if constexpr(rows==2) {
        auto fn = p.bits==6 ? project<true,true,2> : project<false,true,2>;
        fn(p.k,p.n,p.low,p.high,p.tags,a,w.dot);
    } else {
        auto fn = rows==4 ? decode_four : decode_packed;
        fn(p.bits,p.k,p.n,p.low,p.high,p.tags,a,w.dot);
    }
    for(int r=0;r<rows;++r)
        decode_finish(p.n,w.dot+r*p.n,p.unit,steps[r],output+r*p.n);
}

// A worker can reuse one prepared activation for several nonresident experts.
// The caller groups only identical ordered token lists within the same layer.
template<int rows>
struct alignas(64) Input {
    static_assert(rows == 1 || rows == 2 || rows == 4);
    int8_t a[rows*2048];
    float step[rows];
    int layer = -1;
};

template<int rows>
inline void prepare(Input<rows>& input, int layer, std::span<const float> signs,
                    std::span<const float> tokens, Workspace& work) {
    if(layer<0 || layer>=Layout::layers || signs.size()!=Layout::sign_count || tokens.size()!=rows*2048)
        throw std::invalid_argument("row-v1 input shape");
    input.layer=layer;
    const auto* s=signs.data()+layer*(2048+512);
    for(int r=0;r<rows;++r)
        decode_prepare(2048,tokens.data()+2048*r,s,float(1./std::sqrt(2048.)),work.rotated,
                       input.a+2048*r,&input.step[r]);
}

template<int rows,class Format=Layout>
inline void project_expert(std::span<const uint8_t> record, int layer, const float* signs,
                           const int8_t* a, const float* steps, float* output, Workspace& work) {
    auto gate=Format::projection(record,layer,0);
    auto up=Format::projection(record,layer,1);
    auto down=Format::projection(record,layer,2);
    const auto* s=signs+layer*(2048+512);
    project_rows<rows>(gate,work,work.gate,a,steps);
    project_rows<rows>(up,work,work.up,a,steps);
    for(float g:std::span(work.gate,rows*512))
        if(!std::isfinite(g)) throw std::range_error("nonfinite row-v1 gate");
    decode_handoff(rows*512,work.gate,work.up,work.gate);
    for(int r=0;r<rows;++r)
        decode_prepare(512,work.gate+512*r,s+2048,float(1./std::sqrt(512.)),work.rotated,
                       work.a+512*r,&work.step[r]);
    project_rows<rows>(down,work,output,work.a,work.step);
}

template<int rows,class Format=Layout>
inline void prepared_expert(std::span<const uint8_t> record, int layer, std::span<const float> signs,
                            const Input<rows>& input, std::span<float> output, Workspace& work) {
    if(input.layer!=layer || signs.size()!=Layout::sign_count || output.size()!=rows*2048)
        throw std::invalid_argument("row-v1 prepared shape");
    project_expert<rows,Format>(record,layer,signs.data(),input.a,input.step,output.data(),work);
}

// One nonresident expert. Inputs and outputs are contiguous row-major FP32.
// The scheduler owns row gather and weighted reduction across experts.
template<int rows,class Format=Layout>
inline void expert(std::span<const uint8_t> record, int layer, std::span<const float> signs,
                   std::span<const float> input, std::span<float> output, Workspace& work) {
    static_assert(rows == 1 || rows == 4);
    if(layer<0 || layer>=Layout::layers || signs.size()!=Layout::sign_count || input.size()!=rows*2048 || output.size()!=rows*2048)
        throw std::invalid_argument("row-v1 decode shape");
    const auto* s=signs.data()+layer*(2048+512);
    for(int r=0;r<rows;++r)
        decode_prepare(2048,input.data()+2048*r,s,float(1./std::sqrt(2048.)),work.rotated,
                       work.a+2048*r,&work.step[r]);
    project_expert<rows,Format>(record,layer,signs.data(),work.a,work.step,output.data(),work);
}

}  // namespace strata::sycl_backend::qwen4_row::decode
