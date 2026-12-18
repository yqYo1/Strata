#include <barrier>
#include <thread>
#include <pthread.h>
namespace strata::quant::avx2 {
void quantize_q8_0(const float*,void*,int64_t);
void dot_q8_0_q8_0(int,float*,const void*,const void*);
void dot_q8_0_q8_0_x4_avx2(int,float*,const void*,size_t,const void*);
}
using namespace strata::quant::avx2;
using V=__m256i;
using F=__m256;

template<int K>
static void prepare_cpu(const float* input,Quantized<K>& a) {
    alignas(64) Byte plain[q8];
    quantize_q8_0(input,plain,K);
    for(int j=0;j<K/32;++j) {
        auto b=plain+34*j;
        a.scale[j]=fp16(b);
        auto v=_mm256_loadu_si256((const V*)(b+2));
        _mm256_storeu_si256((V*)(a.x+32*j),v);
        auto s=_mm256_maddubs_epi16(_mm256_set1_epi8(1),v);
        for(int t=0;t<3;++t) s=_mm256_hadd_epi16(s,s);
        a.sum[2*j]=int16_t(_mm256_extract_epi16(s,0));
        a.sum[2*j+1]=int16_t(_mm256_extract_epi16(s,8));
    }
}

static V load(const void* p) { return _mm256_loadu_si256((const V*)p); }
static V groups(V a,V b,V c,V d) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a,b),_mm256_hadd_epi32(c,d));
}
// Eight adjacent groups, each split into two halves. The two vectors
// contain even and odd lanes of the B570 subgroup respectively.
template<int Fmt,bool replay_borrow=false,int K>
static float projection(const Byte* w,const Quantized<K>& a) {
    F even=_mm256_setzero_ps(), odd=even;
    for(int k=0;k<K/256;++k,w+=Fmt/8) {
        V t[8];
        auto x=a.x+k*256;
        F scale=_mm256_loadu_ps(a.scale+8*k);
        F d,mn;
        if constexpr(Fmt==q8) {
            for(int i=0;i<8;++i) {
                V v=load(w+34*i+2),u=load(x+32*i);
                // The activation excludes -128, so the sign flip is exact.
                V pair=_mm256_maddubs_epi16(_mm256_abs_epi8(v),_mm256_sign_epi8(u,v));
                t[i]=_mm256_madd_epi16(pair,_mm256_set1_epi16(1));
            }
            uint16_t h[8];
            for(int i=0;i<8;++i) memcpy(h+i,w+34*i,2);
            d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)h));
        } else if constexpr(Fmt==q6) {
            // 32 unsigned codes times signed activations. Subtract the
            // zero point per half group before applying signed scales.
            for(int i=0;i<8;++i) {
                V lo=load(w+64*(i/4)+32*(i%2));
                V hi=load(w+128+32*(i/4));
                V v=(_mm256_srl_epi16(lo,_mm_cvtsi32_si128(4*((i/2)%2)))&_mm256_set1_epi8(15)) |
                    _mm256_slli_epi16(_mm256_srl_epi16(hi,_mm_cvtsi32_si128(2*(i%4)))&_mm256_set1_epi8(3),4);
                V p=_mm256_maddubs_epi16(v,load(x+32*i));
                t[i]=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
            }
            d=_mm256_set1_ps(fp16(w+208));
        } else {
            V mask=_mm256_set1_epi8(15);
            for(int i=0;i<4;++i) {
                V v=load(w+16+32*i);
                V p=_mm256_maddubs_epi16(v&mask,load(x+64*i));
                V q=_mm256_maddubs_epi16(_mm256_srli_epi16(v,4)&mask,load(x+64*i+32));
                t[2*i]=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
                t[2*i+1]=_mm256_madd_epi16(q,_mm256_set1_epi16(1));
            }
            auto fields=_mm_loadu_si128((const __m128i*)w);
            auto low=_mm_srli_si128(fields,4);
            auto last=_mm_shuffle_epi32(fields,0xff);
            auto nib=_mm_unpacklo_epi32(last,_mm_srli_epi16(last,4));
            auto high=(_mm_set1_epi8(15)&nib)|(_mm_srli_epi16(low,2)&_mm_set1_epi8(48));
            auto meta=_mm_unpacklo_epi32(low&_mm_set1_epi8(63),high);
            d=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(meta))*_mm256_set1_ps(fp16(w));
            mn=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(meta,8)))*_mm256_set1_ps(fp16(w+2));
        }
        V first=groups(t[0],t[1],t[2],t[3]),last=groups(t[4],t[5],t[6],t[7]);
        V de=_mm256_permute2x128_si256(first,last,0x20);
        V od=_mm256_permute2x128_si256(first,last,0x31);
        if constexpr(Fmt==q6) {
            V sums=load(a.sum+16*k);
            V scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w+192)));
            auto low=[](V v){return _mm256_srai_epi32(_mm256_slli_epi32(v,16),16);};
            auto high=[](V v){return _mm256_srai_epi32(v,16);};
            auto center=[](V v,V s) {
                V bias=_mm256_slli_epi32(s,5);
                if constexpr(replay_borrow) return _mm256_sub_epi64(v,bias);
                return _mm256_sub_epi32(v,bias);
            };
            de=_mm256_mullo_epi32(center(de,low(sums)),low(scales));
            od=_mm256_mullo_epi32(center(od,high(sums)),high(scales));
        }
        F e=d*_mm256_cvtepi32_ps(de);
        F o=d*_mm256_cvtepi32_ps(od);
        if constexpr(Fmt==q4) {
            V sums=load(a.sum+16*k);
            e-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(sums,16),16));
            o-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(sums,16));
        }
        even=_mm256_fmadd_ps(e,scale,even);
        odd=_mm256_fmadd_ps(o,scale,odd);
    }
    auto reduce=[](F v) {
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z));
        return _mm_add_ss(z,_mm_movehdup_ps(z));
    };
    return _mm_cvtss_f32(_mm_add_ss(reduce(even),reduce(odd)));
}
// Share unpacked down weights over adjacent routed tokens.
template<int Fmt,int T>
static void down_tile(const Byte* w,const Hidden* h,float* y) {
    F even[T]={},odd[T]={};
    for(int k=0;k<2;++k,w+=Fmt/8) {
        V codes[8];
        F d,mn;
        if constexpr(Fmt==q6) {
            for(int i=0;i<8;++i) {
                V lo=load(w+64*(i/4)+32*(i%2));
                V hi=load(w+128+32*(i/4));
                codes[i]=(_mm256_srl_epi16(lo,_mm_cvtsi32_si128(4*((i/2)%2)))&_mm256_set1_epi8(15)) |
                    _mm256_slli_epi16(_mm256_srl_epi16(hi,_mm_cvtsi32_si128(2*(i%4)))&_mm256_set1_epi8(3),4);
            }
            d=_mm256_set1_ps(fp16(w+208));
        } else {
            for(int i=0;i<4;++i) {
                V v=load(w+16+32*i);
                codes[2*i]=v&_mm256_set1_epi8(15);
                codes[2*i+1]=_mm256_srli_epi16(v,4)&_mm256_set1_epi8(15);
            }
            auto fields=_mm_loadu_si128((const __m128i*)w);
            auto low=_mm_srli_si128(fields,4);
            auto last=_mm_shuffle_epi32(fields,0xff);
            auto nib=_mm_unpacklo_epi32(last,_mm_srli_epi16(last,4));
            auto high=(_mm_set1_epi8(15)&nib)|(_mm_srli_epi16(low,2)&_mm_set1_epi8(48));
            auto meta=_mm_unpacklo_epi32(low&_mm_set1_epi8(63),high);
            d=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(meta))*_mm256_set1_ps(fp16(w));
            mn=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(meta,8)))*_mm256_set1_ps(fp16(w+2));
        }
        for(int j=0;j<T;++j) {
            const auto& a=h[j];
            F scale=_mm256_loadu_ps(a.scale+8*k);
            V t[8];
            for(int i=0;i<8;++i) {
                V dot=_mm256_maddubs_epi16(codes[i],load(a.x+k*256+32*i));
                t[i]=_mm256_madd_epi16(dot,_mm256_set1_epi16(1));
            }
            V first=groups(t[0],t[1],t[2],t[3]),last=groups(t[4],t[5],t[6],t[7]);
            V de=_mm256_permute2x128_si256(first,last,0x20);
            V od=_mm256_permute2x128_si256(first,last,0x31);
            if constexpr(Fmt==q6) {
                V sums=load(a.sum+16*k);
                V scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w+192)));
                auto low=[](V v){return _mm256_srai_epi32(_mm256_slli_epi32(v,16),16);};
                auto high=[](V v){return _mm256_srai_epi32(v,16);};
                auto center=[](V v,V s) {
                    V bias=_mm256_slli_epi32(s,5);

                    return _mm256_sub_epi32(v,bias);
                };
                de=_mm256_mullo_epi32(center(de,low(sums)),low(scales));
                od=_mm256_mullo_epi32(center(od,high(sums)),high(scales));
            }
            F e=d*_mm256_cvtepi32_ps(de);
            F o=d*_mm256_cvtepi32_ps(od);
            if constexpr(Fmt==q4) {
                V sums=load(a.sum+16*k);
                e-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(sums,16),16));
                o-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(sums,16));
            }
            even[j]=_mm256_fmadd_ps(e,scale,even[j]);
            odd[j]=_mm256_fmadd_ps(o,scale,odd[j]);
        }
    }
    auto reduce=[](F v) {
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z));
        return _mm_add_ss(z,_mm_movehdup_ps(z));
    };
    for(int j=0;j<T;++j) y[j*n]=_mm_cvtss_f32(_mm_add_ss(reduce(even[j]),reduce(odd[j])));
}

template<int D,int T>
static void down_batch(const Byte* w,const Hidden* h,float* y,int width) {
    while(width>=T) {
        for(int r=0;r<n;++r) down_tile<D,T>(w+r*(D/4),h,y+r);
        width-=T; h+=T; y+=T*n;
    }
    if constexpr(T>1) if(width) down_batch<D,T/2>(w,h,y,width);
}
static F gate8(F g,F u) {
    auto splat=[](float x){ return _mm256_set1_ps(x); };
    F x=_mm256_max_ps(splat(-87.f),_mm256_or_ps(g,splat(-0.f)));
    F k=_mm256_round_ps(x*splat(1.4426950408889634f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    F r=_mm256_fmadd_ps(k,splat(-0.693145751953125f),x);
    r=_mm256_fmadd_ps(k,splat(-1.4286068203094172e-6f),r);
    F p=splat(1.f/40320);
    for(float c:{1.f/5040,1.f/720,1.f/120,1.f/24,1.f/6,.5f,1.f,1.f})
        p=_mm256_fmadd_ps(p,r,splat(c));
    V exponent=_mm256_add_epi32(_mm256_cvttps_epi32(k),_mm256_set1_epi32(127));
    F e=p*_mm256_castsi256_ps(_mm256_slli_epi32(exponent,23));
    F top=_mm256_blendv_ps(g,g*e,_mm256_cmp_ps(g,splat(0),_CMP_LT_OQ));
    return _mm256_div_ps(top,splat(1)+e)*u;
}
template<int G,int tile>
__attribute__((noinline)) static void route_cpu(Pair m,Route rt,const Activation* a,float* y) {
    // Adjacent tokens consume the same row before moving on.
    static_assert(rows%tile==0);
    for(int start=0;start<rows;start+=tile) {
        for(int t=0;t<rt.width;++t) {
            const auto& x=a[(rt.first+t)%tokens];
            for(int j=start;j<start+tile;j+=8) {
                alignas(32) float g[8],u[8];
                for(int r=0;r<8;++r) {
                    g[r]=projection<G>(m.g.at(rt.expert,j+r),x);
                    u[r]=projection<q8>(m.u.at(rt.expert,j+r),x);
                }
                _mm256_storeu_ps(y+t*rows+j,gate8(_mm256_load_ps(g),_mm256_load_ps(u)));
            }
        }
    }
}
