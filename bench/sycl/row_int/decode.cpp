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
