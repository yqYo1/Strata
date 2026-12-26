// Decode-only experiments for the 6-bit expert Down projection.
// Advance across one 32-element quantization block in four 8-lane groups.
// The layout and activation permutation match decode::project<true,true>.
namespace strata::sycl_backend::qwen4_row::decode::down_trial {
template<int rows, unsigned arm>
inline void decode_down(const Projection& p, Workspace& w, float* y, const int8_t* x, const float* step) {
    static_assert(rows == 1 || rows == 2);
    static_assert(arm > 0 && arm < 4);
    constexpr bool pair = arm & 1, shuf = arm & 2;
    const int k = p.k;
    alignas(64) int a[rows*2048/4], sums[rows*2048/32];
    for (int t=0; t<rows*k/32; ++t) {
        auto z=_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x+t*32));
        auto order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                    0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
        _mm256_store_si256(reinterpret_cast<__m256i*>(a+8*t),_mm256_shuffle_epi8(z,order));
        auto sum=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1),z),_mm256_set1_epi16(1));
        auto v=_mm_add_epi32(_mm256_castsi256_si128(sum),_mm256_extracti128_si256(sum,1));
        v=_mm_add_epi32(v,_mm_srli_si128(v,8));
        sums[t]=_mm_cvtsi128_si32(_mm_add_epi32(v,_mm_srli_si128(v,4)));
    }
    for (int r=0;r<p.n;r+=8) {
        V acc[rows]={};
        for (int t=0;t<k/32;++t) {
            int block=(r/16)*(k/32)+t, lane=r%16;
            V tag=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.tags+16*block+lane)));
            V gain=_mm256_srli_epi32(tag,3);
            V bias=((tag&fill(7))^fill(4))-fill(4);
            V dot[rows]={};
            for (int j=0;j<4;++j) {
                V code=load(p.low+block*64+j*16+lane);
                V u=code&fill(0x0f0f0f0f);
                V v=_mm256_srli_epi32(code,4)&fill(0x0f0f0f0f);
                V hi=load(p.high+block*32+j/2*16+lane)^fill(0xaaaaaaaa);
                if constexpr(shuf) {
                    // Duplicate low (or high) two bytes in each word. Align the
                    // four nibbles in bits 4..7 of the four bytes respectively.
                    const V stride=_mm256_setr_epi32(0,0x04040404,0x08080808,0x0c0c0c0c,
                                                      0,0x04040404,0x08080808,0x0c0c0c0c);
                    const V lanes=fill(0x01010000+(j&1)*0x02020202)+stride;
                    V dup=_mm256_shuffle_epi8(hi,lanes);
                    V h=(dup&fill(0xf000f000))|(_mm256_slli_epi32(dup,4)&fill(0x00f000f0));
                    u|=h&fill(0x30303030);
                    v|=_mm256_srli_epi32(h,2)&fill(0x30303030);
                } else {
                    if (j&1) hi=_mm256_srli_epi32(hi,16);
                    else hi&=fill(0xffff);
                    hi=(hi|_mm256_slli_epi32(hi,8))&fill(0x00ff00ff);
                    hi=(hi|_mm256_slli_epi32(hi,4))&fill(0x0f0f0f0f);
                    u|=_mm256_slli_epi32(hi&fill(0x03030303),4);
                    v|=_mm256_slli_epi32(hi&fill(0x0c0c0c0c),2);
                }
                for (int m=0;m<rows;++m) {
                    const int at=m*k/4+8*t+2*j;
                    if constexpr(pair) {
                        // At most four products before widening. For all A8,
                        // 4*63*[-128,127] = [-32256,32004]. Doubling is in i32.
                        const auto e=_mm256_maddubs_epi16(u,fill(a[at]));
                        const auto o=_mm256_maddubs_epi16(v,fill(a[at+1]));
                        const auto both=_mm256_add_epi16(e,o);
                        const V twice=_mm256_madd_epi16(both,_mm256_set1_epi16(2));
                        dot[m]+=twice;
                    } else {
                        dot[m]+=dot4(u,a[at])+dot4(v,a[at+1]);
                    }
                }
            }
            const V offset=fill(63)+_mm256_slli_epi32(bias,2);
            for (int m=0;m<rows;++m) {
                const V doubled=pair ? dot[m] : dot[m]+dot[m];
                acc[m]+=_mm256_mullo_epi32(gain,doubled-_mm256_mullo_epi32(offset,fill(sums[m*(k/32)+t])));
            }
        }
        for (int m=0;m<rows;++m)
            _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(w.dot+p.n*m+r),acc[m]);
    }
    for (int m=0;m<rows;++m) decode_finish(p.n,w.dot+p.n*m,p.unit,step[m],y+p.n*m);
}
}
