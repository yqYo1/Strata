// Exact GGML single-token IQ dot products with Zen 3 loop expansion choices.
// Adapted from ggml/src/ggml-cpu/arch/x86/quants.c, AVX2 branches.
// Copyright (c) 2023-2026 The ggml authors; MIT, see third_party/ggml/LICENSE.
// Keep the original integer lanes, FMA order and horizontal float reduction.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#if defined(__clang__) && (defined(__znver3__) || defined(__znver3))
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <assert.h>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#define GGML_RESTRICT __restrict
#define UNUSED(x) (void)(x)
#define GGML_CPU_FP16_TO_FP32(h) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)(h))))
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256i get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};
namespace strata::kernels::cpu {
namespace {
__attribute__((noinline)) void iq3xxs_dot(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = static_cast<const block_iq3_xxs *>(vx);
    const block_q8_K    * GGML_RESTRICT y = static_cast<const block_q8_K *>(vy);

    const int nb = n / QK_K;



    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[2];

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        #pragma clang loop unroll_count(2)
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.25f * hsum_float_8(accumf);

}

// Main-authored pair scheduling of the GGML IQ3_XXS arithmetic above. Decode
// packed bytes with memcpy so neither scale/sign loads nor padded rows assume
// an unaligned typed object. Only the activation is shared between gate/up.
static inline __m256i iq3xxs_pair_chunk(const uint8_t* block, int p, __m256i q8) {
    const auto* q3 = block + offsetof(block_iq3_xxs, qs) + 8 * p;
    uint32_t gas;
    std::memcpy(&gas, block + offsetof(block_iq3_xxs, qs) + QK_K / 4 + 4 * p, sizeof gas);
    const auto grid = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]],
        iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]], iq3xxs_grid[q3[3]],
        iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
    const auto sign = [&](unsigned shift) {
        int64_t value;
        std::memcpy(&value, keven_signs_q2xs + 8 * ((gas >> shift) & 127), sizeof value);
        return value;
    };
    const auto signs = _mm256_set_epi64x(sign(21), sign(14), sign(7), sign(0));
    const auto dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8, signs));
    return _mm256_madd_epi16(dot, _mm256_set1_epi16(2 * (gas >> 28) + 1));
}

__attribute__((noinline)) void iq3xxs_pair_dot(const uint8_t* GGML_RESTRICT g,
    const uint8_t* GGML_RESTRICT u, const uint8_t* GGML_RESTRICT activation,
    float& gout, float& uout) {
    __m256 ga = _mm256_setzero_ps(), ua = _mm256_setzero_ps();
    for (int b = 0; b < 10; ++b) {
        const auto* gb = g + b * sizeof(block_iq3_xxs);
        const auto* ub = u + b * sizeof(block_iq3_xxs);
        const auto* ab = activation + b * sizeof(block_q8_K);
        __m256i gi = _mm256_setzero_si256(), ui = _mm256_setzero_si256();
        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                ab + offsetof(block_q8_K, qs) + 32 * p));
            gi = _mm256_add_epi32(gi, iq3xxs_pair_chunk(gb, p, a));
            ui = _mm256_add_epi32(ui, iq3xxs_pair_chunk(ub, p, a));
        }
        // Combining the two integer streams is exact: even with |q8|=128,
        // each lane is bounded by8*4*62*128*31=7872512, below INT32_MAX.
        // Keep GGML's per-block FMA order and its final horizontal float tree.
        uint16_t gd, ud;
        float ad;
        std::memcpy(&gd, gb + offsetof(block_iq3_xxs, d), sizeof gd);
        std::memcpy(&ud, ub + offsetof(block_iq3_xxs, d), sizeof ud);
        std::memcpy(&ad, ab + offsetof(block_q8_K, d), sizeof ad);
        ga = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(gd) * ad),
            _mm256_cvtepi32_ps(gi), ga);
        ua = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(ud) * ad),
            _mm256_cvtepi32_ps(ui), ua);
    }
    gout = .25f * hsum_float_8(ga);
    uout = .25f * hsum_float_8(ua);
    _mm256_zeroupper();
}
__attribute__((noinline)) void iq2s_dot(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = static_cast<const block_iq2_s *>(vx);
    const block_q8_K  * GGML_RESTRICT y = static_cast<const block_q8_K *>(vy);

    const int nb = n / QK_K;



   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    uint64_t aux64;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)(x[i].qs + QK_K/8);
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), m4), 1), m1);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales8); // 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        #pragma clang loop unroll_count(4)
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                   iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)],
                                                   iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                   iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                   iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)],
                                                   iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                   iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
            qs += 8;

            __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1); // blocks 2*ib32+0, 2*ib32+1
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2); // blocks 2*ib32+2, 2*ib32+3

            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+0)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

}

// Main-authored IQ3_S gate/up scheduling from the GGML arithmetic below and
// this project's independent IQ3_XXS pair. Read packed metadata as bytes;
// activation loads and masks are shared, while each weight stream stays packed.
static inline __m256i iq3s_pair_chunk(const uint8_t* block, int p, __m256i q8,
                                    __m256i mask1, __m256i mask2) {
    const auto* qs = block + offsetof(block_iq3_s, qs) + 8 * p;
    const unsigned high = block[offsetof(block_iq3_s, qh) + p];
    const auto grid = _mm256_set_epi32(
        iq3s_grid[qs[7] | (((high >> 7) & 1) << 8)],
        iq3s_grid[qs[6] | (((high >> 6) & 1) << 8)],
        iq3s_grid[qs[5] | (((high >> 5) & 1) << 8)],
        iq3s_grid[qs[4] | (((high >> 4) & 1) << 8)],
        iq3s_grid[qs[3] | (((high >> 3) & 1) << 8)],
        iq3s_grid[qs[2] | (((high >> 2) & 1) << 8)],
        iq3s_grid[qs[1] | (((high >> 1) & 1) << 8)],
        iq3s_grid[qs[0] | (((high >> 0) & 1) << 8)]);
    int32_t signs;
    std::memcpy(&signs, block + offsetof(block_iq3_s, signs) + 4 * p, sizeof signs);
    const auto bits = _mm256_and_si256(
        _mm256_shuffle_epi8(_mm256_set1_epi32(signs), mask1), mask2);
    const auto negative = _mm256_cmpeq_epi8(bits, mask2);
    const auto signed_q8 = _mm256_sub_epi8(_mm256_xor_si256(negative, q8), negative);
    const unsigned scale = (block[offsetof(block_iq3_s, scales) + p / 2]
        >> (4 * (p & 1))) & 15;
    return _mm256_madd_epi16(_mm256_maddubs_epi16(grid, signed_q8),
                            _mm256_set1_epi16(2 * scale + 1));
}

__attribute__((noinline)) void iq3s_pair_dot(const uint8_t* GGML_RESTRICT g,
    const uint8_t* GGML_RESTRICT u, const uint8_t* GGML_RESTRICT activation,
    float& gout, float& uout) {
    static const uint8_t sign_masks[32] = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const auto mask1 = _mm256_set_epi64x(0x0303030303030303LL,
        0x0202020202020202LL, 0x0101010101010101LL, 0);
    const auto mask2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_masks));
    __m256 ga = _mm256_setzero_ps(), ua = _mm256_setzero_ps();
    for (int b = 0; b < 10; ++b) {
        const auto* gb = g + b * sizeof(block_iq3_s);
        const auto* ub = u + b * sizeof(block_iq3_s);
        const auto* ab = activation + b * sizeof(block_q8_K);
        __m256i gi = _mm256_setzero_si256(), ui = _mm256_setzero_si256();
        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                ab + offsetof(block_q8_K, qs) + 32 * p));
            gi = _mm256_add_epi32(gi, iq3s_pair_chunk(gb, p, a, mask1, mask2));
            ui = _mm256_add_epi32(ui, iq3s_pair_chunk(ub, p, a, mask1, mask2));
        }
        // iq3s_grid bytes are <=15. A pair of products fits int16 (3840),
        // and each int32 lane is bounded by8*4*15*128*31=1904640.
        // Integer regrouping is exact; retain each output's block FMA order.
        uint16_t gd, ud;
        float ad;
        std::memcpy(&gd, gb + offsetof(block_iq3_s, d), sizeof gd);
        std::memcpy(&ud, ub + offsetof(block_iq3_s, d), sizeof ud);
        std::memcpy(&ad, ab + offsetof(block_q8_K, d), sizeof ad);
        ga = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(gd) * ad),
            _mm256_cvtepi32_ps(gi), ga);
        ua = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(ud) * ad),
            _mm256_cvtepi32_ps(ui), ua);
    }
    gout = hsum_float_8(ga);
    uout = hsum_float_8(ua);
    _mm256_zeroupper();
}

__attribute__((noinline)) void iq3s_dot(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = static_cast<const block_iq3_s *>(vx);
    const block_q8_K  * GGML_RESTRICT y = static_cast<const block_q8_K *>(vy);

    const int nb = n / QK_K;



   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi32(
                iq3s_grid[qs[7] | (((qh[ib32+0] >> 7) & 1) << 8)],
                iq3s_grid[qs[6] | (((qh[ib32+0] >> 6) & 1) << 8)],
                iq3s_grid[qs[5] | (((qh[ib32+0] >> 5) & 1) << 8)],
                iq3s_grid[qs[4] | (((qh[ib32+0] >> 4) & 1) << 8)],
                iq3s_grid[qs[3] | (((qh[ib32+0] >> 3) & 1) << 8)],
                iq3s_grid[qs[2] | (((qh[ib32+0] >> 2) & 1) << 8)],
                iq3s_grid[qs[1] | (((qh[ib32+0] >> 1) & 1) << 8)],
                iq3s_grid[qs[0] | (((qh[ib32+0] >> 0) & 1) << 8)]);
            const __m256i q2_2 = _mm256_set_epi32(
                iq3s_grid[qs[15] | (((qh[ib32+1] >> 7) & 1) << 8)],
                iq3s_grid[qs[14] | (((qh[ib32+1] >> 6) & 1) << 8)],
                iq3s_grid[qs[13] | (((qh[ib32+1] >> 5) & 1) << 8)],
                iq3s_grid[qs[12] | (((qh[ib32+1] >> 4) & 1) << 8)],
                iq3s_grid[qs[11] | (((qh[ib32+1] >> 3) & 1) << 8)],
                iq3s_grid[qs[10] | (((qh[ib32+1] >> 2) & 1) << 8)],
                iq3s_grid[qs[9] | (((qh[ib32+1] >> 1) & 1) << 8)],
                iq3s_grid[qs[8] | (((qh[ib32+1] >> 0) & 1) << 8)]);
            qs += 16;
            // Each 32-weight group has four packed sign bytes. Read both
            // groups as bytes without aliasing the array as integer objects.
            int32_t sign_words[2];
            std::memcpy(sign_words, signs, sizeof sign_words);
            signs += sizeof sign_words;
            __m256i aux256 = _mm256_set1_epi32(sign_words[0]);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(sign_words[1]);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = x[i].scales[ib32/2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32/2] >>  4;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = hsum_float_8(accumf);

}

constexpr int iq4nl_down_blocks = 640 / QK4_NL;
constexpr size_t iq4nl_down_stride = iq4nl_down_blocks * sizeof(block_iq4_nl);
static_assert(QK4_NL == QK8_0 && iq4nl_down_blocks % 2 == 0);

template<int Rows>
void iq4nl_decode_dot_group(const uint8_t* weights, const uint8_t* activation, float* out) {
    const auto levels = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const auto nibble_mask = _mm_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    __m256 even[Rows]{}, odd[Rows]{};

    const auto accumulate = [&](int block, __m256 (&sum)[Rows]) {
        const auto* a = activation + block * sizeof(block_q8_0);
        const auto q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + offsetof(block_q8_0, qs)));
        uint16_t ascale;
        std::memcpy(&ascale, a + offsetof(block_q8_0, d), sizeof ascale);
        const float da = GGML_CPU_FP16_TO_FP32(ascale);
        #pragma clang loop unroll(full)
        for (int r = 0; r < Rows; ++r) {
            const auto* w = weights + r * iq4nl_down_stride + block * sizeof(block_iq4_nl);
            const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + offsetof(block_iq4_nl, qs)));
            const auto lo = _mm_shuffle_epi8(levels, _mm_and_si128(bits, nibble_mask));
            const auto hi = _mm_shuffle_epi8(levels, _mm_and_si128(_mm_srli_epi16(bits, 4), nibble_mask));
            const auto q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const auto pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(q4, q4), _mm256_sign_epi8(q8, q4));
            const auto products = _mm256_madd_epi16(pairs, ones);
            uint16_t wscale;
            std::memcpy(&wscale, w + offsetof(block_iq4_nl, d), sizeof wscale);
            const auto scale = _mm256_set1_ps(da * GGML_CPU_FP16_TO_FP32(wscale));
            sum[r] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(products), sum[r]);
        }
    };

    // Match the even/odd FMA chains and horizontal reduction of GGML's
    // x86 IQ4_NL/Q8_0 dot. Each row keeps its original operation order.
    for (int block = 0; block < iq4nl_down_blocks; block += 2) {
        accumulate(block, even);
        accumulate(block + 1, odd);
    }
    for (int r = 0; r < Rows; ++r)
        out[r] = hsum_float_8(_mm256_add_ps(even[r], odd[r]));
}

} // namespace

bool iq4nl_decode_pair_down_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                                float* out, int r0, int r1) {
    constexpr int rows = 2560;
    if (f.d_type != 20 || f.d_act != 8 || f.n_embd != rows || f.n_ff != 640 ||
        f.d_row != iq4nl_down_stride || f.h_bytes != iq4nl_down_blocks * sizeof(block_q8_0) ||
        f.down_off > f.bytes || rows * iq4nl_down_stride > f.bytes - f.down_off ||
        !blob || !act || !out || r0 < 0 || r1 < r0 || r1 > rows)
        return false;

    const auto* weights = blob + f.down_off;
    const auto* activation = static_cast<const uint8_t*>(act);
    int r = r0;
    for (; r + 1 < r1; r += 2)
        iq4nl_decode_dot_group<2>(weights + r * iq4nl_down_stride, activation, out + r);
    if (r < r1)
        iq4nl_decode_dot_group<1>(weights + r * iq4nl_down_stride, activation, out + r);
    _mm256_zeroupper();
    return true;
}

bool iq3xxs_pair_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                        float* ff, int r0, int r1) {
    constexpr size_t rows = 640, blocks = 10;
    if (f.gu_type != 18 || f.gu_act != 15 || f.n_embd != 2560 || f.n_ff != 640 ||
        !blob || !act || !ff || r0 < 0 || r1 < r0 || r1 > 640 ||
        f.gu_row < blocks * sizeof(block_iq3_xxs) ||
        f.act_bytes != blocks * sizeof(block_q8_K) || f.gu_row > f.bytes / rows)
        return false;
    const size_t gate_bytes = rows * f.gu_row;
    if (f.up_off < gate_bytes || f.up_off > f.bytes || gate_bytes > f.bytes - f.up_off ||
        f.down_off < f.up_off + gate_bytes || f.down_off > f.bytes)
        return false;
    const auto w = reinterpret_cast<uintptr_t>(blob), a = reinterpret_cast<uintptr_t>(act),
               o = reinterpret_cast<uintptr_t>(ff);
    constexpr size_t output_bytes = rows * sizeof(float);
    const auto max = std::numeric_limits<uintptr_t>::max();
    if (f.bytes > max - w || f.act_bytes > max - a || output_bytes > max - o ||
        o % alignof(float) || (w < a + f.act_bytes && a < w + f.bytes) ||
        (w < o + output_bytes && o < w + f.bytes) ||
        (a < o + output_bytes && o < a + f.act_bytes))
        return false;
    const auto* activation = static_cast<const uint8_t*>(act);
    for (int r = r0; r < r1; ++r) {
        const auto* g = blob + size_t(r) * f.gu_row;
        float gv, uv;
        iq3xxs_pair_dot(g, g + f.up_off, activation, gv, uv);
        ff[r] = (gv / (1.f + std::exp(-gv))) * uv;
    }
    return true;
}

bool iq3s_pair_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                      float* ff, int r0, int r1) {
    constexpr size_t rows = 640, blocks = 10;
    if (f.gu_type != 21 || f.gu_act != 15 || f.n_embd != 2560 || f.n_ff != 640 ||
        !blob || !act || !ff || r0 < 0 || r1 < r0 || r1 > 640 ||
        f.gu_row < blocks * sizeof(block_iq3_s) ||
        f.act_bytes != blocks * sizeof(block_q8_K) || f.gu_row > f.bytes / rows)
        return false;
    const size_t gate_bytes = rows * f.gu_row;
    if (f.up_off < gate_bytes || f.up_off > f.bytes || gate_bytes > f.bytes - f.up_off ||
        f.down_off < f.up_off + gate_bytes || f.down_off > f.bytes)
        return false;
    const auto w = reinterpret_cast<uintptr_t>(blob), a = reinterpret_cast<uintptr_t>(act),
               o = reinterpret_cast<uintptr_t>(ff);
    constexpr size_t output_bytes = rows * sizeof(float);
    const auto max = std::numeric_limits<uintptr_t>::max();
    if (f.bytes > max - w || f.act_bytes > max - a || output_bytes > max - o ||
        o % alignof(float) || (w < a + f.act_bytes && a < w + f.bytes) ||
        (w < o + output_bytes && o < w + f.bytes) ||
        (a < o + output_bytes && o < a + f.act_bytes))
        return false;
    const auto* activation = static_cast<const uint8_t*>(act);
    for (int r = r0; r < r1; ++r) {
        const auto* g = blob + size_t(r) * f.gu_row;
        float gv, uv;
        iq3s_pair_dot(g, g + f.up_off, activation, gv, uv);
        ff[r] = (gv / (1.f + std::exp(-gv))) * uv;
    }
    return true;
}

bool iq256_single_gu_rows(int type, const uint8_t* blob, size_t row, size_t up_off,
                          int n, const void* act, float* ff, int r0, int r1) {
    if (type != 18 && type != 21 && type != 22) return false;
    const auto dot = type == 18 ? iq3xxs_dot : type == 21 ? iq3s_dot : iq2s_dot;
    for (int r = r0; r < r1; ++r) {
        const auto* gate = blob + size_t(r) * row;
        float g = 0.f, u = 0.f;
        dot(n, &g, 0, gate, 0, act, 0, 1);
        dot(n, &u, 0, gate + up_off, 0, act, 0, 1);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    return true;
}
} // namespace strata::kernels::cpu
#else
namespace strata::kernels::cpu {
bool iq4nl_decode_pair_down_rows(const NativeFmt&, const uint8_t*, const void*, float*, int, int) {
    return false;
}
bool iq3xxs_pair_gu_rows(const NativeFmt&, const uint8_t*, const void*, float*, int, int) {
    return false;
}
bool iq3s_pair_gu_rows(const NativeFmt&, const uint8_t*, const void*, float*, int, int) {
    return false;
}
bool iq256_single_gu_rows(int, const uint8_t*, size_t, size_t, int, const void*, float*, int, int) {
    return false;
}
} // namespace strata::kernels::cpu
#endif
