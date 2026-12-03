// include/strata/kernels/cpu/iq_avx2.hpp - AVX-2 multi-token dot products for the i-quant expert
// formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) against Q8_K activations (ggml's block_q8_K).
//
// The AVX-512 kernel's scheme on the CPUs without it (AMD Zen 2/3, Intel Core 12th-14th gen): the weights of a
// 32-value chunk are decoded once per verify window and every token applies them with five instructions.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

struct NativeFmt;

// Experimental single-token IQ3_XXS/IQ3_S/IQ2_S gate/up, matching GGML's float tree.
// Returns false without writing for other formats or compiler/CPU targets.
bool iq256_single_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off,
                          int n, const void* act, float* ff, int r0, int r1);

// Experimental IQ3_XXS NT1 component for H2560/FF640. Shares activation loads
// between gate/up without expanded weights or a different floating-point tree.
// Decode-only opt-in via STRATA_IQ3_PAIR; model qualification pending.
// Invalid layouts return false
// without writing; the whole640-float output must not alias weights/activation.
bool iq3xxs_pair_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                        float* ff, int r0, int r1);

// Experimental IQ3_S counterpart with the same H2560/FF640 and nonaliasing
// contract. Direct component only; no production dispatcher selects it yet.
bool iq3s_pair_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                      float* ff, int r0, int r1);

// Direct decode component for one Q8_0 activation and two IQ4_NL output rows
// at a time. Requires packed H2560/FF640 weights and a separate H2560 output.
// Returns false without writing for unsupported layouts or compiler targets.
bool iq4nl_decode_pair_down_rows(const NativeFmt& f, const uint8_t* blob, const void* act,
                                float* out, int r0, int r1);

bool iq256_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void iq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void iq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// out[t][r] = w_r . h[t] for IQ4_NL (type 20) rows against Q8_0 activations (ggml's block_q8_0).
/// IQ4_NL is a 32-value-block format, so this does not go through iq256_rows (QK_K blocks, Q8_K acts).
void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                        float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
