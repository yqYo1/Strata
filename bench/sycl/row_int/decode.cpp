// External entrypoints keep diagnostic callers and the AVX2 object separate.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
namespace cpu = strata::sycl_backend::qwen4_row::decode;

void decode_cpu(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                const uint8_t* meta,const int8_t* a,int32_t* out) {
    cpu::decode_cpu(bits, k, n, lo, hi, meta, a, out);
}

void decode_packed(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                   const uint8_t* meta,const int8_t* a,int32_t* out) {
    cpu::decode_packed(bits, k, n, lo, hi, meta, a, out);
}

void decode_finish(int n,const int32_t* raw,const uint16_t* scale,float step,float* out) {
    cpu::decode_finish(n, raw, scale, step, out);
}


void decode_handoff(int n,const float* gate,const float* up,float* out) {
    cpu::decode_handoff(n, gate, up, out);
}

void decode_four(int bits,int k,int n,const uint32_t* lo,const uint32_t* hi,
                 const uint8_t* meta,const int8_t* a,int32_t* out) {
    cpu::decode_four(bits, k, n, lo, hi, meta, a, out);
}

void decode_prepare(int k,const float* x,const float* sign,float norm,float* rotated,
                    int8_t* a,float* step) {
    cpu::decode_prepare(k,x,sign,norm,rotated,a,step);
}
