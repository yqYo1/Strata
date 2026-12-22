#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>
#include "strata/kernels/qsa_decode_attn.hpp"

namespace row_engine {
float* decode_check(void*);
unsigned* decode_status(void*);
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
bool verify(sycl::queue&,void*);
}

namespace strata::kernels {
void decode_short_attention(const float*,const QsaAttnPools&,const int32_t*,const int32_t*,
                            int64_t,const QsaShapes&,float*,float*,int64_t,void*,float*,unsigned*);
void decode_publish_ordinal(const float*, const int32_t*, const int32_t*, int,
                            int64_t, int64_t, float*, int32_t*, uint32_t*, uint32_t, void*);
}
