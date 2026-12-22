#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>

namespace row_engine {
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
bool decode_observe(int);
unsigned* decode_counts(void*,int);
bool verify(sycl::queue&,void*,int);
}

namespace strata::kernels {
void decode_poll(const uint32_t*,uint32_t,void*,uint32_t*,uint32_t,unsigned*,const int32_t*);
void decode_publish_ordinal(const float*, const int32_t*, const int32_t*, int,
                            int64_t, int64_t, float*, int32_t*, uint32_t*, uint32_t, void*);
}
