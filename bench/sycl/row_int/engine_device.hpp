#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>

namespace row_engine {
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
bool verify(sycl::queue&,void*);
}

namespace strata::kernels {
void decode_wait_plan(const uint32_t*, uint32_t, void*, uint32_t*, int32_t*, const int32_t*, int);
void decode_test_plan(sycl::queue&);
void decode_publish_ordinal(const float*, const int32_t*, const int32_t*, int,
                            int64_t, int64_t, float*, int32_t*, uint32_t*, uint32_t, void*);
}
