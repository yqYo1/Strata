#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>
#include "strata/kernels/qsa_select.hpp"

namespace row_engine {
int32_t* decode_selection_check(void*);
unsigned* decode_status(void*);
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
bool verify(sycl::queue&,void*);
}

namespace strata::kernels {
void decode_select_short(const float*,const int32_t*,int64_t,int64_t,int64_t,const QsaShapes&,
                         int32_t*,void*,int32_t*,unsigned*);
void decode_publish_ordinal(const float*, const int32_t*, const int32_t*, int,
                            int64_t, int64_t, float*, int32_t*, uint32_t*, uint32_t, void*);
}
