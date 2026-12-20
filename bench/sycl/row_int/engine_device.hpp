#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>

namespace row_engine {
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
bool audit_join();
void decode_combine(sycl::queue&, int, const int*, const float*, const float*,
                    const float*, const float*, float*, const float*, const int*, const int*, void*);
bool verify(sycl::queue&,void*);
}
