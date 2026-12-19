#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>

namespace row_engine {
size_t scratch_bytes();
void init(sycl::queue&,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*);
void decode_publish(sycl::queue&,void*,unsigned*);
bool verify(sycl::queue&,void*,unsigned*);
}
