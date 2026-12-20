#pragma once
#include "engine_host.hpp"
#include <sycl/sycl.hpp>

namespace row_engine {
size_t scratch_bytes();
void init(sycl::queue&,void*);
void decode_prepare_input(sycl::queue&,int,int,const float*,void*);
void grouped(sycl::queue&,int,int,const unsigned long long*,const int*,const int*,
             const int*,const int*,bool,const float*,void*,float*,bool);
bool verify(sycl::queue&,void*);
}
