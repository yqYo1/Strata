#pragma once
#include <sycl/sycl.hpp>
#include <memory>

namespace row_prefill_trial {
struct Sweep;
using Resident=std::shared_ptr<uint8_t>;
Resident preload(sycl::queue&);
std::shared_ptr<Sweep> open(sycl::queue&,const Resident&,int64_t,int64_t,int64_t,int64_t,int64_t);
void bind_cache(Sweep&,const uint8_t* const*);
void before_buckets(Sweep&,int,const uint16_t*);
void begin(Sweep&,int,const uint16_t*);
void group(Sweep&,int,int,int,const int*,const int*,const int*,const float*,int*,float*,float*,float*);
void finish(Sweep&);
}
