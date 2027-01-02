// TG publication of the resident path's existing A8 input. Preserve G25's
// resident predicate and uncached sequence protocol. No next layer may
// reuse wire until the host has copied the current generation.
#pragma once
#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include "strata/sycl_doorbell.hpp"

namespace row_tg::a8 {
namespace dev = strata::sycl_backend::qwen4_row::decode;
using Input = dev::Packed<2048>;
constexpr int Words = 514;
static_assert(sizeof(Input) == 584*4 && sizeof(int) == 4);

// Device input layout retains the integer sums. The CPU AVX2 projection
// reconstructs those sums, and needs only 512 code words, step and status.
template<bool compact>
inline void publish(sycl::queue& q,int t,const float* x,const Input* prepared,
                    const int32_t* ids,const int32_t* resident,
                    float* wire,int32_t* host_ids,uint32_t* seq) {
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range(1,1,1024),sycl::range(1,1,1024)),
                       props,[=](sycl::nd_item<3> it) {
            int lane=int(it.get_local_id(2));
            bool miss=false;
            if(lane<8*t) {
                const int id=ids[lane];
                strata::sys_store_mapped(host_ids+lane,id);
                miss=id<0 || id>=256 || resident[id]<0;
            }
            it.barrier();
            if(sycl::any_of_group(it.get_group(),miss)) {
                for(int j=lane;j<t*(compact?Words:2048);j+=1024) {
                    float data;
                    if constexpr(compact) {
                        const Input& row=prepared[j/Words];
                        int p=j%Words;
                        if(p<512) data=sycl::bit_cast<float>(row.a[p]);
                        else if(p==512) data=row.step;
                        else data=sycl::bit_cast<float>(row.invalid);
                    } else data=x[j];
                    strata::sys_store_mapped(wire+j,data);
                }
            }
            sycl::atomic_fence(sycl::memory_order::seq_cst,sycl::memory_scope::system);
            it.barrier();
            if(!lane) {
                uint32_t epoch=strata::sys_load(seq)+1u;
                strata::sys_store(seq+2+2*(epoch%4),0u);
                strata::sys_store(seq+1+2*(epoch%4),epoch);
                sycl::atomic_fence(sycl::memory_order::seq_cst,sycl::memory_scope::system);
                strata::sys_store(seq,epoch);
            }
        });
    });
}
}  // namespace row_tg::a8
