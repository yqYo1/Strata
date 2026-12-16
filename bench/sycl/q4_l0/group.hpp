#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <stdexcept>

// Qwen4 prefill only. All allocations must be in the compute context.
namespace strata::qwen4_prefill_rows {
constexpr int E=256, K=8, block=256;
static_assert(sizeof(int)==4 && sizeof(float)==4);
// Per-tile counts, then exclusive tile offsets for every expert. Input
// indices are unique within a tile. The scatter uses one bit per lane.
inline void prefill_group(sycl::queue& q,int n,const int* ids,const float* weights,
                   int* hist,int* counts,int* tokens,float* scales) {
    int tiles=(n+block-1)/block;
    sycl::nd_range<1> grid{sycl::range<1>(tiles*block),sycl::range<1>(block)};
    q.submit([&](sycl::handler& h){
        sycl::local_accessor<int,1> bins(E,h);
        h.parallel_for(grid,[=](sycl::nd_item<1> it){
            int i=it.get_global_linear_id(),lane=it.get_local_linear_id();
            bins[lane]=0;
            it.barrier(sycl::access::fence_space::local_space);
            if(i<n) {
                int e=ids[i];
                if(unsigned(e)<E)
                    sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                        sycl::access::address_space::local_space>(bins[e]).fetch_add(1);
            }
            it.barrier(sycl::access::fence_space::local_space);
            hist[it.get_group_linear_id()*E+lane]=bins[lane];
        });
    });
    q.parallel_for(sycl::nd_range<1>(E*block,block),[=](sycl::nd_item<1> it){
        int e=it.get_group_linear_id(), lane=it.get_local_linear_id();
        int stride=(tiles+block-1)/block;
        int begin=lane*stride,end=sycl::min(tiles,begin+stride);
        int sum=0;
        for(int j=begin;j<end;++j) sum+=hist[j*E+e];
        int off=sycl::exclusive_scan_over_group(it.get_group(),sum,sycl::plus<int>());
        for(int j=begin;j<end;++j) {
            int t=hist[j*E+e];
            hist[j*E+e]=off;
            off+=t;
        }
        if(lane==block-1) counts[e]=off;
    });
    q.parallel_for(sycl::nd_range<1>(E,E),[=](sycl::nd_item<1> it){
        int e=it.get_local_linear_id();
        counts[E+e]=sycl::exclusive_scan_over_group(it.get_group(),counts[e],sycl::plus<int>());
    });
    q.submit([&](sycl::handler& h){
        sycl::local_accessor<unsigned,1> mask(8*E,h);
        h.parallel_for(grid,[=](sycl::nd_item<1> it){
            int i=it.get_global_linear_id(),lane=it.get_local_linear_id();
            for(int w=0;w<8;++w) mask[w*E+lane]=0;
            it.barrier(sycl::access::fence_space::local_space);
            int e=i<n?ids[i]:-1;
            unsigned bit=1u<<(lane%32);
            if(unsigned(e)<E)
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(mask[(lane/32)*E+e]).fetch_or(bit);
            it.barrier(sycl::access::fence_space::local_space);
            if(unsigned(e)>=E) return;
            int dest=counts[E+e]+hist[it.get_group_linear_id()*E+e];
            for(int w=0;w<lane/32;++w) dest+=sycl::popcount(mask[w*E+e]);
            dest+=sycl::popcount(mask[(lane/32)*E+e]&(bit-1));
            if(unsigned(dest)<unsigned(n)) {
                tokens[dest]=i/K;
                scales[dest]=weights[i];
            }
        });
    });
}

inline size_t scratch_bytes(int n) {
    if(n<=0 || n>65536*K || n%K) throw std::invalid_argument("Qwen4 prefill rows");
    return size_t((n+block-1)/block*E+2*E+2*n)*sizeof(int);
}

// A single disjoint scratch region holds the histogram, offsets and
// sorted rows until the two final device copies have consumed them.
inline void prefill_reuse_bank(sycl::queue& q,int n,int* ids,float* weights,
                               void* storage,size_t bytes,int* host_counts) {
    if(!q.is_in_order() || !ids || !weights || !storage || !host_counts ||
       reinterpret_cast<uintptr_t>(storage)%alignof(int) || bytes<scratch_bytes(n))
        throw std::invalid_argument("Qwen4 prefill row workspace");
    auto* hist=static_cast<int*>(storage);
    auto* counts=hist+(n+block-1)/block*E;
    auto* tokens=counts+2*E;
    auto* scales=reinterpret_cast<float*>(tokens+n);
    prefill_group(q,n,ids,weights,hist,counts,tokens,scales);
    q.memcpy(ids,tokens,n*sizeof(int));
    q.memcpy(weights,scales,n*sizeof(float));
    q.memcpy(host_counts,counts,E*sizeof(int)).wait_and_throw();
    int total=0;
    for(int e=0;e<E;++e) {
        if(unsigned(host_counts[e])>unsigned(n-total))
            throw std::runtime_error("Qwen4 prefill count overflow");
        total+=host_counts[e];
    }
    if(total!=n) throw std::runtime_error("Qwen4 prefill invalid route");
}
} // namespace strata::qwen4_prefill_rows
