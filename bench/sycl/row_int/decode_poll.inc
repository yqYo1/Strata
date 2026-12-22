
namespace strata::kernels {
// Same single lane, bounds, system operations and fence as wait_flag_ge.
// Count failed predicate evaluations, not elapsed cycles.
void decode_poll(const uint32_t* flag,uint32_t value,void* stream,uint32_t* rec,
                 uint32_t site,unsigned* counters,const int32_t* hits) {
    auto* queue=strata::q_of(stream);
    const uint32_t limit=strata::spin_max(*queue);
    queue->parallel_for<class DecodePoll>(
        sycl::nd_range<3>(sycl::range(1,1,1),sycl::range(1,1,1)),
        [=](sycl::nd_item<3>) {
            unsigned retries=0;
            strata::core::bounded_wait(flag,limit,rec,site,value,WaitLoad{},WaitStore{},WaitPause{},
                [&](uint32_t v) {
                    retries+=v<value;
                    return v>=value;
                });
            sycl::atomic_fence(sycl::memory_order::acq_rel,sycl::memory_scope::system);
            if (hits) {
                counters[1]=retries;
                counters[2]=*hits;
                ++counters[3];
            } else {
                counters[0]=retries;
                ++counters[3];
            }
        });
    check("decode_poll");
}
}
