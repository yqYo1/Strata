
// Private serial verifier only. Reuse the existing Niko register selector
// with a bound derived from the captured allocation, never from prompt size.
namespace strata::kernels {
void decode_select_short(const float* scores,const int32_t* steps,int64_t nq,
                         int64_t stride,int64_t cap,const QsaShapes& shape,
                         int32_t* ids,void* stream,int32_t* reference,unsigned* bad) {
    constexpr int per=17;
    static const bool narrow=[] {
        auto v=std::getenv("STRATA_ROW_SELECT17");
        if(!v) return false;
        if((*v!='0' && *v!='1') || v[1]) throw std::logic_error("decode selector");
        return *v=='1';
    }();
    if((nq!=2 && nq!=3) || stride<=0 || stride>TK_T*per || shape.idx_block!=R ||
       cap!=qsa_selection_width(kTopkMaxCells,shape) || cap>2051) {
        qsa_block_topk(scores,steps,nq,stride,cap,shape,ids,stream);
        return;
    }
    auto* queue=strata::q_of(stream);
    auto small=[&](int32_t* target) {
        queue->parallel_for<class DecodeShortTopK17>(
            sycl::nd_range<3>({1,1,size_t(nq)*TK_T},{1,1,TK_T}),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                block_topk_reg_kernel<per>(scores,steps,stride,cap,target);
            });
    };
    if(narrow) small(ids);
    else qsa_block_topk(scores,steps,nq,stride,cap,shape,ids,stream);
    if(!reference) return;
    if(narrow) qsa_block_topk(scores,steps,nq,stride,cap,shape,reference,stream);
    else small(reference);
    std::fprintf(stderr,"ROWSELECT %d %lld %lld %lld\n",int(narrow),(long long)nq,
                 (long long)stride,(long long)cap);
    queue->parallel_for(sycl::range<1>(nq*cap),[=](sycl::id<1> it) {
        auto i=it[0];
        auto st=steps+(i/cap)*kStepCount;
        int j=int(i%cap), width=st[kStepWidth];
        if(width<1 || width>cap || st[kStepNBid]>=stride ||
           (j<width && (ids[i]!=reference[i] || ids[i]<0 || ids[i]>=st[kStepNKv] ||
                        (j && ids[i-1]>=ids[i]))))
            sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad).store(1);
    });
}
}
