
namespace strata::kernels {
namespace {
// DECODE_CHUNK
}
void decode_short_attention(const float* q,const QsaAttnPools& pools,const int32_t* ids,
        const int32_t* steps,int64_t cap,const QsaShapes& sh,float* scratch,float* attn,
        int64_t nq,void* stream,float* reference,unsigned* bad) {
    static const bool local=[] {
        const char* v=std::getenv("STRATA_ROW_LOCAL");
        if (!v) return false;
        if ((*v!='0' && *v!='1') || v[1]) throw std::logic_error("local fence option");
        return *v=='1';
    }();
    if (kv_mode_of(pools)!=1 || !pools.v_q || !pools.page_table || cap!=2051 ||
        sh.n_head!=16 || sh.n_head_kv!=2 || sh.head_dim!=256 || sh.page_size!=4 ||
        (nq!=2 && nq!=3) || !qsa_chunk_down_supported(cap,nq,sh,stream)) {
        qsa_decode_attn_batch(q,pools,ids,steps,cap,sh,scratch,attn,nq,stream);
        return;
    }
    auto* queue=strata::q_of(stream);
    auto run=[&](bool candidate,float* out) {
        if (!candidate) {
            qsa_decode_attn_batch(q,pools,ids,steps,cap,sh,scratch,out,nq,stream);
            return;
        }
        const int chunks=int((cap+CHUNK-1)/CHUNK);
        const long long stride=qsa_decode_attn_scratch_floats(cap,sh);
        auto* pm=scratch+size_t(chunks)*sh.n_head*HD;
        auto* pl=pm+size_t(chunks)*sh.n_head;
        const float scale=1.f/sqrtf(float(HD));
        queue->parallel_for<class DecodeLocalChunk>(
            sycl::nd_range<3>({size_t(nq),size_t(sh.n_head_kv),size_t(chunks)*THREADS},{1,1,THREADS}),
            [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{
                decode_local_chunk<1>(q,pools,ids,steps,sh.n_head_kv,sh.page_size,scale,
                                      scratch,pm,pl,chunks,cap,stride);
            });
        queue->parallel_for<class DecodeLocalMerge>(
            sycl::nd_range<3>({1,size_t(nq),size_t(sh.n_head)*THREADS},{1,1,THREADS}),
            [=](sycl::nd_item<3>){attn_merge_kernel(scratch,pm,pl,chunks,out,stride);});
    };
    run(local,attn);
    if (!reference) return;
    run(!local,reference);
    std::fprintf(stderr,"ROWLOCAL %d %d\n",int(local),int(nq));
    queue->parallel_for(sycl::range<1>(nq*16*256),[=](sycl::id<1> it) {
        auto i=it[0];
        if (!sycl::isfinite(attn[i]) || sycl::bit_cast<unsigned>(attn[i])!=sycl::bit_cast<unsigned>(reference[i]))
            sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad).store(1);
    });
}
}
