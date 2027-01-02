// Private service for the non-staged serial TG input. The subsequent
// staged call reads the exact same prepared row and follows the old path.
static void tg_input_service(row_tg::input_trial::Window& w,sycl::queue& q,int l,int n,
                             decode::Plan plan,const float* x,decode::Scratch mem,
                             const float* signs,float* out,unsigned* status) {
    using row_tg::input_trial::Audit;
    using Input=decode::Packed<2048>;
    static_assert(sizeof(Input)==Audit::row*4 && sizeof(int)==4 &&
                  offsetof(Input,invalid)==577*4 && alignof(Input)<=64);
    if(!q.is_in_order() || !plan.ptr || !plan.count || !plan.start || !plan.dst || !plan.tok ||
       !signs || !x || !mem.x || !mem.hit || !out || !status || l<0 || l>=40)
        throw std::invalid_argument("TG row arguments");
    const float* sign=signs+l*2560;
    auto* state=w.audit.state;
    if(state) q.memset(mem.x,0xa5,Audit::capacity*4);
    if(w.mask==1) decode::prepare<false,true>(q,n,x,sign,mem,plan);
    else if(w.mask==2) row_tg::transform::prepare<false>(q,n,x,sign,mem.x);
    else if(w.mask==3) row_tg::transform::prepare<true>(q,n,x,sign,mem.x);
    else throw std::invalid_argument("input mask");
    if(state) {
        auto* reference=reinterpret_cast<Input*>(state+Audit::base);
        q.memset(reference,0x5a,Audit::capacity*4);
        decode::prepare<false,false>(q,n,x,sign,{reference,nullptr},plan);
        auto* a=reinterpret_cast<unsigned char*>(mem.x);
        auto* b=reinterpret_cast<unsigned char*>(reference);
        q.parallel_for(sycl::range<1>(Audit::capacity),[=](sycl::id<1> i) {
            int p=int(i[0]);
            bool used=p<Audit::row*n && p%Audit::row<578;
            bool ok=true;
            for(int k=p*4;k<p*4+4;++k)
                ok&=used ? a[k]==b[k] : a[k]==0xa5 && b[k]==0x5a;
            sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                sycl::access::address_space::global_space> count(state[l]);
            if(!ok) count.fetch_or(0x80000000u);
            if(!p) count.fetch_add(1u);
        });
    }
    constexpr size_t span=Layout::gate_bytes;
    decode::project_device<false,false,true,false,span>(q,n,plan,mem,out);
    decode::prepare<true,true,true>(q,n,x,sign+2048,mem,plan,status,l);
    if(l<5) decode::project_device<true,false,true,false,span>(q,n,plan,mem,out);
    else decode::project_device<true,true,true,false,span>(q,n,plan,mem,out);
}
