// Included inside row_prefill_trial. All probes share the existing
// in-order queue. Only the private, serial, fixed-model worker calls them.
struct SlabProbe {
    static constexpr unsigned layers=40, experts=256, page=16384, chunks=32;
    static constexpr unsigned block=256, per_layer=experts*chunks;
    static constexpr unsigned weights=layers*per_layer;
    static constexpr unsigned bank=2*weights, max_rows=2048, groups=bank+layers*max_rows;
    static constexpr unsigned limit=4096, parts=64, end=groups+limit*parts;
    static_assert(page%block==0 && offsetof(pp::Token,invalid)==577*4 && sizeof(pp::Link)==8);
    struct Group { unsigned layer,first,rows,count; };
    std::vector<Group> meta;
    uint32_t* results=nullptr;
    bool deep=false, check_copy=false;

    template<class S> void init(S& s) {
        const char* mode=std::getenv("STRATA_ROW_SLAB");
        if(!mode)return;
        if((mode[0]!='1' && mode[0]!='2' && mode[0]!='3') || mode[1] || s.mode!=5 || s.format.mixed ||
           (s.n<=1024 || s.n>2048) || s.planes!=7 || !s.q.is_in_order())
            throw std::runtime_error("slab probe contract");
        deep=mode[0]!='1';
        check_copy=mode[0]!='3';
        meta.reserve(limit);
        results=s.template allocate<uint32_t>(deep?end:bank);
        s.q.memset(results,0,(deep?end:bank)*4);
    }
    static uint32_t hash(uint32_t h,const unsigned char* raw,unsigned i) {
        uint32_t w;
        __builtin_memcpy(&w,raw+size_t(i)*4,4);
        return (h^w)*16777619u;
    }
    static constexpr uint32_t seed(unsigned i){return 2166136261u^i;}
    static constexpr uint32_t fold(uint32_t h,unsigned i){
        return (h^(h>>16))*(2*i+1);
    }
    static uint32_t cpu(const unsigned char* raw,unsigned n){
        uint32_t v[block];
        for(unsigned i=0;i<block;++i)v[i]=seed(i);
        for(unsigned j=0;j<n;j+=block)
            for(unsigned i=0;i<std::min(block,n-j);++i)v[i]=hash(v[i],raw,i+j);
        uint32_t sum=0;
        for(unsigned i=0;i<block;++i)sum+=fold(v[i],i);
        return sum;
    }
    static void emit(sycl::nd_item<1> it,uint32_t* dst,uint32_t h) {
        unsigned lane=it.get_local_linear_id();
        auto sum=sycl::reduce_over_group(it.get_group(),fold(h,lane),sycl::plus<uint32_t>{});
        if(!lane)*dst=sum;
    }
    static unsigned extent(unsigned stride,unsigned c) {
        unsigned at=c*page;
        return at>=stride?0:(stride-at<page?stride-at:page);
    }
    template<class S> void check_weights(S& s,unsigned pass) {
        if(!check_copy)return;
        unsigned l=s.layer;
        if(!s.cache.at(l).host || s.format.stride(l)%4 || s.format.stride(l)>page*chunks*4)
            throw std::runtime_error("slab host source");
        const unsigned stride=s.format.stride(l)/4;
        for(unsigned e=0;e<experts;e+=16) {
            pp::Group g;
            for(unsigned i=0;i<16;++i)g.add(s.record(e+i),1);
            auto dst=results+pass*weights+l*per_layer+e*chunks;
            s.q.parallel_for(sycl::nd_range<1>(16*chunks*block,block),[=](sycl::nd_item<1> it) {
                unsigned b=it.get_group_linear_id(),c=b%chunks,i=it.get_local_linear_id();
                unsigned n=extent(stride,c);
                if(!n)return;
                uint32_t h=seed(i);
                for(unsigned j=i;j<n;j+=block)
                    h=hash(h,g.weight[b/chunks],c*page+j);
                emit(it,dst+b,h);
            });
        }
    }
    template<class S> void tokens(S& s) {
        if(!deep)return;
        auto dst=results+bank+s.layer*max_rows;
        auto src=s.bank;
        s.q.parallel_for(sycl::nd_range<1>(s.n*block,block),[=](sycl::nd_item<1> it){
            unsigned t=it.get_group_linear_id(),i=it.get_local_linear_id();
            auto raw=reinterpret_cast<const unsigned char*>(src+t);
            // The last 56 bytes are alignment padding, not A8.
            uint32_t h=seed(i);
            for(unsigned j=i;j<578;j+=block)h=hash(h,raw,j);
            emit(it,dst+t,h);
        });
    }
    template<class S> void product(S& s,int first,int rows,int count,const int* tok,const float* w,const float* y) {
        if(!deep)return;
        if(meta.size()==limit)throw std::runtime_error("slab groups");
        auto dst=results+groups+parts*meta.size();
        auto links=s.links;
        meta.push_back({unsigned(s.layer),unsigned(first),unsigned(rows),unsigned(count)});
        s.q.parallel_for(sycl::nd_range<1>(parts*block,block),[=](sycl::nd_item<1> it){
            unsigned b=it.get_group_linear_id(),i=it.get_local_linear_id();
            // First half covers the permutation and scales, second the
            // compact expert outputs, before any scatter into the residual.
            uint32_t h=seed(i);
            unsigned k=(b%(parts/2))*block+i;
            if(b<parts/2) {
                for(unsigned j=k;j<unsigned(rows);j+=block*(parts/2)) {
                    h=hash(h,reinterpret_cast<const unsigned char*>(tok),j);
                    h=hash(h,reinterpret_cast<const unsigned char*>(w),j);
                    h=hash(h,reinterpret_cast<const unsigned char*>(links),2*j);
                    h=hash(h,reinterpret_cast<const unsigned char*>(links),2*j+1);
                }
            } else {
                for(unsigned j=k;j<unsigned(rows)*2048;j+=block*(parts/2))
                    h=hash(h,reinterpret_cast<const unsigned char*>(y),j);
            }
            emit(it,dst+b,h);
        });
    }
    static unsigned long long digest(const uint32_t* p,unsigned n) {
        unsigned long long h=14695981039346656037ull;
        for(unsigned i=0;i<n;++i)h=(h^p[i])*1099511628211ull;
        return h;
    }

    template<class S> void report(S& s) {
        if(!results)return;
        std::vector<uint32_t> seen(deep?groups+parts*meta.size():bank);
        s.q.memcpy(seen.data(),results,seen.size()*4).wait_and_throw();
        // This executable admits only the pinned original overlay. Compute
        // one separate CPU reference after the first sweep in this process.
        static std::vector<uint32_t> ref;
        bool first=check_copy && ref.empty();
        if(first)ref.resize(weights);
        unsigned bad=0;
        for(unsigned l=0;l<layers;++l) {
            const unsigned stride=s.format.stride(l)/4;
            const auto& b=s.cache[l];
            unsigned cursor=0;
            if(check_copy)for(unsigned e=0;e<experts;++e) {
                bool uploaded=cursor<unsigned(b.count) && b.misses[cursor]==int(e);
                if(uploaded)++cursor;
                for(unsigned c=0;c<chunks;++c) {
                    unsigned n=extent(stride,c);
                    if(!n)break;
                    unsigned ix=(l*experts+e)*chunks+c;
                    size_t off=size_t(e)*stride*4+c*page*4;
                    if(first)ref[ix]=cpu(b.host+off,n);
                    if(ref[ix]==seen[ix] && ref[ix]==seen[weights+ix])continue;
                    if(++bad<=16) {
                        auto host=cpu(b.host+off,n);
                        auto file=cpu(s.map+s.format.offset(l)+off,n);
                        unsigned phase=uintptr_t(b.records[e]+c*page*4)%2097152;
                        std::fprintf(stderr,"ROWSLABDIFF %u %u %u %u %u %u %08x %08x %08x %08x %08x\n",
                            l,e,c,n,unsigned(uploaded),phase,ref[ix],host,file,seen[ix],seen[weights+ix]);
                    }
                }
            }
            if(check_copy && cursor!=unsigned(b.count))throw std::runtime_error("slab sources");
            if(deep)std::fprintf(stderr,"ROWTOKENS %u %d %016llx\n",l,s.n,
                                digest(seen.data()+bank+l*max_rows,s.n));
        }
        for(unsigned i=0;i<meta.size();++i) {
            auto m=meta[i];
            auto ptr=seen.data()+groups+parts*i;
            std::fprintf(stderr,"ROWPRODUCT %u %u %u %u %016llx %016llx\n",m.layer,m.first,m.rows,m.count,
                         digest(ptr,parts/2),digest(ptr+parts/2,parts/2));
        }
        std::fprintf(stderr,"ROWSLAB %d %d %d %zu %zu %u %016llx %016llx %016llx\n",
                     check_copy?int(deep)+1:3,s.n,int(first),meta.size(),s.format.bytes(),bad,
                     check_copy?digest(ref.data(),weights):0ull,check_copy?digest(seen.data(),weights):0ull,
                     check_copy?digest(seen.data()+weights,weights):0ull);
    }
};
