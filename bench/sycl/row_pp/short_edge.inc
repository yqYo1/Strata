// Numerical diagnosis on the existing in-order prompt queue.
// Hash words by representation. Do not contract, convert or read padded cells.
namespace strata::prefill::row_edge {
struct Pass {
    static constexpr unsigned lanes=4096, group=128, parts=lanes/group, limit=4096;
    struct Mark { const char* stage; int layer; int pos; int rows; };
    sycl::queue& q;
    unsigned mode;
    std::vector<Mark> marks;
    uint32_t* out=nullptr;

    static unsigned option() {
        const auto* p=std::getenv("STRATA_ROW_EDGE");
        if(!p)return 0;
        if((p[0]!='1' && p[0]!='2') || p[1])throw std::runtime_error("short edge mode");
        return p[0]-'0';
    }
    explicit Pass(sycl::queue& queue): q(queue), mode(option()) {
        if(mode==2) {
            if(!q.is_in_order())throw std::runtime_error("unordered PP observation");
            marks.reserve(limit);
            out=sycl::malloc_device<uint32_t>(limit*parts,q);
            if(!out)throw std::bad_alloc();
        }
    }
    Pass(const Pass&)=delete;
    ~Pass(){
        if(out){q.wait();sycl::free(out,q);}
    }

    static uint32_t lane_hash(const unsigned char* data, unsigned words, unsigned lane) {
        uint32_t h=2166136261u^lane;
        for(unsigned i=lane;i<words;i+=lanes) {
            uint32_t v;
            __builtin_memcpy(&v,data+size_t(i)*4,4);
            h=(h^v)*16777619u;
        }
        return h;
    }
    static unsigned long long digest(const uint32_t* values) {
        unsigned long long h=14695981039346656037ull;
        for(unsigned i=0;i<parts;++i)h=(h^values[i])*1099511628211ull;
        return h;
    }
    static unsigned long long host(const void* data, unsigned words) {
        uint32_t sums[parts]={};
        for(unsigned i=0;i<lanes;++i)
            sums[i/group]+=lane_hash(static_cast<const unsigned char*>(data),words,i);
        return digest(sums);
    }
    void routes(int l,int pos,int rows,int chunk,int k,const int32_t* ids,const float* weights) const {
        if(!mode)return;
        for(int j=0;j<rows;j+=chunk) {
            int n=std::min(rows-j,chunk);
            std::fprintf(stderr,"ROWEDGE host %d %d %d %016llx %016llx\n",l,pos+j,n,
                         host(ids+j*k,n*k),host(weights+j*k,n*k));
        }
    }

    void take(const char* stage,int layer,int pos,int rows,const void* data,size_t count) {
        if(!out)return;
        if(!data||!count||count>(1u<<28)||marks.size()==limit)
            throw std::runtime_error("PP observation extent");
        const auto* bytes=static_cast<const unsigned char*>(data);
        const auto words=unsigned(count);
        auto* dst=out+marks.size()*parts;
        marks.push_back({stage,layer,pos,rows});
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(lanes),sycl::range<1>(group)),
                       [=](sycl::nd_item<1> it){
            uint32_t h=lane_hash(bytes,words,it.get_global_linear_id());
            h=sycl::reduce_over_group(it.get_group(),h,sycl::plus<uint32_t>{});
            if(it.get_local_linear_id()==0)dst[it.get_group_linear_id()]=h;
        });
    }
    void report() {
        if(!out)return;
        if(marks.empty())throw std::runtime_error("missing device observations");
        std::vector<uint32_t> data(marks.size()*parts);
        q.memcpy(data.data(),out,data.size()*sizeof(uint32_t)).wait_and_throw();
        for(size_t i=0;i<marks.size();++i) {
            const auto& m=marks[i];
            std::fprintf(stderr,"ROWEDGE %s %d %d %d %016llx\n",m.stage,m.layer,m.pos,m.rows,
                         digest(data.data()+parts*i));
        }
    }
};
} // namespace strata::prefill::row_edge
