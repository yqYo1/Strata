// Private PP diagnostic, included within row_prefill_trial. Only Sweep owns
// this storage. No calls from the verifier. The routing wait between layers
// protects the host arrays until every copy on the in-order queue has retired.
struct ProductReplay {
    static constexpr int width=2048, limit=8192;
    struct Route { int token, expert, padded, start, count; float weight; };
    struct Issue { uint32_t where, actual, replay; };
    struct Layer {
        int rows, leaders, visits, groups;
        uint32_t input, shared, product, result;
        int first, row, tok, expert;
        Issue issue;
        uint32_t sample[8];
    };
    const uint16_t* input=nullptr;
    std::vector<int> order, cursor;
    std::vector<Route> host;
    Route* meta=nullptr;
    int *sorted=nullptr, *tokens=nullptr;
    Layer* layers=nullptr;
    pp::Panel* panels=nullptr;
    float *out=nullptr, *shadow=nullptr;
    bool negative=false;

    template<class S> void init(S& s) {
        if(s.n<=1024 || s.n>2048 || s.mode!=5 || s.planes!=7 || s.format.mixed ||
           !s.q.is_in_order()) throw std::runtime_error("replay geometry");
        const std::string flag=std::getenv("STRATA_ROW_PP_SUFFIX")?
            std::getenv("STRATA_ROW_PP_SUFFIX"):"";
        if(flag!="1" && flag!="3") throw std::runtime_error("replay route");
        if(auto f=std::getenv("STRATA_ROW_REPLAY_SENTINEL")) {
            if(std::string(f)!="1") throw std::runtime_error("replay sentinel");
            negative=true;
        }
        host.resize(s.hits);
        order.resize(s.hits);
        cursor.resize(s.n);
        panels=s.template allocate<pp::Panel>(1088);
        out=s.template allocate<float>(limit*width);
        shadow=s.template allocate<float>(s.n*width);
        sorted=s.template allocate<int>(limit);
        tokens=s.template allocate<int>(limit);
        meta=s.template allocate<Route>(limit);
        layers=s.template allocate<Layer>(40);
        s.q.memset(layers,0,40*sizeof(Layer));
    }

    // Rebuild stable token runs without reading the production link list.
    // Each run is reduced once, in the original ascending compact-row order.
    template<class S>
    void before(S& s,int first,int rows,const pp::Group& group,const int* ids,
                const int* tok,const float* w,const float* acc) {
        if(!input || group.padded[group.count]>1088*8 || s.upload_mode!=2)
            throw std::runtime_error("replay layout");
        auto a=host.data()+first;
        auto idx=order.data()+first;
        std::fill(cursor.begin(),cursor.end(),0);
        for(int r=0;r<rows;++r) ++cursor[tok[r]];
        int pos=0;
        for(auto& n:cursor) {
            int end=pos+n;
            n=pos;
            pos=end;
        }
        for(int r=0,e=0;r<rows;++r) {
            if(r==group.offset[e+1]) ++e;
            a[r]={tok[r],ids[e],group.padded[e]+r-group.offset[e],0,0,w[r]};
            idx[cursor[tok[r]]++]=r;
        }
        for(int r=0;r<rows;) {
            int j=idx[r], end=cursor[tok[j]];
            if(end<=r || end>rows || end-r>8) throw std::runtime_error("replay run");
            a[j].start=r;
            a[j].count=end-r;
            r=end;
        }
        if(!first) s.q.memcpy(shadow,acc,s.n*width*sizeof(float));
        s.q.memcpy(sorted,idx,rows*sizeof(int));
        s.q.memcpy(tokens,tok,rows*sizeof(int));
        s.q.memcpy(meta,a,rows*sizeof(Route));
    }

    static uint32_t word(float x) { return sycl::bit_cast<uint32_t>(x); }
    static uint32_t mix(uint32_t h,uint32_t v) { return (h^v)*16777619u; }
    template<class S>
    void after(S& s,int first,int rows,pp::Group group,const int* dt,const float* dw,
               const float* y,const float* acc) {
        auto& q=s.q;
        const int l=s.layer;
        const bool inject=negative && s.offset==s.hits;
        // Bypass the cached A8 bank, expansion scratch, gather and byte
        // products. Keep live raw activations and packed weight pointers.
        q.memset(panels,255,group.padded[group.count]/8*sizeof(pp::Panel));
        q.memset(out,255,rows*width*sizeof(float));
        if(l<5) pp::grouped<2,4,32,4>(q,l,group,input,tokens,s.device_signs,panels,1088,out);
        else pp::grouped<2,2,32,4>(q,l,group,input,tokens,s.device_signs,panels,1088,out);
        auto a=meta;
        auto idx=sorted;
        auto src=input;
        auto real=s.panels;
        auto ref=panels;
        auto expected=out;
        auto bank=shadow;
        auto rec=layers+l;
        // One work-group per compact row. Only the head row owns that
        // token's accumulator. Compare the intermediate GU, packed down
        // input, projection and accumulation before any scratch reuse.
        q.parallel_for(sycl::nd_range<1>(rows*256,256),[=](sycl::nd_item<1> it) {
            using Atomic=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                sycl::memory_scope::device,sycl::access::address_space::global_space>;
            using Count=sycl::atomic_ref<int,sycl::memory_order::relaxed,
                sycl::memory_scope::device,sycl::access::address_space::global_space>;
            const int r=it.get_group_linear_id(), lane=it.get_local_linear_id();
            const Route z=a[r];
            const int row=z.padded/8, m=z.padded%8, at=z.token*width;
            const pp::Panel& p=real[row];
            const pp::Panel& b=ref[row];
            Issue error{0xffffffffu,0,0};
            auto test=[&](unsigned kind,int d,uint32_t v,uint32_t u,bool valid=true) {
                uint32_t key=kind*width+d;
                if((v!=u || !valid) && key<error.where) error={key,v,u};
            };
            const bool last=inject && r==rows-1;
            if(!lane) {
                test(1,0,dt[r],z.token);
                test(2,0,word(dw[r]),word(z.weight));
                test(3,0,p.invalid[m],b.invalid[m],!p.invalid[m]);
                test(4,0,word(p.step[m]),word(b.step[m]),sycl::isfinite(p.step[m]));
            }
            if(lane<128) {
                int j=(lane/8*8+m)*8+lane%8;
                test(5,lane,p.a[j],b.a[j]);
            }
            if(lane<16) test(6,lane,p.sum[lane*8+m],b.sum[lane*8+m]);
            for(int d=lane;d<512;d+=256) {
                int j=m*512+d;
                test(7,d,word(p.gate[j]),word(b.gate[j])^uint32_t(last && !l && d==511),
                     sycl::isfinite(p.gate[j]));
                test(8,d,word(p.up[j]),word(b.up[j]),sycl::isfinite(p.up[j]));
            }
            uint32_t h=2166136261u^uint32_t((first+r)*256+lane);
            uint32_t hx=h, ha=h, hy=h, hf=h;
            for(int d=lane;d<width;d+=256) {
                int j=r*width+d;
                test(9,d,word(y[j]),word(expected[j])^uint32_t(last && l==5 && d==2047),
                     sycl::isfinite(y[j]));
                hy=mix(hy,word(y[j]));
                if(z.count) {
                    float value=bank[at+d];
                    hx=mix(hx,src[at+d]);
                    ha=mix(ha,word(value));
                    for(int k=z.start;k<z.start+z.count;++k) {
                        int e=idx[k];
                        value=sycl::fma(a[e].weight,expected[e*width+d],value);
                    }
                    bank[at+d]=value;
                    hf=mix(hf,word(acc[at+d]));
                    test(10,d,word(acc[at+d]),word(value)^uint32_t(inject && l==39 && r==0 && d==255),
                         sycl::isfinite(acc[at+d]));
                }
            }
            auto team=it.get_group();
            uint32_t key=sycl::reduce_over_group(team,error.where,sycl::minimum<uint32_t>());
            int zero=0;
            if(key!=0xffffffffu && key==error.where &&
               Count(rec->first).compare_exchange_strong(zero,first+r+1)) {
                rec->row=r;
                rec->tok=z.token;
                rec->expert=z.expert;
                rec->issue=error;
                unsigned d=key%width;
                rec->sample[0]=word(z.weight);
                rec->sample[1]=src[at+d];
                rec->sample[2]=word(p.gate[m*512+(d%512)]);
                rec->sample[3]=word(p.up[m*512+(d%512)]);
                rec->sample[4]=word(p.step[m]);
                rec->sample[5]=word(b.step[m]);
                rec->sample[6]=word(y[r*width+d]);
                rec->sample[7]=word(expected[r*width+d]);
            }
            auto total=[&](uint32_t hash){
                return sycl::reduce_over_group(team,(hash^(hash>>16))*(1u+2u*lane),sycl::plus<uint32_t>());
            };
            auto xsum=total(hx), asum=total(ha), ysum=total(hy), fsum=total(hf);
            if(!lane) {
                Atomic(rec->input).fetch_add(xsum);
                Atomic(rec->shared).fetch_add(asum);
                Atomic(rec->product).fetch_add(ysum);
                Atomic(rec->result).fetch_add(fsum);
                Count(rec->rows).fetch_add(1);
                Count(rec->leaders).fetch_add(z.count!=0);
                Count(rec->visits).fetch_add(z.count);
                if(!r) Count(rec->groups).fetch_add(1);
            }
        });
    }

    template<class S> void report(S& s) {
        Layer v[40];
        s.q.memcpy(v,layers,sizeof(v)).wait_and_throw();
        for(int l=0;l<40;++l) {
            const auto& t=v[l];
            std::fprintf(stderr,"ROWREPLAY %d %d %d %d %d %08x %08x %08x %08x\n",
                l,t.rows,t.leaders,t.visits,t.groups,t.input,t.shared,t.product,t.result);
            if(t.first) {
                std::fprintf(stderr,"ROWFAULT %d %d %d %d %d %u %08x %08x",l,
                    t.first-1,t.row,t.tok,t.expert,t.issue.where,t.issue.actual,t.issue.replay);
                for(auto x:t.sample) std::fprintf(stderr," %08x",x);
                std::fprintf(stderr,"\n");
            }
        }
    }
};
