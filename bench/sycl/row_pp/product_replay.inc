// Private PP diagnostic, included within row_prefill_trial. Only Sweep owns
// this storage. No calls from the verifier. The routing wait between layers
// protects the host arrays until every copy on the in-order queue has retired.
struct ProductReplay {
    static constexpr int width=2048, limit=8192;
    // Slots 0..39 identify faults. The two additional samples use
    // different Down formats and do not require a detected fault.
    static constexpr int late=40, early=41, records=42;
    static int source_layer(int slot) {
        return slot==early?0:slot==late?39:slot;
    }
    struct Route { int token, expert, padded, start, count; float weight; };
    struct Issue { uint32_t where, actual, replay; };
    struct Layer {
        int rows, leaders, visits, groups;
        uint32_t input, shared, product, result;
        int first, row, tok, expert, changed, wrong;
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

    // One full witness per affected layer and one preselected clean control.
    // Down reuses the first quarter of the GU A8 panel. The remaining
    // 1536 columns still contain the exact words consumed by GU.
    struct Side {
        int32_t a[512],sum[64];
        float gate[512],up[512],step,y[width];
        int invalid;
    };
    struct Evidence {
        int present,row,token,expert;
        uint32_t weight;
        uint16_t x[width];
        pp::Token token_a;
        Side side[2];
    };
    Evidence* details=nullptr;
    int* saved=nullptr;
    uint8_t* image=nullptr;

    // Same queue, after the comparator, before any later use of the slab.
    // Only the first implicated layer and the control need a whole record.
    template<class S>
    void save(S& s,int first,int rows,pp::Group group,const float* y) {
        int probe=(s.layer==0 && first==0)?0:-1;
        if(s.layer==39) {
            for(int i=0;i<rows;++i) {
                auto& z=host[first+i];
                if(z.expert==1 && z.token==519) probe=i;
            }
        }
        int l=s.layer;
        auto a=meta;
        auto real=s.panels;
        auto ref=panels;
        auto x=input;
        auto bank=s.bank;
        auto other=out;
        auto rec=layers+l;
        auto dest=details;
        auto saved_layer=saved;
        auto copy=image;
        s.q.parallel_for(sycl::nd_range<1>((probe<0?1:2)*256,256),[=](sycl::nd_item<1> it) {
            int fixed=it.get_group_linear_id(), lane=it.get_local_linear_id();
            int r=fixed?probe:rec->first-1-first;
            if(r<0 || r>=rows) return;
            auto z=a[r];
            auto& d=dest[fixed?(l==0?early:late):l];
            auto& b=bank[z.token];
            if(!lane) {
                d.present=1;
                d.row=first+r;
                d.token=z.token;
                d.expert=z.expert;
                d.weight=word(z.weight);
                d.token_a.step=b.step;
                d.token_a.invalid=b.invalid;
            }
            for(int i=lane;i<width;i+=256) d.x[i]=x[z.token*width+i];
            for(int i=lane;i<512;i+=256) d.token_a.a[i]=b.a[i];
            if(lane<64) d.token_a.sum[lane]=b.sum[lane];
            int m=z.padded%8;
            for(int i=0;i<2;++i) {
                auto& t=d.side[i];
                auto& p=(i?ref:real)[z.padded/8];
                if(!lane) {
                    t.step=p.step[m];
                    t.invalid=p.invalid[m];
                }
                for(int j=lane;j<512;j+=256) {
                    t.a[j]=p.a[(j/8*8+m)*8+j%8];
                    t.gate[j]=p.gate[512*m+j];
                    t.up[j]=p.up[512*m+j];
                }
                if(lane<64) t.sum[lane]=p.sum[lane*8+m];
                for(int j=lane;j<width;j+=256) t.y[j]=(i?other:y)[r*width+j];
            }
            // No reader races the marker. Only lane zero of WG 0 writes
            // it and the group broadcasts its decision to the copy lanes.
            int take=fixed;
            if(!lane && !fixed && *saved_layer==0) {
                *saved_layer=l+1;
                take=1;
            }
            if(sycl::group_broadcast(it.get_group(),take,0)) {
                const auto* src=reinterpret_cast<const uint32_t*>(group.weight[group.owner(z.padded)]);
                auto* dst=reinterpret_cast<uint32_t*>(copy+(fixed?(l==0?2:1):0)*Layout::stride(39));
                for(size_t j=lane;j<Layout::stride(l)/4;j+=256) dst[j]=src[j];
            }
        });
    }

    // Scalar CPU oracle. Use the independent read-only file mapping and
    // signs. Recompute each stage from its actual operands as well as
    // comparing both complete paths, so inherited differences stay visible.
    template<int k>
    static void pack(float (&v)[k],const float* signs,pp::Token& t) {
        for(int j=0;j<k;++j) {
            if(!std::isfinite(v[j])) throw std::runtime_error("CPU nonfinite input");
            v[j]*=signs[j];
        }
        for(int gap=1;gap<k;gap*=2)
            for(int base=0;base<k;base+=2*gap)
                for(int j=base;j<base+gap;++j) {
                    float lo=v[j], hi=v[j+gap];
                    v[j]=lo+hi;
                    v[j+gap]=lo-hi;
                }
        const float norm=float(1./std::sqrt(double(k)));
        float peak=0.f;
        for(auto& x:v) {
            x*=norm;
            peak=std::max(peak,std::fabs(x));
        }
        float delta=peak?std::max(peak/127.f,1.e-30f):0.f;
        t.step=delta*0x1p-12f;
        for(int j=0;j<k;j+=4) {
            uint32_t w=0;
            for(int r=0;r<4;++r) {
                int a=delta?std::clamp(int(std::nearbyint(v[j+r]/delta)),-127,127):0;
                t.sum[j/32]+=a;
                w|=(uint32_t(a)&255)<<(8*r);
            }
            t.a[j/4]=std::bit_cast<int32_t>(w);
        }
    }

    static float fp16(uint16_t v) { return float(sycl::bit_cast<sycl::half>(v)); }
    static void dot(const Projection& w,const int32_t* x,float step,float* result) {
        for(int j=0;j<w.n;++j) {
            int32_t sum=0;
            const int lane=j%16;
            for(int block=0;block<w.k/32;++block) {
                int t=(j/16)*(w.k/32)+block;
                int tag=w.tags[16*t+lane], bias=((tag&7)^4)-4;
                int z=0;
                for(int r=0;r<32;++r) {
                    int v=(w.low[64*t+16*(r/8)+lane]>>(4*(r%8)))&15;
                    if(w.bits==6) {
                        int hi=(w.high[32*t+16*(r/16)+lane]>>(2*(r%16)))&3;
                        v+=16*((hi^2)-2);
                    }
                    int a=(uint32_t(x[8*block+r/4])>>(8*(r%4)))&255;
                    z+=(a>=128?a-256:a)*(2*v+(w.bits==6?1-4*bias:-15-bias));
                }
                sum+=z*(tag>>3);
            }
            result[j]=(float(sum)*fp16(w.unit[j]))*step;
        }
    }

    template<class T> static int differs(const T* a,const T* b,int n) {
        int count=0;
        for(int i=0;i<n;++i) count+=std::memcmp(a+i,b+i,sizeof(T))!=0;
        return count;
    }
    static unsigned fingerprint(const float* values,int n) {
        uint32_t h=2166136261u;
        for(int i=0;i<n;++i) h=mix(h,word(values[i]));
        return h;
    }

    template<class S>
    static void diagnose(S& s,int slot,const Evidence& d,int owner,const uint8_t* image) {
        const int l=source_layer(slot);
        const auto w=Layout::expert({s.map,Layout::total_bytes},l,d.expert);
        int bad_bytes=-1;
        if(slot>=late || l+1==owner) {
            std::vector<uint8_t> bytes(w.size());
            size_t at=(slot==early?2:slot==late?1:0)*Layout::stride(39);
            s.q.memcpy(bytes.data(),image+at,w.size()).wait_and_throw();
            bad_bytes=differs(bytes.data(),w.data(),int(w.size()));
        }
        const float* signs=s.signs.data()+l*2560;
        pp::Token a{};
        float raw[width], g[512], u[512];
        for(int i=0;i<width;++i) raw[i]=fp16(d.x[i]);
        pack(raw,signs,a);
        dot(Layout::projection(w,l,0),a.a,a.step,g);
        dot(Layout::projection(w,l,1),a.a,a.step,u);
        auto& b=d.token_a;
        std::fprintf(stderr,"ROWORACLE %d %d %d %d %d %d %d %d %d %08x %04x %08x %08x %08x %08x %08x %08x\n",
            slot,d.row,d.token,d.expert,bad_bytes,b.invalid,differs(a.a,b.a,512),
            differs(a.sum,b.sum,64),word(a.step)!=word(b.step),d.weight,unsigned(d.x[0]),
            fingerprint(raw,width),word(a.step),word(g[0]),word(u[0]),
            fingerprint(g,512),fingerprint(u,512));
        auto down=Layout::projection(w,l,2);
        auto hidden=[&](const float* gate,const float* up) {
            pp::Token t{};
            float v[512];
            for(int j=0;j<512;++j) {
                if(!std::isfinite(gate[j]) || !std::isfinite(up[j]))
                    throw std::runtime_error("CPU nonfinite projection");
                v[j]=row_swiglu(gate[j],up[j]);
            }
            pack(v,signs+width,t);
            return t;
        };
        auto t=hidden(g,u);
        float y[width];
        dot(down,t.a,t.step,y);
        for(int i=0;i<2;++i) {
            auto& v=d.side[i];
            auto local=hidden(v.gate,v.up);
            float projection[width];
            dot(down,v.a,v.step,projection);
            std::fprintf(stderr,"ROWSTAGE %d %d %d %d %d %d %d %d %d %d %d %d %d %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                slot,i,v.invalid,differs(a.a+128,v.a+128,384),differs(a.sum+16,v.sum+16,48),
                differs(g,v.gate,512),differs(u,v.up,512),differs(local.a,v.a,128),
                differs(local.sum,v.sum,16),word(local.step)!=word(v.step),
                differs(projection,v.y,width),differs(y,v.y,width),differs(t.a,v.a,128),
                word(v.gate[0]),word(v.up[0]),word(local.step),word(v.step),word(t.step),
                word(projection[0]),word(v.y[0]),word(y[0]),
                fingerprint(v.gate,512),fingerprint(v.up,512));
        }
    }

    uint16_t* initial=nullptr;

    template<class S>
    void snapshot(S& s,const uint16_t* x) {
        input=x;
        s.q.memcpy(initial,x,s.n*width*sizeof(uint16_t));
    }

    template<class S>
    void boundary(S& s,const float* acc) {
        const float* ref=shadow;
        auto x=input;
        auto prev=initial;
        auto rec=layers+s.layer;
        s.q.parallel_for(sycl::range<1>(s.n*width),[=](sycl::id<1> id) {
            using A=sycl::atomic_ref<int,sycl::memory_order::relaxed,
                sycl::memory_scope::device,sycl::access::address_space::global_space>;
            const int j=id[0];
            if(prev[j]!=x[j]) A(rec->changed).fetch_add(1);
            if(word(acc[j])!=word(ref[j])) A(rec->wrong).fetch_add(1);
        });
    }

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
        details=s.template allocate<Evidence>(records);
        saved=s.template allocate<int>(1);
        image=s.template allocate<uint8_t>(3*Layout::stride(39));
        initial=s.template allocate<uint16_t>(s.n*width);
        s.q.memset(details,0,records*sizeof(Evidence));
        s.q.memset(saved,0,sizeof(int));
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
        save(s,first,rows,group,y);
        if(s.offset==s.hits) boundary(s,acc);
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
        int first=0, owner=-1;
        s.q.memcpy(&owner,saved,sizeof(owner)).wait_and_throw();
        std::vector<Evidence> all(records);
        s.q.memcpy(all.data(),details,all.size()*sizeof(Evidence)).wait_and_throw();
        for(int i=0;i<records;++i) {
            const auto& d=all[i];
            if(i<40) {
                const auto& t=v[i];
                if(t.changed || t.wrong)
                    std::fprintf(stderr,"ROWBOUNDARY %d %d %d\n",i,t.changed,t.wrong);
                if(t.first && !first) first=i+1;
                if(bool(t.first)!=bool(d.present) || (t.first &&
                    (d.row!=t.first-1 || d.token!=t.tok || d.expert!=t.expert ||
                     d.weight!=t.sample[0] || d.x[t.issue.where%width]!=t.sample[1])))
                    throw std::runtime_error("dropped PP product evidence");
            }
            if(i==early && (!d.present || d.row!=0))
                throw std::runtime_error("missing PP four-bit sample");
            if(d.present) {
                if(d.present!=1 || d.token<0 || d.token>=s.n || d.row<0 || d.row>=s.hits ||
                   (i==late && (d.token!=519 || d.expert!=1)))
                    throw std::runtime_error("misidentified PP product evidence");
                diagnose(s,i,d,owner,image);
                auto ptr=s.cache[source_layer(i)].records[d.expert];
                auto addr=reinterpret_cast<uintptr_t>(ptr),base=reinterpret_cast<uintptr_t>(s.weights);
                int slab=-1;
                const size_t stride=Layout::stride(source_layer(i));
                if(addr>=base && addr-base<256*stride) {
                    if((addr-base)%stride) throw std::runtime_error("unaligned PP record");
                    slab=int((addr-base)/stride);
                }
                std::fprintf(stderr,"ROWSOURCE %d %d\n",i,slab);
            }
        }
        if(first!=owner) throw std::runtime_error("missing first weight sample");
    }
};
