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
        int probe=-1;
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
            auto& d=dest[fixed?40:l];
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
                auto* dst=reinterpret_cast<uint32_t*>(copy+fixed*Layout::stride(39));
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
        const int l=std::min(slot,39);
        const auto w=Layout::expert({s.map,Layout::total_bytes},l,d.expert);
        int bad_bytes=-1;
        if(slot==40 || l+1==owner) {
            std::vector<uint8_t> bytes(w.size());
            s.q.memcpy(bytes.data(),image+(slot==40?Layout::stride(39):0),w.size()).wait_and_throw();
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

    // Host-side falsification for the earlier row 64 report. Only the two
    // last input banks are retained. Neither copy feeds an inference kernel.
    std::vector<pp::Token> captured[2];
    int prior_group[16]{}, prior_count=0, current_slot=-1;
    template<class S>
    void capture(S& s,int first,int rows,const pp::Group& group,const int* ids) {
        if(s.n!=2048 || s.hits!=16384 || group.count<1 || group.count>16)
            throw std::runtime_error("alias geometry");
        if(s.layer==38 && first+rows==s.hits) {
            prior_count=group.count;
            std::copy_n(ids,prior_count,prior_group);
        }
        if(s.layer==39 && !first) {
            for(int i=0;i<group.count;++i)
                if(group.offset[i]<=64 && group.offset[i+1]>64 && ids[i]==1) current_slot=i;
        }
    }

    // Count candidate intervals with the required first column projection.
    // Keep separate one-projection counts to show the number of collisions.
    struct Hits {
        uint64_t tests=0, g=0, u=0, both=0;
        int source=-1, start=-1, stop=-1;
        void test(int gate,int up,int src,int lo,int hi) {
            ++tests;
            g+=gate==92776;
            u+=up==459793;
            if(gate!=92776 || up!=459793) return;
            if(++both==1) {
                source=src;
                start=lo;
                stop=hi;
            }
        }
        void print(int category) const {
            std::fprintf(stderr,"ROWSCAN %d %llu %llu %llu %llu %d %d %d\n",category,
                (unsigned long long)tests,(unsigned long long)g,(unsigned long long)u,
                (unsigned long long)both,source,start,stop);
        }
    };
    struct Change {
        // Maximum magnitude < 2 * 2048 * 127 * 2048 for a complete
        // replacement even when interpreting old high bytes as s4.
        int part[2][65]{};
        void examine(Hits& out,int src) {
            for(int p=0;p<2;++p)
                for(int i=1;i<=64;++i) part[p][i]+=part[p][i-1];
            for(int i=0;i<64;++i)
                for(int j=i+1;j<=64;++j)
                    out.test(34885+part[0][j]-part[0][i],-11247+part[1][j]-part[1][i],src,i,j);
        }
    };
    static int a8(const pp::Token& a,int i) {
        int v=(uint32_t(a.a[i/4])>>(8*(i%4)))&255;
        return v<128?v:v-256;
    }
    static int raw(const Projection& w,int output,int k) {
        const int b=(output/16)*(w.k/32)+k/32, lane=output%16;
        int v=(w.low[64*b+16*(k/8%4)+lane]>>(4*(k%8)))&15;
        if(w.bits==6) {
            int hi=(w.high[32*b+16*(k/16%2)+lane]>>(2*(k%16)))&3;
            v+=16*((hi^2)-2);
        }
        return v;
    }
    static int coefficient(int tag,int code,bool down=false) {
        int bias=((tag&7)^4)-4;
        return (tag>>3)*(2*code+(down?1-4*bias:-15-bias));
    }

    // Recover the exact physical byte planes of a preceding Down expansion.
    // This is independent of the arithmetic interval search. Materialize the
    // bytes at their VNNI addresses, then read them as a later Gate/Up would.
    struct Image {
        static constexpr int n=width*512;
        std::vector<uint8_t> lo,hi;
        Image(const Projection& w):lo(n),hi(n) {
            if(w.k*w.n!=n || (w.k==512?w.bits!=6:w.bits!=4))
                throw std::runtime_error("strip geometry");
            const int groups=w.k/32;
            for(int b=0;b<n/512;++b) for(int lane=0;lane<16;++lane) {
                const int tag=w.tags[16*b+lane];
                int gain=tag/8, bias=tag%8;
                if(bias>=4) bias-=8;
                for(int k=0;k<32;++k) {
                    uint32_t v=w.low[b*64+(k/8)*16+lane];
                    int q=(v>>(4*(k%8)))&15;
                    if(w.bits==6) {
                        uint32_t h=w.high[b*32+(k/16)*16+lane];
                        q+=16*((h>>(2*(k%16)))&3);
                        if(q>=32) q-=64;
                    }
                    int c=gain*(w.bits==6?2*q+1-4*bias:2*q-15-bias);
                    int low=b*512+(k/4)*64+lane*4+k%4;
                    lo[low]=uint8_t(c);
                    int upper=(c-int(lo[low]))/256;
                    if(groups==16) hi[low]=uint8_t(upper);
                    else {
                        if(upper< -8 || upper>7) throw std::runtime_error("high nibble");
                        int high=b*256+(k/8)*64+lane*4+(k%8)/2;
                        hi[high]|=uint8_t((upper&15)<<(4*(k%2)));
                    }
                }
            }
        }
        int read(int output,int k) const {
            int block=output/16*64+k/32, lane=output%16;
            int low=block*512+(k%32)/4*64+4*lane+k%4;
            int high=block*256+(k%32)/8*64+4*lane+(k%8)/2;
            int v=(hi[high]>>(4*(k%2)))&15;
            return lo[low]+256*(v<8?v:v-16);
        }
    };

    static constexpr size_t plane_bytes=Layout::weights;
    std::vector<uint8_t> previous;
    pp::Group target{};
    template<class S>
    void preserve(S& s,int first,const pp::Group& g) {
        if(s.layer!=39 || first) return;
        if(!previous.empty() || g.count<2 || g.count>16 ||
           g.offset[1]>64 || g.offset[2]<=64 || g.weight[1]!=s.record(1))
            throw std::runtime_error("GU slot");
        previous.resize(4*plane_bytes);
        target=g;
        // Slots 2 and 3 are still the final Down slots at this point.
        // No host access to this vector until the sweep has drained.
        s.q.memcpy(previous.data(),s.scratch+plane_bytes,previous.size());
    }

    // At finish() the real last layer has completed. Reuse observer memory,
    // the last A8 bank and scratch with the original first group geometry.
    // None of these postflight outputs feed the prompt or the verifier.
    template<class S>
    void device(S& s,const Evidence& d,const float (&clean)[2][512],
                const float (&alt)[2][512]) {
        auto g=target;
        int n=g.offset[g.count], panel_count=g.padded[g.count]/8;
        auto row=host.at(64);
        if(s.layer!=39 || s.offset!=s.hits || !s.q.is_in_order() || s.reference ||
           !previous.size() || n>limit || n<=64 || panel_count>1088 ||
           g.owner(row.padded)!=1 || row.expert!=1 || row.token!=519 ||
           g.weight[1]!=s.record(1) || g.padded[1]+64-g.offset[1]!=row.padded)
            throw std::runtime_error("group reconstruction");
        auto get=[&](int l,int e,int p) {
            return Layout::projection(Layout::expert({s.map,Layout::total_bytes},l,e),l,p);
        };
        std::vector<uint8_t> fresh(4*plane_bytes), view(4*plane_bytes);
        for(int p=0;p<2;++p) {
            const Image now(get(39,1,p)), before(get(38,244+p,2));
            const auto* old=previous.data()+2*p*plane_bytes;
            if(std::memcmp(old,before.lo.data(),plane_bytes) ||
               std::memcmp(old+plane_bytes,before.hi.data(),plane_bytes))
                throw std::runtime_error("prior Down bytes");
            auto* at=fresh.data()+2*p*plane_bytes;
            std::memcpy(at,now.lo.data(),plane_bytes);
            std::memcpy(at+plane_bytes,now.hi.data(),plane_bytes/2);
        }
        std::fprintf(stderr,"ROWPRIOR %d %d %d %d %d %d %zu\n",g.count,n,panel_count,
                     g.offset[1],g.offset[2],row.padded,previous.size());
        auto& q=s.q;
        auto signs=s.device_signs+39*2560+width;
        std::vector<int> index(n);
        for(int i=0;i<n;++i) index[i]=host.at(i).token;
        q.memcpy(tokens,index.data(),n*sizeof(int)).wait_and_throw();
        for(int mask:{0,1,2,3,0}) {
            // Re-expand even for mask=3. Copy old slots at the explicit
            // boundary only; a fresh control follows the joint replacement.
            std::fill(view.begin(),view.end(),0x5a);
            pp::Panel record;
            float y[width], cpu[width], v[512];
            try {
                q.memset(panels,0xff,panel_count*sizeof(pp::Panel));
                q.memset(out,0xff,n*width*sizeof(float));
                q.memset(s.scratch,0x7f,4*g.count*plane_bytes);
                pp::gather<128>(q,g,tokens,s.bank,panels);
                pp::replay_inject<false,false,2>(s.scratch,q,g,panels,out,previous.data(),mask);
                // This capture is after the consumer, not evidence of which
                // values the unmodified launch read during a rare failure.
                q.memcpy(view.data(),s.scratch+plane_bytes,view.size());
                pp::pack<true,32,4>(q,g,nullptr,tokens,signs,panels);
                pp::byte_product<true,true,1>(s.scratch,q,g,panels,out);
                q.memcpy(&record,panels+row.padded/8,sizeof(record));
                q.memcpy(y,out+64*width,sizeof(y)).wait_and_throw();
            } catch(...) {
                q.wait();
                throw;
            }
            for(int p=0;p<2;++p) {
                auto* ref=(mask&(1<<p))?previous.data():fresh.data();
                size_t i=2*p*plane_bytes;
                if(std::memcmp(view.data()+i,ref+i,plane_bytes+plane_bytes/2))
                    throw std::runtime_error("injection bytes");
            }
            int m=row.padded%8;
            const float* gate=(mask&1)?alt[0]:clean[0];
            const float* up=(mask&2)?alt[1]:clean[1];
            if(record.invalid[m] || differs(record.gate+m*512,gate,512) ||
               differs(record.up+m*512,up,512)) throw std::runtime_error("injected GU");
            for(int i=0;i<512;++i) v[i]=row_swiglu(gate[i],up[i]);
            pp::Token a{};
            pack(v,s.signs.data()+39*2560+width,a);
            for(int i=0;i<128;++i)
                if(a.a[i]!=record.a[(i/8*8+m)*8+i%8]) throw std::runtime_error("injected A8");
            for(int i=0;i<16;++i)
                if(a.sum[i]!=record.sum[8*i+m]) throw std::runtime_error("injected sums");
            dot(get(39,1,2),a.a,a.step,cpu);
            if(word(a.step)!=word(record.step[m]) || differs(y,cpu,width) ||
               (!mask && differs(y,d.side[0].y,width)))
                throw std::runtime_error("injected Down");
            std::fprintf(stderr,"ROWDEVICE %d %08x %08x %08x %08x %08x\n",mask,
                word(record.gate[m*512]),word(record.up[m*512]),word(record.step[m]),
                word(y[0]),fingerprint(y,width));
        }
    }

    template<class S>
    void reconstruct(S& s,const Evidence& d) {
        if(current_slot!=1 || prior_group[2]!=244 || prior_group[3]!=245)
            throw std::runtime_error("unexpected Down users");
        auto get=[&](int l,int e,int p) {
            return Layout::projection(Layout::expert({s.map,Layout::total_bytes},l,e),l,p);
        };
        const auto& a=d.token_a;
        float clean[2][512], alt[2][512];
        for(int p=0;p<2;++p) {
            const auto w=get(39,1,p);
            const Image expected(w), old(get(38,244+p,2));
            dot(w,a.a,a.step,clean[p]);
            for(int j=0;j<512;++j) {
                int32_t fresh=0, stale=0;
                for(int i=0;i<width;++i) {
                    int x=a8(a,i);
                    fresh+=x*expected.read(j,i);
                    stale+=x*old.read(j,i);
                }
                float unit=fp16(w.unit[j]);
                if(word((float(fresh)*unit)*a.step)!=word(clean[p][j]) ||
                   (!j && stale!=(p?459793:92776)))
                    throw std::runtime_error("strip control");
                alt[p][j]=(float(stale)*unit)*a.step;
            }
            std::fprintf(stderr,"ROWIMAGE %d %d %08x %08x %08x %08x\n",p,
                         differs(clean[p],alt[p],512),word(clean[p][0]),word(alt[p][0]),
                         fingerprint(clean[p],512),fingerprint(alt[p],512));
        }
        auto w=get(39,1,2);
        const float* signs=s.signs.data()+39*2560+width;
        int step_hits=0, output_hits=0, joint=0;
        for(int g=0;g<=32;++g) for(int u=0;u<=32;++u) {
            float v[512];
            for(int j=0;j<512;++j)
                v[j]=row_swiglu((j<16*g?alt:clean)[0][j],(j<16*u?alt:clean)[1][j]);
            pp::Token t{};
            pack(v,signs,t);
            // Only column 0 of Y was ever observed in the historical run.
            Projection first=w;
            first.n=1;
            float y;
            dot(first,t.a,t.step,&y);
            if(!std::isfinite(y) || !std::isfinite(t.step) ||
               (!g && !u && (word(t.step)!=0x37170649u || word(y)!=0x3f834d2bu)))
                throw std::runtime_error("Down control");
            const bool dt=word(t.step)==0x380f055du, dy=word(y)==0x400fd0f0u;
            step_hits+=dt;
            output_hits+=dy;
            joint+=g && u && dt && dy;
            if((!(g%32) && !(u%32)) || dt || dy) {
                float full[width];
                dot(w,t.a,t.step,full);
                if(word(full[0])!=word(y)) throw std::runtime_error("Down prefix");
                std::fprintf(stderr,"ROWCHAIN %d %d %08x %08x %08x\n",g,u,word(t.step),word(y),
                             fingerprint(full,width));
            }
        }
        std::fprintf(stderr,"ROWPREFIXES 1089 %d %d %d\n",step_hits,output_hits,joint);
        device(s,d,clean,alt);
    }

    template<class S>
    void search(S& s,const Evidence& d) {
        if(!d.present || d.row!=64 || d.token!=519 || d.expert!=1 ||
           word(d.token_a.step)!=0x36d62a54u || current_slot<0 || 2*current_slot+1>=prior_count)
            throw std::runtime_error("fixed row search");
        const auto& a=d.token_a;
        auto weights=[&](int l,int e,int role) {
            return Layout::projection(Layout::expert({s.map,Layout::total_bytes},l,e),l,role);
        };
        for(int l:{38,39})
            if(s.cache[l].records[1]!=s.weights+Layout::stride(l) ||
               captured[l-38].size()!=width) throw std::runtime_error("slab identity");
        const auto& copy=captured[1][519];
        if(differs(a.a,copy.a,512) || differs(a.sum,copy.sum,64) ||
           word(a.step)!=word(copy.step) || a.invalid || copy.invalid)
            throw std::runtime_error("fixed token bank");
        int coeff[2][width], lows[2]{},highs[2]{};
        for(int p=0;p<2;++p) {
            const auto w=weights(39,1,p);
            if(w.k!=width || w.n!=512 || w.bits!=4) throw std::runtime_error("GU projection");
            for(int i=0;i<width;++i) {
                int c=coefficient(w.tags[16*(i/32)],raw(w,0,i));
                coeff[p][i]=c;
                lows[p]+=a8(a,i)*(c&255);
                highs[p]+=a8(a,i)*((c-(c&255))/256);
            }
            int acc=lows[p]+256*highs[p];
            if(acc!=(p?-11247:34885) ||
               word((float(acc)*fp16(w.unit[0]))*a.step)!=(p?0xbd78855eu:0x3e4abae0u) ||
               word((float(p?459793:92776)*fp16(w.unit[0]))*a.step)!=(p?0x401ebf89u:0x3f06ca05u))
                throw std::runtime_error("projection control");
        }
        std::fprintf(stderr,"ROWPLANEPART %d %d %d %d %d %d %d\n",current_slot,
                     prior_group[2*current_slot],prior_group[2*current_slot+1],
                     lows[0],highs[0],lows[1],highs[1]);

        // Plant the target at two distinct block indices. Only one
        // interval (17..41) can include both without the outside
        // cancellation terms.
        Change sentinel;
        sentinel.part[0][18]=57891; sentinel.part[0][17]=-57891;
        sentinel.part[1][41]=471040; sentinel.part[1][42]=-471040;
        Hits known;
        sentinel.examine(known,519);
        if(known.tests!=2080 || known.both!=1 || known.source!=519 ||
           known.start!=17 || known.stop!=41) throw std::runtime_error("interval detector");
        Hits hits[12];
        for(int l:{38,39}) for(int t=0;t<width;++t) {
            const auto& b=captured[l-38][t];
            if(b.invalid || !std::isfinite(b.step)) throw std::runtime_error("invalid bank");
            Change x;
            for(int i=0;i<width;++i) {
                int delta=a8(b,i)-a8(a,i);
                for(int p=0;p<2;++p) x.part[p][1+i/32]+=delta*coeff[p][i];
            }
            int src=l*width+t;
            x.examine(hits[0],src);
            hits[1].test(34885+x.part[0][64],-11247+x.part[1][64],src,0,64);
        }
        // Unit and step stay fixed. Model a span of whole K=32 blocks at
        // once in both projections. The planes use unsigned low bytes and
        // signed upper nibbles in separate 1 MiB halves of each 2 MiB slot.
        for(int l:{38,39}) for(int e=0;e<256;++e) {
            Change changes[5];
            for(int p=0;p<2;++p) {
                const auto orig=weights(39,1,p), other=weights(l,e,p);
                for(int i=0;i<width;++i) {
                    int at=16*(i/32), v=raw(other,0,i);
                    int c=coeff[p][i], alt=coefficient(other.tags[at],v);
                    int diff=alt-c, low=(alt&255)-(c&255);
                    int deltas[5]={diff,low,diff-low,coefficient(orig.tags[at],v)-c,
                                   coefficient(other.tags[at],raw(orig,0,i))-c};
                    for(int j=0;j<5;++j) changes[j].part[p][1+i/32]+=a8(a,i)*deltas[j];
                }
            }
            for(int j=0;j<5;++j) changes[j].examine(hits[2+j],l*256+e);
        }
        // The preceding expansion is a Down product (s8 upper plane).
        // In a stale half of that slot the old byte and old nibble select
        // different K coordinates. Check zeroed planes separately.
        Change prev[5];
        for(int p=0;p<2;++p) {
            const auto down=weights(38,prior_group[2*current_slot+p],2);
            if(down.k!=512 || down.n!=width || down.bits!=6) throw std::runtime_error("Down geometry");
            auto at=[&](int tile,int k) {
                return coefficient(down.tags[16*tile],raw(down,16*(tile/16),32*(tile%16)+k),true);
            };
            for(int i=0;i<width;++i) {
                const int t=i/32,r=i%32;
                int lower=at(t,r)&255;
                int hb=at(t/2,16*(t%2)+r/2);
                int nibble=(uint32_t(hb)>>(8+4*(r%2)))&15;
                int upper=256*((nibble^8)-8);
                int c=coeff[p][i], cl=c&255, ch=c-cl;
                int deltas[5]={lower+upper-c,lower-cl,upper-ch,-cl,-ch};
                for(int j=0;j<5;++j) prev[j].part[p][1+t]+=a8(a,i)*deltas[j];
            }
        }
        for(int j=0;j<5;++j) prev[j].examine(hits[7+j],current_slot);
        for(int j=0;j<12;++j) hits[j].print(j);
    }

    template<class S>
    void snapshot(S& s,const uint16_t* x) {
        input=x;
        s.q.memcpy(initial,x,s.n*width*sizeof(uint16_t));
    }

    template<class S>
    void boundary(S& s,const float* acc) {
        if(s.layer>=38) {
            auto& b=captured[s.layer-38];
            if(!b.empty()) throw std::runtime_error("duplicate bank");
            b.resize(s.n);
            s.q.memcpy(b.data(),s.bank,s.n*sizeof(pp::Token));
        }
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
        details=s.template allocate<Evidence>(41);
        saved=s.template allocate<int>(1);
        image=s.template allocate<uint8_t>(2*Layout::stride(39));
        initial=s.template allocate<uint16_t>(s.n*width);
        s.q.memset(details,0,41*sizeof(Evidence));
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
        capture(s,first,rows,group,ids);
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
        std::vector<Evidence> all(41);
        s.q.memcpy(all.data(),details,all.size()*sizeof(Evidence)).wait_and_throw();
        for(int i=0;i<=40;++i) {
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
            if(d.present) {
                if(d.present!=1 || d.token<0 || d.token>=s.n || d.row<0 || d.row>=s.hits ||
                   (i==40 && (d.token!=519 || d.expert!=1)))
                    throw std::runtime_error("misidentified PP product evidence");
                diagnose(s,i,d,owner,image);
                auto ptr=s.cache[std::min(i,39)].records[d.expert];
                auto addr=reinterpret_cast<uintptr_t>(ptr),base=reinterpret_cast<uintptr_t>(s.weights);
                int slab=-1;
                const size_t stride=Layout::stride(std::min(i,39));
                if(addr>=base && addr-base<256*stride) {
                    if((addr-base)%stride) throw std::runtime_error("unaligned PP record");
                    slab=int((addr-base)/stride);
                }
                std::fprintf(stderr,"ROWSOURCE %d %d\n",i,slab);
            }
        }
        if(first!=owner) throw std::runtime_error("missing first weight sample");
        search(s,all[40]);
        reconstruct(s,all[40]);
    }
};
