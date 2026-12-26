#pragma once
void cpu_chain(const uint8_t*,int,const float*,const float*,float*,float*,float);

namespace {
void compare(const char* stage,int layer,const float* got,const float* expected,int count) {
    for(int i=0;i<count;i++) {
        if(std::memcmp(got+i,expected+i,4)) {
            std::fprintf(stderr,"%s layer %d row %d col %d %a vs %a\n",stage,layer,i/k,i%k,
                         got[i],expected[i]);
            throw std::runtime_error("expert chain");
        }
    }
}

struct Chain {
    static constexpr int count=8, rows=153, capacity=64;
    std::vector<float> signs;
    float *sign_dev,*input,*y,*acc,*weights;
    uint16_t* halves;
    int *tok,*dst,*start,*length;
    unsigned long long* pointers;
    pp::Token* bank;
    pp::Link* links;
    unsigned* report;
    uint8_t* cpu_mask;
    float *mapped,*shared;
    explicit Chain(Device& d,const std::string& root):signs(Layout::sign_count) {
        std::ifstream in(root+"/row-signs.bin",std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(signs.data()),signs.size()*4))
            throw std::runtime_error("rotation read");
        sign_dev=d.alloc<float>(signs.size());
        input=d.alloc<float>(capacity*k);
        halves=d.alloc<uint16_t>(capacity*k);
        tok=d.alloc<int>(rows);
        dst=d.alloc<int>(rows);
        start=d.alloc<int>(65);
        length=d.alloc<int>(2);
        pointers=d.alloc<unsigned long long>(64);
        bank=d.alloc<pp::Token>(capacity);
        links=d.alloc<pp::Link>(rows);
        y=d.alloc<float>((rows+1)*k);
        acc=d.alloc<float>(capacity*k);
        weights=d.alloc<float>(rows);
        report=d.alloc<unsigned>(42);
        cpu_mask=d.alloc<uint8_t>(8);
        shared=d.alloc<float>(8*k);
        mapped=sycl::aligned_alloc_host<float>(64,64*k,d.q);
        if(!mapped) throw std::bad_alloc();
        d.allocated.push_back(mapped);
        d.q.memcpy(sign_dev,signs.data(),signs.size()*4).wait_and_throw();
    }

    // A resident and a staged launch have separate record and start
    // pointers but absolute offsets into the same tok/dst and hit arrays.
    void split(Device& d,int l,const uint8_t* host,uint8_t* data,Scratch mem,int width,int shape=0) {
        const size_t stride=MixedLayout::stride(l);
        constexpr int lengths[]={1,7,2,6,3,5,4,4,8,1,3,6,1,6,5,2};
        const int groups=shape==2?64:shape==1?16:8;
        int tokens[64],dest[64],starts[65]{};
        unsigned long long ptrs[64];
        std::vector<float> x(width*k),expected(width*k),extra(width*k),parts(8*width*k);
        std::vector<float> got((8*width+1)*k),scratch(k);
        std::mt19937 rng(570+l*8+width+shape*1024);
        float coeff[64];
        for(auto& v:x) v=float(int(rng()%65536)-32768)*0x1p-15f;
        for(auto& v:extra) v=float(int(rng()%1024)-512)*0x1p-12f;
        for(auto& v:coeff) v=float(1+rng()%127)*0x1p-9f;
        // Reuse sixteen records for the 64 independent singleton jobs.
        // Each token still uses eight distinct records.
        for(int e=0;e<groups;e++) {
            const int id=shape==2 ? (e+3*(e/8))%16 : e;
            const int length=shape==2?1:shape==1?lengths[e]:width;
            starts[e+1]=starts[e]+length;
            if(starts[e+1]>width*8) throw std::runtime_error("split extent");
            ptrs[e]=reinterpret_cast<uintptr_t>(data+stride*id);
            for(int m=0;m<length;m++) {
                int j=starts[e]+m;
                int t=tokens[j]=shape ? (3*j+5)%width : (m+e)%width;
                int slot=dest[j]=t*8+(3*(j/width)+5*t)%8;
                cpu_chain(host+id*stride,l,signs.data(),x.data()+t*k,parts.data()+slot*k,
                          scratch.data(),coeff[slot]);
            }
        }
        if(starts[groups]!=8*width) throw std::runtime_error("split coverage");
        for(int t=0;t<width;t++) for(int c=0;c<k;c++) {
            int base=t*8;
            float v=parts[base*k+c]*coeff[base];
            for(int r=1;r<8;r++) v=std::fma(parts[(base+r)*k+c],coeff[base+r],v);
            expected[t*k+c]=v+extra[t*k+c];
        }
        auto& q=d.q;
        q.memcpy(tok,tokens,width*8*4);
        q.memcpy(dst,dest,width*8*4);
        q.memcpy(start,starts,(groups+1)*sizeof(int));
        q.memcpy(pointers,ptrs,groups*sizeof(*ptrs));
        q.memcpy(shared,extra.data(),extra.size()*4);
        q.memcpy(weights,coeff,sizeof(coeff));
        const int cases[][2]={{0,0},{0,groups>8?16:5},{3,2},{5,0},
                              {groups==64?48:groups==16?5:7,groups==64?16:groups==16?11:1}};
        for(auto& sizes:cases) {
            int first=sizes[0], gpu_rows=starts[first+sizes[1]];
            uint8_t mask[8]{};
            std::memset(mapped,255,parts.size()*4);
            for(int j=gpu_rows;j<8*width;j++) {
                int slot=dest[j];
                mask[slot/8]|=1u<<(slot%8);
                std::memcpy(mapped+slot*k,parts.data()+slot*k,k*4);
            }
            q.memcpy(cpu_mask,mask,sizeof(mask));
            q.memcpy(length,sizes,sizeof(sizes));
            q.memset(report,0,42*4);
            q.memset(y,255,got.size()*4);
            q.memset(acc,255,expected.size()*4);
            q.memset(mem.hit,255,64*sizeof(Hidden));
            q.memset(mem.x,255,8*sizeof(Packed<k>));
            q.memset(input,255,8*k*4);
            q.memcpy(input,x.data(),x.size()*4);
            for(int stage=0;stage<2;stage++) {
                int offset=stage?first:0;
                Plan p{pointers+offset,start+offset,length+stage,dst,tok};
                const int narrow=(width==2 || width==3)?3:0;
                if(MixedLayout::compact(l))
                    grouped<true,false,true,true,true>(q,l,width,p,stage,sign_dev,input,mem,y,report,narrow);
                else grouped<true,false,true,true>(q,l,width,p,stage,sign_dev,input,mem,y,report,narrow);
                // The staged call must reuse packed input even if its source is gone.
                if(!stage) q.memset(input,255,x.size()*4);
            }
            combine<4>(q,width,cpu_mask,mapped,y,weights,shared,acc);
            unsigned counters[42];
            q.memcpy(counters,report,sizeof counters);
            q.memcpy(got.data(),y,got.size()*4).wait_and_throw();
            if(counters[0] || counters[1]!=unsigned((first>0)+(sizes[1]>0)) || counters[l+2]!=1)
                throw std::runtime_error("staged count");
            for(int i=0;i<40;i++)
                if(i!=l && counters[i+2]) throw std::runtime_error("wrong layer");
            for(int j=0;j<8*width;j++) {
                const auto pos=dest[j]*k;
                if(j<gpu_rows) compare("split",l,got.data()+pos,parts.data()+pos,k);
                else for(int c=0;c<k;c++) if(!std::isnan(got[pos+c]))
                    throw std::runtime_error("CPU slot overwritten");
            }
            for(int c=0;c<k;c++) if(!std::isnan(got[parts.size()+c]))
                throw std::runtime_error("split tail");
            q.memcpy(got.data(),acc,expected.size()*4).wait_and_throw();
            compare("combine",l,got.data(),expected.data(),int(expected.size()));
        }
    }

    void check(Device& d,int l,const uint8_t* host,uint8_t* data,Scratch mem,
               pp::Panel* panels,uint32_t* scratch,bool tail=false) {
        int tokens_n=tail?64:8;
        int sizes[]={1,31,33,64,3,4,17};
        auto& q=d.q;
        std::vector<uint16_t> fp16(tokens_n*k);
        std::vector<float> x(tokens_n*k),ref(rows*k),sum(tokens_n*k),result((rows+1)*k);
        std::mt19937 rng(l+912);
        for(int i=0;i<tokens_n*k;i++) {
            sycl::half v=i<k?0.f:float(int(rng()%65536)-32768)*0x1p-15f;
            std::memcpy(&fp16[i],&v,2);
            x[i]=float(v);
        }
        int tokens[rows],dest[rows],last[capacity];
        float prob[rows];
        pp::Link link[rows];
        pp::Group group;
        std::fill_n(last,capacity,-1);
        int n=0;
        int experts=tail?7:count;
        for(int e=0;e<experts;e++) {
            auto offset=e*MixedLayout::stride(l);
            int length=tail?sizes[e]:e+1;
            group.add(data+offset,length);
            for(int j=0;j<length;j++,n++) {
                int t=tokens[n]=(e+3*j)%tokens_n;
                dest[n]=tail?n:35-n;
                prob[n]=float(1+rng()%255)/2048;
                cpu_chain(host+offset,l,signs.data(),x.data()+t*k,ref.data()+n*k,sum.data()+t*k,prob[n]);
            }
        }
        if(n!=(tail?153:36)) throw std::runtime_error("routing");
        int used=group.padded[experts]/8;
        pp::link_rows(n,tokens,last,link);
        static_assert(sizeof(group.weight[0])==sizeof(unsigned long long));
        q.memcpy(tok,tokens,n*sizeof(int));
        q.memcpy(dst,dest,n*sizeof(int));
        q.memcpy(start,group.offset,(count+1)*4);
        q.memcpy(length,&experts,4);
        q.memcpy(pointers,group.weight,count*8);
        q.memcpy(input,x.data(),x.size()*4);
        q.memcpy(halves,fp16.data(),fp16.size()*2);
        q.memcpy(weights,prob,n*sizeof(float));
        q.memcpy(links,link,n*sizeof(pp::Link));
        q.memset(report,0,42*4);
        q.memset(y,255,result.size()*4);
        auto guard=[&] {
            for(int i=n*k;i<(n+1)*k;i++) if(!std::isnan(result[i])) throw std::runtime_error("tail");
        };
        if(!tail) {
            Plan plan{pointers,start,length,dst,tok};
            if(MixedLayout::compact(l)) grouped<true,true,true,false,true>(q,l,8,plan,false,sign_dev,input,mem,y,report);
            else grouped<true,true,true,false>(q,l,8,plan,false,sign_dev,input,mem,y,report);
            unsigned counters[42];
            q.memcpy(counters,report,sizeof counters);
            q.memcpy(result.data(),y,result.size()*4).wait_and_throw();
            if(counters[0] || counters[1]!=1 || counters[2+l]!=1) throw std::runtime_error("TG status");
            for(int r=0;r<n;r++) compare("TG",l,result.data()+dest[r]*k,ref.data()+r*k,k);
            guard();
        }
        q.memset(y,255,result.size()*4);
        q.memset(panels,255,used*sizeof(pp::Panel));
        pp::prepare_bank(q,l,tokens_n,halves,sign_dev,bank);
        if(MixedLayout::compact(l))
            pp::prefill_lut_grouped(q,l,group,tok,sign_dev,panels,used,y,bank,scratch,pp::byte_scratch_words);
        else pp::grouped_bytes<2,2,1>(q,l,group,tok,sign_dev,panels,used,y,bank,scratch,pp::byte_scratch_words);
        q.memset(acc,0,sum.size()*4);
        pp::accumulate<4>(q,n,links,weights,y,acc);
        std::vector<pp::Panel> panel(used);
        q.memcpy(panel.data(),panels,panel.size()*sizeof(pp::Panel));
        q.memcpy(x.data(),acc,sum.size()*4);
        q.memcpy(result.data(),y,result.size()*4).wait_and_throw();
        for(auto& p:panel) for(auto flag:p.invalid) if(flag) throw std::runtime_error("PP status");
        compare("PP",l,result.data(),ref.data(),n*k);
        guard();
        compare("accumulate",l,x.data(),sum.data(),tokens_n*k);
        if(MixedLayout::compact(l) && tail) {
            q.memset(y,255,result.size()*4);
            q.memset(panels,255,panel.size()*sizeof(pp::Panel));
            pp::prefill_lut_grouped<true>(q,l,group,tok,sign_dev,panels,used,y,bank,
                                          scratch,pp::byte_scratch_words);
            q.memcpy(panel.data(),panels,panel.size()*sizeof(pp::Panel));
            q.memcpy(result.data(),y,result.size()*4).wait_and_throw();
            for(auto& p:panel) for(auto flag:p.invalid) if(flag) throw std::runtime_error("PP reference status");
            compare("PP reference",l,result.data(),ref.data(),n*k);
            guard();
        }
    }
};
}
