#pragma once
void cpu_chain(const uint8_t*,int,const float*,const float*,float*,float*,float);

namespace {
void compact_decode(sycl::queue& q,Plan plan,Scratch mem,int layer,
                    const float* signs,const float* input,float* output,unsigned* status) {
    if(!MixedLayout::compact(layer)) throw std::invalid_argument("compact layer");
    auto sign=signs+layer*2560;
    prepare<false,true>(q,8,input,sign,mem,plan);
    q.parallel_for(sycl::nd_range<1>(64*64,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(),e=id/64,strip=id%32,role=id%64/32;
        if(e>=*plan.count) return;
        auto base=reinterpret_cast<const uint8_t*>(plan.ptr[e])+role*compact;
        int first=plan.start[e],end=plan.start[e+1];
        if(end-first==8) {
            compact_tile<8>(first,strip,role,base,plan,mem);
            return;
        }
        for(;first+4<=end;first+=4) compact_tile<4>(first,strip,role,base,plan,mem);
        if(first+2<=end) {
            compact_tile<2>(first,strip,role,base,plan,mem);
            first+=2;
        }
        if(first<end) compact_tile<1>(first,strip,role,base,plan,mem);
    });
    prepare<true,false,true>(q,8,input,sign+2048,mem,plan,status,layer);
    project_device<true,true,true,false,compact>(q,8,plan,mem,output);
}

void compact_prefill(sycl::queue& q,pp::Group g,const int* tok,const pp::Token* bank,
                     pp::Panel* panels,size_t capacity,const float* down_sign,
                     uint32_t* scratch,size_t words,float* y) {
    if(!q.is_in_order() || g.count<1 || g.count>16 ||
       size_t(g.padded[g.count]/8)>capacity || words<pp::byte_scratch_words ||
       !tok || !bank || !panels || !down_sign || !scratch || !y)
        throw std::invalid_argument("mixed PP shape");
    pp::gather<128>(q,g,tok,bank,panels);
    project<3>(q,g,panels,scratch);
    pp::pack<true,32,4>(q,g,nullptr,tok,down_sign,panels);
    pp::byte_product<true,true,1,compact>(scratch,q,g,panels,y);
}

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
    explicit Chain(Device& d,const std::string& root):signs(Layout::sign_count) {
        std::ifstream in(root+"/row-signs.bin",std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(signs.data()),signs.size()*4))
            throw std::runtime_error("rotation read");
        sign_dev=d.alloc<float>(signs.size());
        input=d.alloc<float>(capacity*k);
        halves=d.alloc<uint16_t>(capacity*k);
        tok=d.alloc<int>(rows);
        dst=d.alloc<int>(rows);
        start=d.alloc<int>(count+1);
        length=d.alloc<int>(1);
        pointers=d.alloc<unsigned long long>(count);
        bank=d.alloc<pp::Token>(capacity);
        links=d.alloc<pp::Link>(rows);
        y=d.alloc<float>((rows+1)*k);
        acc=d.alloc<float>(capacity*k);
        weights=d.alloc<float>(rows);
        report=d.alloc<unsigned>(42);
        d.q.memcpy(sign_dev,signs.data(),signs.size()*4).wait_and_throw();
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
            if(MixedLayout::compact(l)) compact_decode(q,plan,mem,l,sign_dev,input,y,report);
            else grouped<true,true,true,false>(q,l,8,plan,false,sign_dev,input,mem,y,report);
            unsigned counters[42];
            q.memcpy(counters,report,sizeof counters);
            q.memcpy(result.data(),y,result.size()*4).wait_and_throw();
            if(counters[0] || counters[1]!=1 || counters[2+l]!=1) throw std::runtime_error("TG status");
            for(int r=0;r<n;r++) compare("TG",l,result.data()+dest[r]*k,ref.data()+r*k,k);
            guard();
        }
        q.memset(y,255,result.size()*4);
        pp::prepare_bank(q,l,tokens_n,halves,sign_dev,bank);
        if(MixedLayout::compact(l))
            compact_prefill(q,group,tok,bank,panels,used,sign_dev+l*2560+2048,scratch,pp::byte_scratch_words,y);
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
    }
};
}
