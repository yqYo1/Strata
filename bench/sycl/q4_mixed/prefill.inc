#include "strata/kernels/iq_dequant_expert.hpp"

// Prefill only. One lane owns eight contiguous output weights. Separate
// projections into grid regions to keep each subgroup on a single format.
template<int F>
static void prefill_run8(const Byte* w,int index,sycl::half* out) {
    sycl::vec<sycl::half,8> values;
    if constexpr(F==q8) {
        w+=34*(index/32);
        float scale=fp16(w);
#pragma unroll
        for(int j=0;j<8;++j) values[j]=sycl::half(scale*int8_t(w[2+index%32+j]));
    } else {
        w+=(F/8)*(index/256);
        int pos=index%256, group=pos/32;
        if constexpr(F==q4) {
            auto s=w+4;
            int sc=group<4?s[group]&63:(s[group+4]&15)+16*(s[group-4]>>6);
            int mn=group<4?s[group+4]&63:(s[group+4]>>4)+16*(s[group]>>6);
            float mul=fp16(w)*sc, bias=fp16(w+2)*mn;
#pragma unroll
            for(int j=0;j<8;++j) {
                int code=(w[16+32*(group/2)+pos%32+j]>>(4*(group%2)))&15;
                values[j]=sycl::half(mul*code-bias);
            }
        } else {
            static_assert(F==q6);
            int part=pos/128;
            float mul=fp16(w+208)*int8_t(w[192+pos/16]);
#pragma unroll
            for(int j=0;j<8;++j) {
                int lo=(w[64*part+32*(group%2)+pos%32+j]>>(4*((group/2)%2)))&15;
                int hi=(w[128+32*part+pos%32+j]>>(2*(group%4)))&3;
                values[j]=sycl::half(mul*(lo+16*hi-32));
            }
        }
    }
    values.store(0,sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(out));
}

static constexpr int elements=n*rows;
template<int Gate,int Up,int Down>
static void prefill_expand(sycl::queue& q,const Byte* base,uint16_t* dst) {
    q.parallel_for(sycl::nd_range<1>{3*elements/8,128},[=](sycl::nd_item<1> item)
                   [[sycl::reqd_sub_group_size(16)]] {
        int i=item.get_global_linear_id()*8;
        int col=i%elements;
        auto y=reinterpret_cast<sycl::half*>(dst);
        auto gu=y+2*(col/n)*n+col%n;
        if(i<elements) prefill_run8<Gate>(base,col,gu);
        else if(i<2*elements) prefill_run8<Up>(base+Gate*rows,col,gu+n);
        else prefill_run8<Down>(base+(Gate+Up)*rows,col,y+2*elements+col);
    });
}

static int prefill_check(sycl::queue& q,const unbound::Weights& model,bool trace) {
    constexpr int count=32;
    auto out=sycl::malloc_device<uint16_t>(3*elements+32,q);
    auto buf=sycl::malloc_device<Byte>(count*rows*3*q8,q);
    if(!out||!buf) return 47;
    std::vector<uint16_t> got(3*elements+32);
    for(int l:{0,4,10,31,39}) {
        auto native=model.layer(l,false), mixed=model.layer(l,true);
        int down=native.roles[2].bytes()/rows;
        auto step=[&](int arm,int e) {
            auto& w=arm==2?mixed:native;
            auto p=buf+e*w.bytes();
            if(arm==0) {
                strata::kernels::iq_dequant_expert_f16(w.roles[0].type,w.roles[2].type,
                    p,p+w.roles[0].bytes(),p+w.roles[0].bytes()+w.roles[1].bytes(),
                    rows,n,out,out+2*elements,&q);
            } else if(l==39) prefill_expand<q8,q8,q8>(q,p,out);
            else if(l>=10) (down==q6?prefill_expand<q4,q4,q6>:prefill_expand<q4,q4,q4>)(q,p,out);
            else if(arm==2) (down==q6?prefill_expand<q4,q8,q6>:prefill_expand<q4,q8,q4>)(q,p,out);
            else (down==q6?prefill_expand<q8,q8,q6>:prefill_expand<q8,q8,q4>)(q,p,out);
        };
        auto load=[&](const unbound::Layer& w) {
            std::vector<Byte> packed(w.bytes()*count);
            w.pack(0,count,packed);
            q.memcpy(buf,packed.data(),packed.size()).wait_and_throw();
        };
        int arms=l<10?3:2;
        for(int a=0;a<arms;++a) {
            auto& w=a==2?mixed:native;
            load(w);
            for(int e:{0,31}) {
                q.memset(out,255,got.size()*2);
                step(a,e);
                q.memcpy(got.data(),out,got.size()*2).wait_and_throw();
                for(int r=0;r<3;++r) {
                    const auto& role=w.roles[r];
                    auto p=role.expert(e).data();
                    for(int j=0;j<elements;++j) {
                        int dst=r==2?2*elements+j:((j/n)*2+r)*n+j%n;
                        auto expected=_cvtss_sh(float(value(p,role.bytes()/rows,j)),0);
                        if(got[dst]!=expected) {
                            fprintf(stderr,"prefill mismatch l%d a%d e%d r%d j%d %04x %04x\n",
                                    l,a,e,r,j,got[dst],expected);
                            return 48;
                        }
                    }
                }
                for(size_t j=3*elements;j<got.size();++j) if(got[j]!=65535) return 49;
                printf("expanded %d %d %d\n",l,a,e);
            }
        }
        if(trace) continue;
        for(int round=0;round<4;++round) for(int k=0;k<2*arms;++k) {
            int a=std::min(k,2*arms-1-k);
            load(a==2?mixed:native);
            for(int e=0;e<count;++e) step(a,e);
            q.wait_and_throw();
            auto start=std::chrono::steady_clock::now();
            for(int j=0;j<4*count;++j) step(a,j%count);
            q.wait_and_throw();
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            printf("expand_us %d %d %d %.4f\n",l,round,a,us/(4*count));
        }
    }
    sycl::free(buf,q);
    sycl::free(out,q);
    return 0;
}
