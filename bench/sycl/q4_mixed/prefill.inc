#include "strata/kernels/iq_dequant_expert.hpp"

// Prefill only. Q4 lanes expand both nibbles from four bytes.
// Q6 and Q8 lanes keep the previous strided mapping.
template<int F>
static void prefill_run8(const Byte* w,int index,sycl::half* out) {
    w+=(F/8)*(index/256);
    int lane=index%32;
    if constexpr(F==q4) {
        const int pair=lane/8, start=(lane%8)*4;
        auto s=w+4;
        uint32_t codes;
        __builtin_memcpy(&codes,w+16+pair*32+start,4);
#pragma unroll
        for(int hi=0;hi<2;++hi) {
            int g=pair*2+hi;
            int sc=g<4?s[g]&63:(s[g+4]&15)+16*(s[g-4]>>6);
            int mn=g<4?s[g+4]&63:(s[g+4]>>4)+16*(s[g]>>6);
            float mul=fp16(w)*sc,bias=fp16(w+2)*mn;
            sycl::vec<sycl::half,4> v;
#pragma unroll
            for(int j=0;j<4;++j)
                v[j]=sycl::half(mul*((codes>>(j*8+hi*4))&15)-bias);
            __builtin_memcpy(out-lane+32*g+start,&v,8);
        }
        return;
    } else {
#pragma unroll
        for(int g=0;g<8;++g) {
            float y;
            if constexpr(F==q8) {
                y=fp16(w+34*g)*int8_t(w[34*g+2+lane]);
            } else {
                static_assert(F==q6);
                int lo=(w[64*(g/4)+32*(g%2)+lane]>>(4*((g/2)%2)))&15;
                int hi=(w[128+32*(g/4)+lane]>>(2*(g%4)))&3;
                y=fp16(w+208)*int8_t(w[192+2*g+lane/16])*(lo+16*hi-32);
            }
            out[g*32]=sycl::half(y);
        }
    }
}

static constexpr int elements=n*rows;
template<int Gate,int Up,int Down>
static void prefill_expand(sycl::queue& q,const Byte* base,uint16_t* dst) {
    q.parallel_for(sycl::nd_range<1>{3*elements/8,128},[=](sycl::nd_item<1> item)
                   [[sycl::reqd_sub_group_size(16)]] {
        int id=item.get_global_linear_id();
        int i=(id/32)*256+id%32;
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
