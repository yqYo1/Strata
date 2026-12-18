#include "strata/kernels/iq_dequant_expert.hpp"

static constexpr int elements=n*rows;
static int prefill_check(sycl::queue& q,const unbound::Weights& model,bool trace) {
    constexpr int count=32;
    auto out=sycl::malloc_device<uint16_t>(3*elements+32,q);
    auto buf=sycl::malloc_device<Byte>(count*rows*3*q8,q);
    if(!out||!buf) return 47;
    std::vector<uint16_t> got(3*elements+32);
    for(int l:{0,4,10,31,39}) {
        const auto w=model.layer(l,false);
        auto step=[&](int e) {
            auto p=buf+e*w.bytes();
            strata::kernels::iq_dequant_expert_f16(w.roles[0].type,w.roles[2].type,
                p,p+w.roles[0].bytes(),p+w.roles[0].bytes()+w.roles[1].bytes(),
                rows,n,out,out+2*elements,&q);
        };
        auto load=[&](const unbound::Layer& w) {
            std::vector<Byte> packed(w.bytes()*count);
            w.pack(0,count,packed);
            q.memcpy(buf,packed.data(),packed.size()).wait_and_throw();
        };
        {
            load(w);
            for(int e:{0,31}) {
                q.memset(out,255,got.size()*2);
                step(e);
                q.memcpy(got.data(),out,got.size()*2).wait_and_throw();
                for(int r=0;r<3;++r) {
                    const auto& role=w.roles[r];
                    auto p=role.expert(e).data();
                    for(int j=0;j<elements;++j) {
                        int dst=r==2?2*elements+j:((j/n)*2+r)*n+j%n;
                        auto expected=_cvtss_sh(float(value(p,role.bytes()/rows,j)),0);
                        if(got[dst]!=expected) {
                            fprintf(stderr,"prefill mismatch l%d a%d e%d r%d j%d %04x %04x\n",
                                    l,trace,e,r,j,got[dst],expected);
                            return 48;
                        }
                    }
                }
                for(size_t j=3*elements;j<got.size();++j) if(got[j]!=65535) return 49;
                printf("expanded %d %d %d\n",l,trace,e);
            }
        }
    }
    sycl::free(buf,q);
    sycl::free(out,q);
    return 0;
}
