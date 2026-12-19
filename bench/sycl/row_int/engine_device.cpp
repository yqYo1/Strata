#include "engine_device.hpp"
#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include <cstdio>
#include <cstdlib>

namespace row_engine {
using namespace strata::sycl_backend::qwen4_row;
struct Buffer {
    float signs[Layout::sign_count];
    decode::Packed<2048> x[8];
    decode::Hidden hit[64];
    unsigned status[42]; // invalid, nonempty GPU groups, then visits by layer
};

struct Audit {
    decode::Packed<2048> x[8];
    decode::Hidden hit[64];
    float output[64*2048];
    unsigned rows;
};

static int packing() {
    static const int mode=[] {
        auto v=std::getenv("STRATA_ROW_PACK");
        if(!v) return 0;
        if(*v<'0' || *v>'2' || v[1]) throw std::runtime_error("decode packing mode");
        return *v-'0';
    }();
    return mode;
}

static int transform() {
    static const int mode=[] {
        auto v=std::getenv("STRATA_ROW_FWHT");
        if(!v) return 0;
        if(*v<'0' || *v>'7' || v[1] || packing()!=1)
            throw std::runtime_error("decode transform mode");
        return *v-'0';
    }();
    return mode;
}

static bool audit() { return packing()==2 || transform()==7; }
size_t scratch_bytes() { return sizeof(Buffer)+(audit()?sizeof(Audit):0); }

void init(sycl::queue& q,void* ptr) {
    auto b=static_cast<Buffer*>(ptr);
    if(!q.is_in_order() || !b || uintptr_t(b)%alignof(Buffer))
        throw std::runtime_error("row trial scratch");
    q.memcpy(b->signs,signs(),sizeof(b->signs)).wait_and_throw();
    q.memset(b->status,0,sizeof(b->status)).wait_and_throw();
    if(packing()) {
        auto widths=q.get_device().get_info<sycl::info::device::sub_group_sizes>();
        if(widths.empty()) throw std::runtime_error("no decode subgroups");
        for(auto width:widths)
            if(width!=8 && width!=16 && width!=32) throw std::runtime_error("decode packing subgroup");
    }
    if(audit()) q.memset(b+1,0,sizeof(Audit)).wait_and_throw();
}

void grouped(sycl::queue& q,int layer,int n,const unsigned long long* gp,const int* gs,
             const int* gn,const int* dst,const int* tok,bool staged,const float* x,
             void* ptr,float* out) {
    auto b=static_cast<Buffer*>(ptr);
    decode::Plan plan{gp,gs,gn,dst,tok};
    decode::Scratch mem{b->x,b->hit};
    auto run=[&]<int I,int H>(decode::Scratch scratch,float* dest) {
        decode::grouped<true,true,I,H>(q,layer,n,plan,staged,b->signs,x,scratch,dest);
    };
    auto select=[&](int arm,decode::Scratch scratch,float* dest) {
        switch(arm) {
            case 0: run.template operator()<0,0>(scratch,dest); break;
            case 1: run.template operator()<1,1>(scratch,dest); break;
            case 2: run.template operator()<2,2>(scratch,dest); break;
            case 3: run.template operator()<3,3>(scratch,dest); break;
            case 4: run.template operator()<4,4>(scratch,dest); break;
            case 5: run.template operator()<4,0>(scratch,dest); break;
            case 6: run.template operator()<0,4>(scratch,dest); break;
        }
    };
    if(packing()) select(transform()==7?4:transform(),mem,out);
    else decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,mem,out);
    if(audit()) {
        auto a=reinterpret_cast<Audit*>(b+1);
        // The reference input must survive into the staged call. All
        // audited variants have identical packed inputs after comparison.
        for(int arm=0;arm<(transform()==7?7:1);++arm) {
            if(arm==4) continue;
            if(transform()==7) select(arm,{a->x,a->hit},a->output);
            else decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,{a->x,a->hit},a->output);
            q.parallel_for(sycl::range<1>(n*8*2048),[=](sycl::id<1> idx) {
                int j=idx[0]/2048,k=idx[0]%2048;
                auto same=[](float u,float v) {
                    return sycl::isfinite(u) && sycl::bit_cast<unsigned>(u)==sycl::bit_cast<unsigned>(v);
                };
                auto packed=[&](const auto& u,const auto& v) {
                    return (k>=int(sizeof(u.a)/4) || u.a[k]==v.a[k]) &&
                           (k>=int(sizeof(u.sums)/4) || u.sums[k]==v.sums[k]) &&
                           (k || (same(u.step,v.step) && !u.invalid && !v.invalid));
                };
                bool ok=staged || j>=n || packed(b->x[j],a->x[j]);
                if(*gn && j>=gs[0] && j<gs[*gn]) {
                    int pos=dst[j]*2048+k;
                    ok=ok && same(out[pos],a->output[pos]) && packed(b->hit[j].mid,a->hit[j].mid) &&
                       (k>=512 || (same(b->hit[j].gate[k],a->hit[j].gate[k]) &&
                                   same(b->hit[j].up[k],a->hit[j].up[k])));
                }
                if(!ok) sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                        sycl::access::address_space::global_space>(b->status[0]).store(1);
            });
        }
        q.single_task([=] { if(*gn) a->rows+=gs[*gn]-gs[0]; });
    }
    q.single_task([=] {
        if(!staged) {
            ++b->status[layer+2];
            for(int i=0;i<n;++i) b->status[0]|=b->x[i].invalid;
        }
        if(*gn) {
            ++b->status[1];
            for(int i=gs[0];i<gs[*gn];++i) b->status[0]|=b->hit[i].mid.invalid;
        }
    });
}

bool verify(sycl::queue& q,void* ptr) {
    unsigned s[42];
    q.memcpy(s,static_cast<Buffer*>(ptr)->status,sizeof(s)).wait_and_throw();
    if(s[0] || !s[1] || !s[2]) return false;
    for(int l=1;l<40;++l) if(s[l+2]!=s[2]) return false;
    std::fprintf(stderr,"ROWGPU visits=%u groups=%u\n",s[2],s[1]);
    if(audit()) {
        auto a=reinterpret_cast<Audit*>(static_cast<Buffer*>(ptr)+1);
        unsigned rows;
        q.memcpy(&rows,&a->rows,sizeof(rows)).wait_and_throw();
        std::fprintf(stderr,"ROWPACK %u\n",rows);
    }
    return true;
}
}
