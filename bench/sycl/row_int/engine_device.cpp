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
    Buffer ref;
    float output[64*2048];
    unsigned counts[9];
};
static bool audit() {
    static const bool enabled=std::getenv("STRATA_ROW_TILE_CHECK")!=nullptr;
    return enabled;
}
size_t scratch_bytes() { return sizeof(Buffer)+(audit()?sizeof(Audit):0); }

void init(sycl::queue& q,void* ptr) {
    auto b=static_cast<Buffer*>(ptr);
    if(!q.is_in_order() || !b || uintptr_t(b)%alignof(Buffer))
        throw std::runtime_error("row trial scratch");
    q.memcpy(b->signs,signs(),sizeof(b->signs)).wait_and_throw();
    q.memset(b->status,0,sizeof(b->status)).wait_and_throw();
    if(audit()) q.memset(b+1,0,sizeof(Audit)).wait_and_throw();
}

void grouped(sycl::queue& q,int layer,int n,const unsigned long long* gp,const int* gs,
             const int* gn,const int* dst,const int* tok,bool staged,const float* x,
             void* ptr,float* out) {
    auto b=static_cast<Buffer*>(ptr);
    static const int mode=[] {
        const auto v=std::getenv("STRATA_ROW_TILE");
        if(!v) return 0;
        if(*v<'0' || *v>'3' || v[1]) throw std::runtime_error("tile mode");
        return *v-'0';
    }();
    decode::Plan plan{gp,gs,gn,dst,tok};
    decode::Scratch mem{b->x,b->hit};
    switch(mode) {
        case 0: decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,mem,out); break;
        case 1: decode::grouped<true,true>(q,layer,n,plan,staged,b->signs,x,mem,out); break;
        case 2: decode::grouped<true,false,true>(q,layer,n,plan,staged,b->signs,x,mem,out); break;
        case 3: decode::grouped<true,true,true>(q,layer,n,plan,staged,b->signs,x,mem,out); break;
    }
    if(audit()) {
        auto a=reinterpret_cast<Audit*>(b+1);
        decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,{a->ref.x,a->ref.hit},a->output);
        q.parallel_for(sycl::range<1>(n*8*2048),[=](sycl::id<1> idx) {
            int j=idx[0]/2048,k=idx[0]%2048;
            if(!*gn || j<gs[0] || j>=gs[*gn]) return;
            auto same=[](float u,float v) {
                return sycl::isfinite(u) && sycl::bit_cast<unsigned>(u)==sycl::bit_cast<unsigned>(v);
            };
            int pos=dst[j]*2048+k;
            if(!same(out[pos],a->output[pos]) ||
               (k<512 && (!same(b->hit[j].gate[k],a->ref.hit[j].gate[k]) ||
                          !same(b->hit[j].up[k],a->ref.hit[j].up[k]))))
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(b->status[0]).store(1);
        });
        q.single_task([=] {
            for(int e=0;e<*gn;++e) {
                int rows=gs[e+1]-gs[e];
                if(rows<1 || rows>n) b->status[0]=1;
                else ++a->counts[rows];
            }
        });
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
        unsigned c[9];
        auto a=reinterpret_cast<Audit*>(static_cast<Buffer*>(ptr)+1);
        q.memcpy(c,a->counts,sizeof(c)).wait_and_throw();
        std::fprintf(stderr,"ROWTILES %u %u %u %u %u %u %u %u\n",
                     c[1],c[2],c[3],c[4],c[5],c[6],c[7],c[8]);
    }
    return true;
}
}
