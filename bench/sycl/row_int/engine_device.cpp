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

// Private, one verifier and one request per process. Bind at init,
// consume on the serving thread before DONE, never during teardown.
static sycl::queue* owner;
static Buffer* state;
static unsigned windows;
static int policy() {
    static const int value=[] {
        auto p=std::getenv("STRATA_ROW_STATUS");
        if(!p) return 0;
        if(*p<'0' || *p>'7' || p[1]) throw std::invalid_argument("row status policy");
        return *p-'0';
    }();
    return value;
}

size_t scratch_bytes() { return sizeof(Buffer); }

void init(sycl::queue& q,void* ptr) {
    auto b=static_cast<Buffer*>(ptr);
    if(!q.is_in_order() || !b || uintptr_t(b)%alignof(Buffer))
        throw std::runtime_error("row trial scratch");
    if(owner) throw std::logic_error("duplicate row verifier");
    owner=&q;
    state=b;
    q.memcpy(b->signs,signs(),sizeof(b->signs)).wait_and_throw();
    q.memset(b->status,0,sizeof(b->status)).wait_and_throw();
}

void grouped(sycl::queue& q,int layer,int n,const unsigned long long* gp,const int* gs,
             const int* gn,const int* dst,const int* tok,bool staged,const float* x,
             void* ptr,float* out) {
    auto b=static_cast<Buffer*>(ptr);
    if(staged && (policy()&4)) return;
    if(policy()&2) {
        decode::grouped<true,true>(q,layer,n,{gp,gs,gn,dst,tok},staged,b->signs,x,
                                  {b->x,b->hit},out,b->status);
        return;
    }
    decode::grouped<true>(q,layer,n,{gp,gs,gn,dst,tok},staged,b->signs,x,{b->x,b->hit},out);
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

static bool read_status(sycl::queue& q,void* ptr) {
    unsigned s[42];
    q.memcpy(s,static_cast<Buffer*>(ptr)->status,sizeof(s)).wait_and_throw();
    if(s[0] || !s[1] || !s[2] || s[2]!=windows) return false;
    for(int l=1;l<40;++l) if(s[l+2]!=s[2]) return false;
    std::fprintf(stderr,"ROWGPU visits=%u groups=%u\n",s[2],s[1]);
    return true;
}

bool verify(sycl::queue& q,void* ptr) {
    if(&q!=owner || ptr!=state) return false;
    ++windows;
    return (policy()&1) || read_status(q,ptr);
}

bool finish_request() {
    if(!owner || !windows || ((policy()&1) && !read_status(*owner,state))) return false;
    std::fprintf(stderr,"ROWSTATUS mode=%d windows=%u\n",policy(),windows);
    return true;
}
}
