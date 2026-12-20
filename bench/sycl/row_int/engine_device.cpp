#include "engine_device.hpp"
#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include "strata/sycl_doorbell.hpp"
#include <cstdio>
#include <cstdlib>

namespace row_engine {
using namespace strata::sycl_backend::qwen4_row;
struct Buffer {
    float signs[Layout::sign_count];
    decode::Packed<2048> x[8];
    decode::Hidden hit[64];
    unsigned reference[42];
    unsigned status[42]; // invalid, nonempty GPU groups, then visits by layer
};

static int reporting() {
    static const int mode=[] {
        auto v=std::getenv("STRATA_ROW_REPORT");
        if(!v) return 0;
        if(v[0]<'0' || v[0]>'2' || v[1] || std::getenv("STRATA_ROW_PACK"))
            throw std::runtime_error("row report mode");
        return v[0]-'0';
    }();
    return mode;
}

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

// Bit zero packs the verifier input. Bit one packs the SwiGLU output.
static int decode_words() {
    static const int mask=[] {
        auto v=std::getenv("STRATA_ROW_WORDS");
        if(!v) return 0;
        if(*v<'0' || *v>'3' || v[1] || !reporting())
            throw std::runtime_error("decode word mask");
        return *v-'0';
    }();
    return mask;
}

static bool audit_words() { return packing()==2 || reporting()==2; }

size_t scratch_bytes() { return sizeof(Buffer)+(audit_words()?sizeof(Audit):0); }

void init(sycl::queue& q,void* ptr) {
    auto b=static_cast<Buffer*>(ptr);
    if(!q.is_in_order() || !b || uintptr_t(b)%alignof(Buffer))
        throw std::runtime_error("row trial scratch");
    q.memcpy(b->signs,signs(),sizeof(b->signs)).wait_and_throw();
    q.memset(b->reference,0,sizeof(b->reference)).wait_and_throw();
    q.memset(b->status,0,sizeof(b->status)).wait_and_throw();
    if(reporting()==2) {
        // Forced edge cases before capture. Work group zero must count
        // staged groups even when the active range starts at row 1.
        int* meta=sycl::malloc_device<int>(3,q);
        if(!meta) throw std::bad_alloc();
        for(int test=0;test<4;++test) {
            const bool empty=test==0, staged=test==1;
            int range[3]={1,3,!empty};
            q.memcpy(meta,range,sizeof(range)).wait_and_throw();
            q.memset(b->hit,0,sizeof(b->hit)).wait_and_throw();
            q.single_task([=] {
                b->x[0].invalid=empty || staged;
                b->hit[0].gate[0]=sycl::bit_cast<float>(0x7fc00000u);
                if(test==2) b->hit[2].gate[0]=sycl::bit_cast<float>(0x7fc00000u);
            });
            auto run=[&]<bool parallel>() {
                decode::prepare<true,parallel,true>(q,1,nullptr,b->signs+2048,{b->x,b->hit},
                    {nullptr,meta,meta+2,nullptr,nullptr},b->status,staged?-1:0);
            };
            if(decode_words()&2) run.operator()<true>();
            else run.operator()<false>();
            unsigned s[42];
            q.memcpy(s,b->status,sizeof(s)).wait_and_throw();
            if(s[0]!=unsigned(empty || test==2) || s[1]!=unsigned(!empty) || s[2]!=unsigned(!staged))
                throw std::runtime_error("row report self-test");
            q.memset(b->status,0,sizeof(b->status)).wait_and_throw();
        }
        sycl::free(meta,q);
        q.memset(b->hit,0,sizeof(b->hit)).wait_and_throw();
        std::fprintf(stderr,"ROWREPORT checked=4\n");
    }
    if(packing() || decode_words()) {
        auto widths=q.get_device().get_info<sycl::info::device::sub_group_sizes>();
        if(widths.empty()) throw std::runtime_error("no decode subgroups");
        for(auto width:widths)
            if(width!=8 && width!=16 && width!=32) throw std::runtime_error("decode packing subgroup");
    }
    if(audit_words()) q.memset(b+1,0,sizeof(Audit)).wait_and_throw();
}

void grouped(sycl::queue& q,int layer,int n,const unsigned long long* gp,const int* gs,
             const int* gn,const int* dst,const int* tok,bool staged,const float* x,
             void* ptr,float* out) {
    auto b=static_cast<Buffer*>(ptr);
    decode::Plan plan{gp,gs,gn,dst,tok};
    decode::Scratch mem{b->x,b->hit};
    if(reporting()) {
        static const int mask=[] {
            auto v=std::getenv("STRATA_ROW_SHORT");
            if(!v) return 0;
            if(*v<'0' || *v>'3' || v[1]) throw std::runtime_error("short projection mask");
            return *v-'0';
        }();
        if(!layer && audit_words())
            std::fprintf(stderr,"ROWSHORT %d %d\n",n,(n==2 || n==3)?mask:0);
        auto run=[&]<bool input_words,bool down_words>() {
            decode::grouped<true,input_words,true,down_words>(
                q,layer,n,plan,staged,b->signs,x,mem,out,b->status,mask);
        };
        switch(decode_words()) {
        case 0: run.operator()<false,false>(); break;
        case 1: run.operator()<true,false>(); break;
        case 2: run.operator()<false,true>(); break;
        case 3: run.operator()<true,true>(); break;
        }
    }
    else if(packing()) decode::grouped<true,true>(q,layer,n,plan,staged,b->signs,x,mem,out);
    else decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,mem,out);
    if(audit_words()) {
        auto a=reinterpret_cast<Audit*>(b+1);
        decode::grouped<true>(q,layer,n,plan,staged,b->signs,x,{a->x,a->hit},a->output);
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
        q.single_task([=] { if(*gn) a->rows+=gs[*gn]-gs[0]; });
    }
    if(reporting()==1) return;
    const bool compare=reporting()==2;
    unsigned* counters=compare?b->reference:b->status;
    q.single_task([=] {
        if(!staged) {
            ++counters[layer+2];
            for(int i=0;i<n;++i) counters[0]|=b->x[i].invalid;
        }
        if(*gn) {
            ++counters[1];
            for(int i=gs[0];i<gs[*gn];++i) counters[0]|=b->hit[i].mid.invalid;
        }
        if(compare) {
            for(int i=0;i<42;++i)
                if(counters[i]!=b->status[i]) b->status[0]=1;
        }
    });
}

bool audit_join() { return audit_words(); }

// Keep the G22 mixed join arithmetic and mapped read contract. The host
// has already classified each rank while constructing this same plan.
void decode_combine(sycl::queue& q, int n, const int* masks, const float* hits,
                    const float* misses, const float* weights, const float* shared,
                    float* out, const float* reference, const int* rows, const int* count, void* ptr) {
    using V=sycl::float4;
    const auto gpu=reinterpret_cast<const V*>(hits);
    const auto cpu=reinterpret_cast<const V*>(misses);
    const auto sh=reinterpret_cast<const V*>(shared);
    auto dst=reinterpret_cast<V*>(out);
    q.parallel_for(sycl::nd_range<1>(size_t(n)*512,128),[=](sycl::nd_item<1> it) {
        const int i=int(it.get_global_id(0)), t=i/512;
        const unsigned mask=unsigned(masks[t/4]) >> (8*(t%4));
        V sum(0.0f);
#pragma unroll
        for (int k=0;k<8;++k) {
            const int j=(8*t+k)*512+i%512;
            V v;
            if (mask & (1u<<k)) v=V(0.0f)+gpu[j];
            else v=strata::load_mapped_float4(cpu+j);
            const float w=weights[8*t+k];
            if (k==0) sum=v*w;
            else sum=sycl::fma(v,V(w),sum);
        }
        dst[i]=sum+sh[i];
    });
    if (!reference) return;
    auto b=static_cast<Buffer*>(ptr);
    q.parallel_for(sycl::range<1>(size_t(n)*2048),[=](sycl::id<1> id) {
        const int i=int(id[0]);
        bool ok=sycl::isfinite(out[i]) &&
                sycl::bit_cast<unsigned>(out[i])==sycl::bit_cast<unsigned>(reference[i]);
        if (!i) {
            unsigned long long seen=0;
            ok=ok && *count>=0 && *count<=8*n;
            for (int j=0;ok && j<*count;++j) {
                const int rank=rows[j];
                ok=rank>=0 && rank<8*n && !(seen & (1ull<<rank));
                if (ok) seen|=1ull<<rank;
            }
            ok=ok && unsigned(seen)==unsigned(masks[0]) && unsigned(seen>>32)==unsigned(masks[1]);
        }
        if (!ok) sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
            sycl::access::address_space::global_space>(b->status[0]).store(1);
    });
}

bool verify(sycl::queue& q,void* ptr) {
    unsigned s[42];
    q.memcpy(s,static_cast<Buffer*>(ptr)->status,sizeof(s)).wait_and_throw();
    if(s[0] || !s[1] || !s[2]) return false;
    for(int l=1;l<40;++l) if(s[l+2]!=s[2]) return false;
    std::fprintf(stderr,"ROWGPU visits=%u groups=%u\n",s[2],s[1]);
    if(s[2]==1) std::fprintf(stderr,"ROWWORDS %d\n",decode_words());
    if(s[2]==1) std::fprintf(stderr,"ROWREPORT %d\n",reporting());
    if(audit_words()) {
        auto a=reinterpret_cast<Audit*>(static_cast<Buffer*>(ptr)+1);
        unsigned rows;
        q.memcpy(&rows,&a->rows,sizeof(rows)).wait_and_throw();
        std::fprintf(stderr,"ROWPACK %u\n",rows);
    }
    return true;
}
}
