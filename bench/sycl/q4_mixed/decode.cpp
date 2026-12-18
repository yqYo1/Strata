#include "q4_decode_mixed.hpp"
#include "unbound.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <random>
#include <vector>
#include <cstdio>
#include <cstring>

namespace strata::kernels::cpu::q4_decode {
void mixed_quant(const float*,void*,int);
void mixed_rows(bool,const NativeFmt&,const uint8_t*,const void* const*,int,float* const*,int,int);
}
namespace graph_api=sycl::ext::oneapi::experimental;
namespace cpu=strata::kernels::cpu;
namespace gpu=strata::kernels::q4_decode;
constexpr int jobs=64;
#include "dynamic.inc"

static void oracle(const cpu::NativeFmt& f,const uint8_t* w,const float* input,float* dst) {
    alignas(64) uint8_t x[2176],h[544];
    float z[512];
    const void* act=x;
    float* out=z;
    cpu::q4_decode::mixed_quant(input,x,2048);
    cpu::q4_decode::mixed_rows(false,f,w,&act,1,&out,0,512);
    act=h;
    out=dst;
    cpu::q4_decode::mixed_quant(z,h,512);
    cpu::q4_decode::mixed_rows(true,f,w,&act,1,&out,0,2048);
}
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    unbound::Weights model(argv[1],argv[2]);
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list e){
        for(auto ex:e) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    printf("device %s\n",name.c_str());
    if(name.find("B570")==std::string::npos) return 3;
    auto md=sycl::malloc_device<DevicePlan>(1,q);
    auto weights=sycl::malloc_device<uint8_t>(32*3088384,q);
    auto raw=sycl::malloc_device<float>(8*2048,q);
    auto dst=sycl::malloc_device<float>(jobs*2048+32,q);
    constexpr int pitch=3*512*4+16*36;
    auto scratch=sycl::malloc_device<uint8_t>(jobs*pitch+128,q);
    if(!md||!weights||!raw||!dst||!scratch) return 4;
    std::mt19937 rng(418);
    std::vector<float> src(8*2048),host(jobs*2048+32),got(host.size());
    for(int l:{0,4}) {
        auto layer=model.layer(l,true);
        cpu::NativeFmt f;
        f.gu_type=12;
        f.up_type=8;
        f.d_type=layer.roles[2].type;
        f.up_off=layer.roles[0].bytes();
        f.down_off=f.up_off+layer.roles[1].bytes();
        f.d_row=layer.roles[2].bytes()/2048;
        std::vector<uint8_t> pack(32*layer.bytes());
        layer.pack(0,32,pack);
        q.memcpy(weights,pack.data(),pack.size()).wait_and_throw();
        for(int batch=1;batch<=8;++batch) {
            int cap=batch*8;
            auto direct=[&] {
                for(int side=0;side<2;++side)
                    gpu::mixed_grouped(q,f.d_type,groups(md,side),batch,side?4:0,raw,scratch,dst);
            };
            graph_api::command_graph graph(q.get_context(),q.get_device());
            graph.begin_recording(q);
            direct();
            graph.end_recording(q);
            auto replay=graph.finalize();
            for(int variant=0;variant<5;++variant) {
                for(auto& v:src) v=(int(rng()%65536)-32768)/8192.f;
                for(int i=0;i<32;++i) {
                    src[i]=0;
                    src[i+32]=i==0?127.f:float(i-16)+.5f;
                }
                DevicePlan table{};
                int hits[]={cap,0,cap/2,cap/3,0};
                int ends[]={cap,cap,cap,cap-2,0};
                memset(host.data(),255,host.size()*4);
                int i=0,e=0;
                for(int side=0;side<2;++side) {
                    auto starts=side?table.start2:table.start;
                    auto ptrs=side?table.ptr2:table.ptr;
                    int end=side?ends[variant]:hits[variant],count=0;
                    while(i<end) {
                        int len=std::min({batch,end-i,1+(e*3+batch-1)%batch});
                        int id=(e*13+variant)%32;
                        if(e>32) return 7;
                    starts[count]=i;
                        ptrs[count++]=(unsigned long long)(weights+id*layer.bytes());
                        for(int t=0;t<len;++t,++i) {
                            int row=(cap+3-i)%cap;
                            table.dst[i]=row;
                            table.tok[i]=(i+variant)%batch;
                            oracle(f,pack.data()+id*layer.bytes(),src.data()+table.tok[i]*2048,
                                   host.data()+row*2048);
                        }
                        ++e;
                    }
                    if(e>32) return 7;
                    starts[count]=i;
                    table.counts[side*2]=count;
                    table.counts[side*2+1]=side?i-hits[variant]:i;
                }
                q.memcpy(raw,src.data(),src.size()*4);
                q.memcpy(md,&table,sizeof(table));
                for(int mode=0;mode<2;++mode) {
                    q.memset(dst,255,got.size()*4);
                    q.memset(scratch,0xab,cap*pitch+128);
                    if(mode) q.ext_oneapi_graph(replay);
                    else direct();
                    uint8_t guard[128];
                    q.memcpy(guard,scratch+cap*pitch,128);
                    q.memcpy(got.data(),dst,got.size()*4).wait_and_throw();
                    for(auto b:guard) if(b!=0xab) return 5;
                    if(memcmp(got.data(),host.data(),got.size()*4)) {
                        for(size_t j=0;j<got.size();++j) if(memcmp(&got[j],&host[j],4)) {
                            fprintf(stderr,"mismatch %d %d %d %d %zu %a %a\n",l,batch,variant,mode,j,got[j],host[j]);
                            return 6;
                        }
                    }
                }
                printf("match %d %d %d %d %d\n",l,batch,variant,hits[variant],i);
            }
        }
    }
    for(void* p:std::array<void*,5>{md,weights,raw,dst,scratch}) sycl::free(p,q);
    puts("decode PASS");
}
