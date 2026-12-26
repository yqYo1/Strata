#include "qwen4_row_device.hpp"
#include "qwen4_row_prefill.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace strata::sycl_backend::qwen4_row;
using namespace strata::sycl_backend::qwen4_row::decode;
constexpr int n=512, k=2048, batch=16;
constexpr int compact=MixedLayout::compact_gate_bytes;
constexpr int normal=Layout::gate_bytes;
namespace pp = strata::sycl_backend::qwen4_row::prefill;

template<int mask,int M>
void launch(sycl::queue& q,const uint8_t* data,Plan plan,Scratch mem,size_t stride) {
    constexpr int g=mask&1?compact:normal;
    q.parallel_for(sycl::nd_range<1>(batch*64,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), e=id/64, strip=id%32, role=(id/32)&1;
        auto base=data+e*stride+role*g;
        if(mask&(1<<role)) compact_tile<M>(e*M,strip,role,base,plan,mem);
        else tile<false,false,M>(e*M,strip,role,base,plan,mem,nullptr);
    });
}

struct Device {
    sycl::queue q{sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for(auto& err:errors) std::rethrow_exception(err);
    },sycl::property::queue::in_order{}};
    std::vector<void*> allocated;
    template<class T> T* alloc(size_t count) {
        auto ptr=sycl::aligned_alloc_device<T>(64,count,q);
        if(!ptr) throw std::bad_alloc();
        allocated.push_back(ptr);
        return ptr;
    }
    ~Device() { q.wait(); for(auto p:allocated) sycl::free(p,q); }
};

void placement(const std::string&);
void cpu(const uint8_t*,int,int,const int8_t*,const float*,float*,int,bool);

#include "mixed_chain.hpp"

namespace {
constexpr int cap=1084;
void need(bool ok,int line=__builtin_LINE()) {
    if(!ok) throw std::runtime_error("mixed parity line "+std::to_string(line));
}

template<int mask,int M>
void check_tg(Device& d,int l,const uint8_t* h,uint8_t* data,Scratch mem,
              Plan plan,const Packed<k>* x,const int* ids) {
    auto stride=MixedLayout::stride(l);
    d.q.memset(mem.hit,255,sizeof(Hidden)*batch*4);
    launch<mask,M>(d.q,data,plan,mem,stride);
    std::vector<Hidden> got(batch*4);
    d.q.memcpy(got.data(),mem.hit,sizeof(Hidden)*batch*4).wait_and_throw();
    for(int e=0;e<batch;e++) {
        int8_t a[M*k];
        float steps[M], y[M*n];
        for(int m=0;m<M;m++) {
            auto& src=x[ids[e*M+m]];
            std::memcpy(a+m*k,src.a,k);
            steps[m]=src.step;
        }
        for(int role=0;role<2;role++) {
            cpu(h+e*stride,l,role,a,steps,y,M,e==0 || e==15);
            for(int m=0;m<M;m++) {
                auto& row=got[e*M+m];
                need(!std::memcmp(role?row.up:row.gate,y+m*n,n*4));
            }
        }
    }
    for(int i=batch*M;i<batch*4;i++)
        for(auto b:std::span(reinterpret_cast<const uint8_t*>(&got[i]),sizeof(Hidden))) need(b==255);
}

template<int mask>
void check_pp(Device& d,int l,const uint8_t* h,uint8_t* data,pp::Panel* panels,
              uint32_t* scratch,bool full) {
    int rows[]={1,31,33,64,3,4,17};
    pp::Group group;
    auto stride=MixedLayout::stride(l);
    for(int e=0;e<(full?16:7);e++)
        group.add(data+stride*e,full?(e==15?8177:1):rows[e]);
    int count=group.padded[group.count]/8;
    need(count==(full?cap:36));
    std::vector<pp::Panel> host(count+1);
    std::memset(host.data(),255,host.size()*sizeof(pp::Panel));
    std::mt19937 rng(570+l);
    for(int i=0;i<count;i++) {
        auto& p=host[i];
        for(auto& v:p.a) v=int32_t(rng());
        for(int m=0;m<8;m++) p.step[m]=(1+i*8+m)*0x1p-24f;
    }
    // For the maximum-capacity run, mirror live-row packing and zero
    // every padded activation. Keep irregular tail lanes active otherwise.
    if(full) for(int e=0;e<group.count;e++) {
        int live=group.offset[e+1]-group.offset[e];
        for(int j=group.padded[e]+live;j<group.padded[e+1];j++) {
            auto& p=host[j/8];
            p.step[j%8]=0.f;
            for(int t=0;t<64;t++) std::memset(p.a+t*64+8*(j%8),0,32);
        }
    }
    const auto size=host.size()*sizeof(pp::Panel);
    d.q.memcpy(panels,host.data(),size);
    d.q.memset(scratch,255,pp::byte_scratch_words*4);
    if constexpr(mask==0) pp::byte_product<false,false,2>(scratch,d.q,group,panels,nullptr);
    else pp::prefill_lut_product(d.q,group,panels,scratch);
    std::vector<pp::Panel> out(count+1);
    d.q.memcpy(out.data(),panels,size).wait_and_throw();
    for(int i=0;i<count;i++) {
        int e=group.owner(i*8);
        auto& p=host[i];
        for(int m=0;m<8;m+=4) {
            int8_t a[4*k];
            for(int j=0;j<4;j++) for(int t=0;t<64;t++)
                std::memcpy(a+k*j+32*t,p.a+t*64+8*(m+j),32);
            for(int role=0;role<2;role++)
                cpu(h+e*stride,l,role,a,p.step+m,(role?p.up:p.gate)+n*m,4,false);
        }
    }
    // Include the untouched metadata and an extra poisoned panel.
    need(!std::memcmp(out.data(),host.data(),size));
}

template<int mask>
void layer(Device& d,int l,const uint8_t* h,uint8_t* data,Scratch mem,Plan plan,
           const Packed<k>* x,const int* ids,pp::Panel* panels,uint32_t* scratch) {
    check_tg<mask,1>(d,l,h,data,mem,plan,x,ids);
    check_tg<mask,2>(d,l,h,data,mem,plan,x,ids);
    check_tg<mask,4>(d,l,h,data,mem,plan,x,ids);
    check_pp<mask>(d,l,h,data,panels,scratch,false);
    if(l==15 || l==16) check_pp<mask>(d,l,h,data,panels,scratch,true);
}
}

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    std::string root=argv[1];
    placement(root);
    std::ifstream input(root+"/experts.bin",std::ios::binary);
    Device d;
    auto& q=d.q;
    need(q.get_backend()==sycl::backend::ext_oneapi_level_zero &&
         q.get_device().get_info<sycl::info::device::name>().find("B570")!=std::string::npos);
    Chain chain(d,root);
    auto panels=d.alloc<pp::Panel>(cap+1);
    auto raw=d.alloc<uint32_t>(pp::byte_scratch_words+32);
    auto scratch=raw+16;
    q.memset(raw,0x5a,64);
    q.memset(scratch+pp::byte_scratch_words,0x5a,64);
    auto data=d.alloc<uint8_t>(batch*Layout::stride(39));
    Scratch mem{d.alloc<Packed<k>>(8),d.alloc<Hidden>(batch*4)};
    Scratch chain_mem{d.alloc<Packed<k>>(8),d.alloc<Hidden>(batch*4)};
    Packed<k> x[8]{};
    int ids[batch*4];
    std::mt19937 rng(5600);
    for(int m=0;m<8;m++) {
        auto a=reinterpret_cast<int8_t*>(x[m].a);
        for(int i=0;i<k;i++) {
            a[i]=m==0?-128:m==1?127:m==2?0:int(rng()%255)-127;
            x[m].sums[i/32]+=a[i];
        }
        x[m].step=(m+1)*0x1.5p-14f;
    }
    for(int i=0;i<batch*4;i++) ids[i]=i<4?i:rng()%8;
    Plan plan{};
    auto dev_ids=d.alloc<int>(batch*4);
    plan.tok=dev_ids;
    q.memcpy(dev_ids,ids,sizeof ids);
    q.memcpy(mem.x,x,sizeof x);
    std::vector<uint64_t> buf(batch*Layout::stride(39)/8+8);
    auto h=reinterpret_cast<uint8_t*>((uintptr_t(buf.data())+63)&~uintptr_t(63));
    for(int l=0;l<40;l++) {
        size_t stride=MixedLayout::stride(l);
        for(int i=0;i<batch;i++) {
            int id=17*i;
            input.seekg(MixedLayout::offset(l)+id*stride);
            need(bool(input.read(reinterpret_cast<char*>(h+i*stride),stride)));
            auto down=MixedLayout::projection({h+i*stride,stride},l,2);
            need(reinterpret_cast<const uint8_t*>(down.unit+2048)==h+(i+1)*stride);
        }
        q.memcpy(data,h,batch*stride).wait_and_throw();
        if(MixedLayout::compact(l)) layer<3>(d,l,h,data,mem,plan,x,ids,panels,scratch);
        else layer<0>(d,l,h,data,mem,plan,x,ids,panels,scratch);
        chain.check(d,l,h,data,chain_mem,panels,scratch);
        chain.check(d,l,h,data,chain_mem,panels,scratch,true);
        if(l==0 || l==4 || l==5 || l==15 || l==16 || l==31 || l==32 || l==39) {
            for(int width=1;width<=8;width++) chain.split(d,l,h,data,chain_mem,width);
            chain.split(d,l,h,data,chain_mem,8,1);
            chain.split(d,l,h,data,chain_mem,8,2);
        }
        uint32_t guard[32];
        q.memcpy(guard,raw,64);
        q.memcpy(guard+16,scratch+pp::byte_scratch_words,64).wait_and_throw();
        for(auto w:guard) need(w==0x5a5a5a5a);
        std::printf("parity %d %zu\n",l,stride);
        std::fflush(stdout);
    }
}
