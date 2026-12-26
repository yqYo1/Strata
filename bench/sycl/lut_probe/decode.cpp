// Standalone TG-only cost screen for each role in the selective overlay.
#include "qwen4_row_device.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <sys/resource.h>

using namespace strata::sycl_backend::qwen4_row;
using namespace strata::sycl_backend::qwen4_row::decode;
constexpr int n=512, k=2048, blocks=64, batch=16, banks=8;
constexpr int payload=n*k/2, compact=payload+2*n;
constexpr int normal=Layout::gate_bytes;
constexpr int levels[16]={-22,-16,-12,-9,-7,-5,-3,-1,1,3,5,7,9,12,16,22};

SYCL_ESIMD_FUNCTION inline esimd::simd<int8_t,256> decode_lut(esimd::simd<uint8_t,256> code) {
    // The 8 magnitudes 1,3,5,7,9,12,16,22 differ from 2*m
    // by 1,1,1,1,1,2,4,8. Store signed values for s8 DPAS.
    esimd::simd<int16_t,256> u=esimd::convert<int16_t>(code)-8;
    esimd::simd<int16_t,256> sign=u>>7, mag=u^sign;
    esimd::simd<int16_t,256> power=esimd::max<int>(mag-4,0);
    esimd::simd<int16_t,256> delta=esimd::simd<int16_t,256>(1)<<power;
    esimd::simd<int16_t,256> value=((mag+mag+delta)^sign)-sign;
    return esimd::convert<int8_t>(value);
}

template<int M>
SYCL_ESIMD_FUNCTION inline void compact_tile(int first,int strip,int role,const uint8_t* base,
                                             Plan plan,Scratch mem) {
    using Tile=esimd::simd<int32_t,16*M>;
    const Packed<k>* src[M];
#pragma unroll
    for(int m=0;m<M;m++) src[m]=mem.x+plan.tok[first+m];
    auto low=reinterpret_cast<const uint32_t*>(base);
    Tile acc=0;
    for(int t=0;t<blocks;t++) {
        auto word=esimd::block_load<uint32_t,64>(low+64*(strip*blocks+t));
        auto bytes=word.template bit_cast_view<uint8_t>().read();
        esimd::simd<int8_t,512> weights;
        weights.template select<256,1>(0)=decode_lut(bytes&15);
        weights.template select<256,1>(256)=decode_lut(bytes>>4);
        esimd::simd<int8_t,32*M> a;
#pragma unroll
        for(int m=0;m<M;m++) {
            auto x=esimd::block_load<int32_t,8>(src[m]->a+8*t);
            auto b=x.template bit_cast_view<int8_t>();
            a.template select<16,1>(32*m)=b.template select<16,2>(0);
            a.template select<16,1>(32*m+16)=b.template select<16,2>(1);
        }
        acc=esimd::xmx::dpas<8,M,int32_t,int32_t,uint32_t,int32_t,
                    Precision::s8,Precision::s8>(acc,weights.template bit_cast_view<uint32_t>().read(),
                                                 a.template bit_cast_view<int32_t>().read());
    }
    auto unit=esimd::block_load<uint16_t,16>(reinterpret_cast<const uint16_t*>(base+payload)+strip*16);
    auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
    for(int m=0;m<M;m++) {
        esimd::simd<int32_t,16> v=acc.template select<16,1>(16*m);
        esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*src[m]->step;
        auto& h=mem.hit[first+m];
        esimd::block_store<float,16>((role?h.up:h.gate)+strip*16,y);
    }
}

template<int mask,int M>
void launch(sycl::queue& q,const uint8_t* data,Plan plan,Scratch mem,size_t stride=0) {
    constexpr int g=mask&1?compact:normal, u=mask&2?compact:normal;
    q.parallel_for(sycl::nd_range<1>(batch*64,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), e=id/64, strip=id%32, role=(id/32)&1;
        auto base=data+e*(stride?stride:g+u)+role*g;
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

struct Fixture {
    static constexpr int rows=4;
    std::vector<uint8_t> w;
    Packed<k> x[rows]{};
    int ids[batch*rows]{};
    Fixture():w(banks*batch*2*normal) {
        std::mt19937 rng(570);
        for(auto& a:x) {
            auto bytes=reinterpret_cast<int8_t*>(a.a);
            for(int i=0;i<k;i++) {
                bytes[i]=int(rng()%255)-127;
                a.sums[i/32]+=bytes[i];
            }
            a.step=0x1.5p-12f;
        }
        for(int i=0;i<batch*rows;i++) ids[i]=i%rows;
        for(size_t i=0;i<w.size();i+=normal) {
            for(int j=0;j<payload;j++) w[i+j]=rng();
            for(int j=payload;j<normal-2*n;j++) w[i+j]=8+rng()%248;
            for(int j=0;j<n;j++) {
                sycl::half f=1.f+(j%16)*0.03125f;
                std::memcpy(w.data()+i+normal-2*n+2*j,&f,2);
            }
        }
    }
    void upload(sycl::queue& q,uint8_t* dst,int mask) const {
        std::vector<uint8_t> bytes;
        bytes.reserve(w.size());
        for(size_t i=0;i<w.size();i+=normal) {
            auto p=w.data()+i;
            if(mask&(1<<((i/normal)%2))) {
                bytes.insert(bytes.end(),p,p+payload);
                p+=normal-2*n;
            }
            bytes.insert(bytes.end(),p,w.data()+i+normal);
        }
        q.memcpy(dst,bytes.data(),bytes.size()).wait_and_throw();
    }
    void check(const Hidden* hit,int mask,int M,int bank) const {
        for(int i=0;i<batch*M;i++) for(int role=0;role<2;role++) {
            auto a=reinterpret_cast<const int8_t*>(x[ids[i]].a);
            auto b=w.data()+((bank*batch+i/M)*2+role)*normal;
            for(int r=0;r<n;r++) {
                int64_t dot=0;
                for(int j=0;j<k;j++) {
                    int off=(r/16)*blocks+j/32;
                    int idx=off*64+(j%32)/8*16+r%16;
                    int code=(b[4*idx+(j%8)/2]>>(4*(j%2)))&15;
                    int tag=b[payload+16*off+r%16];
                    int value=mask&(1<<role)?levels[code]:(tag>>3)*(2*code-15-(((tag&7)^4)-4));
                    dot+=value*a[j];
                }
                float ref=(float(dot)*(1.f+(r%16)*.03125f))*x[ids[i]].step;
                float got=(role?hit[i].up:hit[i].gate)[r];
                if(std::memcmp(&got,&ref,4)) {
                    std::fprintf(stderr,"FAIL mask %d M %d hit %d role %d row %d %a != %a\n",
                                 mask,M,i,role,r,got,ref);
                    throw std::runtime_error("projection");
                }
            }
        }
    }
};

double cpu_us() {
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r)) throw std::runtime_error("rusage");
    return (r.ru_utime.tv_sec+r.ru_stime.tv_sec)*1e6+r.ru_utime.tv_usec+r.ru_stime.tv_usec;
}

template<int mask,int M>
void test(Device& d,const Fixture& f,const uint8_t* data,Plan plan,Scratch mem,bool parity) {
    constexpr int stride=2*normal-((mask&1)+(mask>>1))*(normal-compact);
    auto submit=[&](int b) { launch<mask,M>(d.q,data+b*batch*stride,plan,mem); };
    if(parity) {
        std::vector<Hidden> got(batch*M);
        for(int b:{0,banks-1}) {
            d.q.memset(mem.hit,255,got.size()*sizeof(Hidden));
            submit(b);
            d.q.memcpy(got.data(),mem.hit,got.size()*sizeof(Hidden)).wait_and_throw();
            f.check(got.data(),mask,M,b);
        }
        std::printf("pass %d %d\n",mask,M);
        return;
    }
    for(int b=0;b<512;b++) submit(b%banks);
    d.q.wait_and_throw();
    constexpr int reps=8192;
    using Clock=std::chrono::steady_clock;
    double start=cpu_us();
    auto t=Clock::now();
    for(int i=0;i<reps;i++) submit(i%banks);
    d.q.wait_and_throw();
    double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    double cpu=cpu_us()-start;
    if(!(us>=5000)) throw std::runtime_error("short sample");
    std::printf("us %d %d %.6f %.6f\n",mask,M,us/reps,cpu/reps);
}

#ifndef LUT_FIXTURE_ONLY
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    int order=std::stoi(argv[1]);
    if(order < -1 || order>1) return 2;
    Device d;
    auto& q=d.q;
    if(q.get_backend()!=sycl::backend::ext_oneapi_level_zero ||
       q.get_device().get_info<sycl::info::device::name>().find("B570")==std::string::npos)
        throw std::runtime_error("device");
    Fixture f;
    Scratch mem{d.alloc<Packed<k>>(4),d.alloc<Hidden>(batch*4)};
    Plan plan{};
    auto ids=d.alloc<int>(batch*4);
    plan.tok=ids;
    q.memcpy(ids,f.ids,sizeof f.ids);
    q.memcpy(mem.x,f.x,sizeof f.x);
    q.wait_and_throw();
    auto data=d.alloc<uint8_t>(f.w.size());
    auto run=[&]<int mask>() {
        f.upload(q,data,mask);
        test<mask,1>(d,f,data,plan,mem,order<0);
        test<mask,2>(d,f,data,plan,mem,order<0);
        test<mask,4>(d,f,data,plan,mem,order<0);
    };
    for(int i=0;i<(order<0?4:8);i++) {
        int arm=i<4?i:7-i;
        switch(order==1?3-arm:arm) {
            case 0: run.operator()<0>(); break;
            case 1: run.operator()<1>(); break;
            case 2: run.operator()<2>(); break;
            case 3: run.operator()<3>(); break;
        }
    }
}
#endif
