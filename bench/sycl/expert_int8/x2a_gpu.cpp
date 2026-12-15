// Original B570 prefill diagnostic. Compare s4 by s8 and two-plane
// u4 + s2 by s8 to the same signed weights expanded to bytes.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>

namespace e=sycl::ext::intel::esimd;
using P=e::xmx::dpas_argument_type;
using U=uint32_t;
using I=int32_t;

using Clock=std::chrono::steady_clock;
void common_check_cpu(const float*,const int8_t*,const float*);
void common_cpu(int,const uint8_t*,const uint8_t*,const uint8_t*,const uint16_t*,
                const int8_t*,const float*,const int*,const float*,bool);

template<class T> std::vector<T> read(int n) {
    std::vector<T> v(n);
    if(std::fread(v.data(),sizeof(T),n,stdin)!=size_t(n)) throw std::runtime_error("packet size");
    return v;
}

struct Storage {
    sycl::queue &q;
    std::vector<void*> ptrs;
    template<class T> T* copy(const std::vector<T>& x,int count=1) {
        T* p=sycl::malloc_device<T>(count*x.size(),q);
        if(!p) throw std::bad_alloc();
        ptrs.push_back(p);
        for(int i=0;i<count;++i) q.memcpy(p+i*x.size(),x.data(),x.size()*sizeof(T));
        q.wait_and_throw();
        return p;
    }
    template<class T> void verify(const T* p,const std::vector<T>& ref,const char* what) {
        std::vector<T> result(ref.size());
        q.memcpy(result.data(),p,ref.size()*sizeof(T)).wait_and_throw();
        for(size_t j=0;j<ref.size();++j) if(std::memcmp(&result[j],&ref[j],sizeof(T))) {
            std::fprintf(stderr,"%s %zu %.10g expected %.10g\n",what,j,double(result[j]),double(ref[j]));
            throw std::runtime_error(what);
        }
    }
    ~Storage(){ q.wait(); for(void* p:ptrs) sycl::free(p,q); }
};

void common_check_input(Storage &mem,const std::vector<float>& input,
                        const std::vector<int8_t>& a,const std::vector<float>& step) {
    common_check_cpu(input.data(),a.data(),step.data());
    auto src=mem.copy(input);
    auto codes=mem.copy(std::vector<int8_t>(a.size(),-128));
    auto scale=mem.copy(std::vector<float>(step.size(),NAN));
    mem.q.submit([&](sycl::handler& h){
        sycl::local_accessor<float,1> v(128,h);
        h.parallel_for(sycl::nd_range<1>(65536,128),[=](sycl::nd_item<1> it) {
            int i=it.get_global_linear_id(),j=it.get_local_linear_id();
            float x=src[i];
            for(int r=1;r<128;r*=2) {
                v[j]=x;
                sycl::group_barrier(it.get_group());
                float other=v[j^r];
                sycl::group_barrier(it.get_group());
                x=(j&r)?other-x:x+other;
            }
            x*=0.08838834764831845f;
            auto peak=sycl::reduce_over_group(it.get_group(),sycl::fabs(x),sycl::maximum<float>());
            float d=sycl::fmax(1e-30f,peak/127.f);
            if(j==0) scale[i/128]=d;
            codes[i]=int8_t(sycl::rint(x/d));
        });
    });
    mem.verify(codes,a,"A8");
    mem.verify(scale,step,"input step");
}

struct Device {
    U *words, *high;
    uint8_t *gain;
    uint16_t *scale;
    I *a;
    float *step;
    I *raw;
    float *out;
};

// first >= 0 runs exactly R consecutive rows from one eight-row tile.
template<int kind,bool trace,int R=8>
void prefill(sycl::queue &q,Device d,int experts,int first=-1) {
    using V=e::simd<I,16*R>;
    using F=e::simd<float,16*R>;
    if(first<0 ? R!=8 : first+R>32 || first%R) throw std::runtime_error("batch");
    int within=first<0?0:first%8;
    int tiles=first<0?4*experts:1;
    q.parallel_for(sycl::nd_range<1>(tiles*32,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id()+(first<0?0:first/8*32), tile=id/32, row=id%32;
        int matrix=tile/4*32+row;
        F y=0;
        for(int b=0;b<16;++b) {
            int block=matrix*16+b;
            V acc=0;
#pragma unroll
            for(int g=0;g<4;++g) {
                int w=4*block+g, t=tile*64+4*b+g;
                auto a=e::block_load<I,8*R>(d.a+t*64+within*8);
                V dot;
                if constexpr(kind==8) {
                    auto codes=e::block_load<U,128>(d.words+w*128);
                    dot=e::xmx::dpas<8,R,I,I,U,I,P::s8,P::s8>(V(0),codes,a);
                } else {
                    auto codes=e::block_load<U,64>(d.words+w*64);
                    if constexpr(kind==4)
                        dot=e::xmx::dpas<8,R,I,I,U,I,P::s4,P::s8>(V(0),codes,a);
                    else {
                        auto hi=e::block_load<U,32>(d.high+w*32);
                        auto corr=e::xmx::dpas<8,R,I,I,U,I,P::s2,P::s8>(V(0),hi,a);
                        dot=e::xmx::dpas<8,R,I,I,U,I,P::u4,P::s8>(V(0),codes,a)+corr*16;
                    }
                }
                e::simd<I,16> u=e::convert<I>(e::block_load<uint8_t,16>(d.gain+16*w));
#pragma unroll
                for(int m=0;m<R;++m) {
                    e::simd<I,16> v=dot.template select<16,1>(16*m);
                    acc.template select<16,1>(16*m)+=v*u;
                }
            }
            if constexpr(trace) e::block_store<I,R*16>(d.raw+(id*16+b)*128+within*16,acc);
            auto halfs=e::block_load<uint16_t,16>(d.scale+block*16);
            auto scale=e::convert<float>(halfs.template bit_cast_view<sycl::half>().read());
            auto step=e::block_load<float,8>(d.step+(tile*16+b)*8);
#pragma unroll
            for(int m=0;m<R;++m) {
                e::simd<I,16> sub=acc.template select<16,1>(16*m);
                // Materialize the FP32 product before addition. A negative
                // zero contributes the same as +0 to a sum starting at +0.
                e::simd<float,16> term=e::convert<float>(sub)*(scale*float(step[within+m]));
                auto bits=term.template bit_cast_view<U>();
                bits.merge(0u,bits.read()==0x80000000u);
                y.template select<16,1>(16*m)+=term;
            }
        }
        e::block_store<float,R*16>(d.out+id*128+within*16,y);
    });
}

struct Packet {
    int bits;
    std::vector<uint8_t> low=read<uint8_t>(524288),high=read<uint8_t>(bits==5?131072:0);
    std::vector<uint8_t> u=read<uint8_t>(32768);
    std::vector<uint16_t> unit=read<uint16_t>(8192);
    std::vector<I> raw=read<I>(262144);
    std::vector<float> out=read<float>(16384);
};

void test(sycl::queue &q,const Packet &f,const std::vector<int8_t>& a,
          const std::vector<float>& step,bool expanded,bool time) {
    Storage mem{q};
    int count=time?16:1;
    std::vector<U> words(expanded?262144:131072),high(65536);
    std::vector<uint8_t> gain(32768);
    std::vector<uint16_t> scale(8192);
    std::vector<I> packed(16384), raw(262144);
    std::vector<float> sx(512),y(16384*count);
    for(int n=0;n<512;++n) for(int t=0;t<2048;++t) {
        int l=n*2048+t, g=l/32, k=t%32, r=n%16, w=n/16*64+t/32;
        int lo=(f.low[g*16+k%16]>>(4*(k/16)))&15;
        int z=f.bits==5?((f.high[l/8]>>(l%8))&1)-1:0;
        int val=f.bits==4?lo-8:lo+16*z;
        if(expanded) words[w*128+k/4*16+r]|=U(val&255)<<(8*(k%4));
        else {
            words[w*64+k/8*16+r]|=U((f.bits==4?val:lo)&15)<<(4*(k%8));
            high[w*32+k/16*16+r]|=U(z&3)<<(2*(k%16));
        }
        gain[w*16+r]=f.u[g];
        scale[w/4*16+r]=f.unit[g/4];
    }
    for(int m=0;m<32;++m) {
        for(int t=0;t<2048;++t) {
            reinterpret_cast<int8_t*>(packed.data())[m/8*16384+t/32*256+m%8*32+t%32]=a[m*2048+t];
            sx[(m/8*16+t/128)*8+m%8]=step[m*16+t/128];
        }
        for(int n=0;n<512;++n) {
            int id=m/8*32+n/16, lane=m%8*16+n%16;
            for(int i=0;i<count;++i) y[i*16384+id*128+lane]=f.out[m*512+n];
            for(int b=0;b<16;++b) raw[(id*16+b)*128+lane]=f.raw[(m*512+n)*16+b];
        }
    }
    Device d{mem.copy(words,count),mem.copy(high,count),mem.copy(gain,count),mem.copy(scale,count),
             mem.copy(packed,count),mem.copy(sx,count),mem.copy(std::vector<I>(raw.size(),INT32_MIN)),
             mem.copy(std::vector<float>(y.size(),NAN))};
    auto run=[&]<int kind>() {
        prefill<kind,true>(q,d,1);
        mem.verify(d.raw,raw,"SB dot");
        prefill<kind,false>(q,d,count);
        mem.verify(d.out,y,"FP32");
        if(!time) {
            if constexpr(kind!=8) {
                auto split=[&]<int R>() {
                    q.memset(d.raw,0x80,raw.size()*4);
                    q.memset(d.out,0xff,y.size()*4);
                    for(int first=32-R;first>=0;first-=R)
                        prefill<kind,true,R>(q,d,1,first);
                    mem.verify(d.raw,raw,"split dot");
                    mem.verify(d.out,y,"split FP32");
                    q.memset(d.out,0xff,y.size()*4);
                    for(int first=0;first<32;first+=R)
                        prefill<kind,false,R>(q,d,1,first);
                    mem.verify(d.out,y,"split clean FP32");
                };
                split.template operator()<1>();
                split.template operator()<2>();
                split.template operator()<4>();
                split.template operator()<8>();
            }
            return;
        }
        auto start=Clock::now();
        for(int i=0;i<512;++i) prefill<kind,false>(q,d,count);
        q.wait_and_throw();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(us<1000) throw std::runtime_error("short batch");
        mem.verify(d.out,y,"timed output");
        std::printf("gpu packet 32 %d %.4f\n",f.bits+(expanded?2:0),us/512);
    };
    if(expanded) run.template operator()<8>();
    else if(f.bits==4) run.template operator()<4>();
    else run.template operator()<5>();
}

int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    std::string arg=argv[1];
    bool time=arg!="smoke";
    auto t=Clock::now();
    for(int j=0;j<1000;++j) (void)Clock::now();
    if(Clock::now()-t>std::chrono::milliseconds(1)) return 3;
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list es){
        for(auto &ex:es) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero) return 4;
    std::printf("%s\n",name.c_str());
    auto x=read<float>(65536);
    auto a=read<int8_t>(65536);
    auto step=read<float>(512);
    Packet f[]={Packet{4},Packet{5}};
    if(std::fgetc(stdin)!=EOF) return 5;
    Storage mem{q};
    common_check_input(mem,x,a,step);
    for(int j=0;j<(time?16:4);++j) {
        int i=j%8;
        if(i>=4) i=7-i;
        if(arg=="reverse") i=3-i;
        auto &v=f[i%2];
        if(i<2) common_cpu(v.bits,v.low.data(),v.high.data(),v.u.data(),v.unit.data(),a.data(),step.data(),
                           v.raw.data(),v.out.data(),time);
        test(q,v,a,step,i>=2,time);
        if(!time) std::printf("parity %d\n",i+4);
    }
    if(!time) {
        // Move the same samples into different rows and change their
        // neighbours. Expected values come from the original stream.
        auto reorder=[](auto &v,int width) {
            auto old=v;
            for(int i=0;i<32;++i)
                std::copy_n(old.data()+((13*i+7)%32)*width,width,v.data()+i*width);
        };
        reorder(x,2048);
        reorder(a,2048);
        reorder(step,16);
        common_check_input(mem,x,a,step);
        for(auto &v:f) {
            reorder(v.raw,8192);
            reorder(v.out,512);
            common_cpu(v.bits,v.low.data(),v.high.data(),v.u.data(),v.unit.data(),a.data(),step.data(),
                       v.raw.data(),v.out.data(),false);
            test(q,v,a,step,false,false);
            std::printf("permutation %d\n",v.bits);
        }
    }
    std::puts("verified");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
