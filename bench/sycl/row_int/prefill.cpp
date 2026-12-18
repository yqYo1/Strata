// Original row-scaled expert diagnostic. Xe2 operand convention from our X2A tests.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using I = int32_t;
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
namespace e = sycl::ext::intel::esimd;
using P = e::xmx::dpas_argument_type;
using Clock = std::chrono::steady_clock;
template<class T> using Vec = std::vector<T>;

void decode_cpu(int bits, int k, int n, const U*, const U*, const B*, const int8_t*, I*);

struct Device {
    const U *low, *high, *expanded;
    const B *meta;
    const H *scale;
    const I *a, *sums;
    const float *step;
    I *raw;
    float *out;
};

// The A operand is already quantized and arranged in [tile,group,8,32] order.
// Each weight group covers 16 channels. One FP32 scale product per output.
template<int bits, bool packed, bool trace>
void prefill(sycl::queue& q, Device d, int strips, int groups, int experts) {
    using V = e::simd<I,128>;
    using Row = e::simd<I,16>;
    q.parallel_for(sycl::nd_range<1>(experts*4*strips,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), tile=id/strips;
        int strip=tile/4*strips+id%strips;
        V acc=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t, at=tile*groups+t;
            auto a=e::block_load<I,64>(d.a+at*64);
            auto m=e::convert<I>(e::block_load<B,16>(d.meta+w*16));
            Row gain=m>>3;
            V dot;
            if constexpr(packed) {
                auto low=e::block_load<U,64>(d.low+w*64);
                dot=e::xmx::dpas<8,8,I,I,U,I,P::u4,P::s8>(V(0),low,a);
                if constexpr(bits==6) {
                    auto high=e::block_load<U,32>(d.high+w*32);
                    dot+=16*e::xmx::dpas<8,8,I,I,U,I,P::s2,P::s8>(V(0),high,a);
                }
                Row b=((m&7)^4)-4;
                Row shift=bits==6 ? Row(1-4*b) : Row(-15-b);
                auto sum=e::block_load<I,8>(d.sums+at*8);
#pragma unroll
                for(int j=0;j<8;++j) {
                    Row v=dot.template select<16,1>(16*j);
                    acc.template select<16,1>(16*j)+=(2*v+shift*I(sum[j]))*gain;
                }
            } else {
                auto bytes=e::block_load<U,128>(d.expanded+w*128);
                dot=e::xmx::dpas<8,8,I,I,U,I,P::s8,P::s8>(V(0),bytes,a);
#pragma unroll
                for(int j=0;j<8;++j) {
                    Row v=dot.template select<16,1>(16*j);
                    acc.template select<16,1>(16*j)+=v*gain;
                }
            }
        }
        if constexpr(trace) e::block_store<I,128>(d.raw+128*id,acc);
        auto h=e::block_load<H,16>(d.scale+strip*16);
        auto unit=e::convert<float>(h.template bit_cast_view<sycl::half>().read());
        auto step=e::block_load<float,8>(d.step+8*tile);
        e::simd<float,128> y;
#pragma unroll
        for(int j=0;j<8;++j) {
            Row v=acc.template select<16,1>(16*j);
            y.template select<16,1>(16*j)=(e::convert<float>(v)*unit)*float(step[j]);
        }
        e::block_store<float,128>(d.out+128*id,y);
    });
}

// Adjacent M tiles share one pair of weight loads and the decoded metadata.
template<int bits, bool trace, int reuse>
void prefill_reuse(sycl::queue& q, Device d, int strips, int groups, int experts) {
    using V = e::simd<I,128>;
    using Row = e::simd<I,16>;
    q.parallel_for(sycl::nd_range<1>(experts*(4/reuse)*strips,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), tile=id/strips*reuse;
        int strip=tile/4*strips+id%strips;
        V acc[reuse];
#pragma unroll
        for(int i=0;i<reuse;++i) acc[i]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto m=e::convert<I>(e::block_load<B,16>(d.meta+w*16));
            Row gain=m>>3;
            Row b=((m&7)^4)-4;
            Row shift=bits==6 ? Row(1-4*b) : Row(-15-b);
            auto low=e::block_load<U,64>(d.low+w*64);
            e::simd<U,32> high;
            if constexpr(bits==6) high=e::block_load<U,32>(d.high+w*32);
#pragma unroll
            for(int i=0;i<reuse;++i) {
                int at=(tile+i)*groups+t;
                auto a=e::block_load<I,64>(d.a+at*64);
                auto sum=e::block_load<I,8>(d.sums+at*8);
                V dot=e::xmx::dpas<8,8,I,I,U,I,P::u4,P::s8>(V(0),low,a);
                if constexpr(bits==6)
                    dot+=16*e::xmx::dpas<8,8,I,I,U,I,P::s2,P::s8>(V(0),high,a);
#pragma unroll
                for(int j=0;j<8;++j) {
                    Row v=dot.template select<16,1>(16*j);
                    acc[i].template select<16,1>(16*j)+=(2*v+shift*I(sum[j]))*gain;
                }
            }
        }
        auto h=e::block_load<H,16>(d.scale+strip*16);
        auto unit=e::convert<float>(h.template bit_cast_view<sycl::half>().read());
#pragma unroll
        for(int i=0;i<reuse;++i) {
            int base=((tile+i)*strips+id%strips)*128;
            if constexpr(trace) e::block_store<I,128>(d.raw+base,acc[i]);
            auto step=e::block_load<float,8>(d.step+8*(tile+i));
            e::simd<float,128> y;
#pragma unroll
            for(int j=0;j<8;++j) {
                Row v=acc[i].template select<16,1>(16*j);
                y.template select<16,1>(16*j)=(e::convert<float>(v)*unit)*float(step[j]);
            }
            e::block_store<float,128>(d.out+base,y);
        }
    });
}

struct Arena {
    sycl::queue& q;
    Vec<void*> allocations;
    template<class T> T* upload(const Vec<T>& data,int copies) {
        auto p=sycl::malloc_device<T>(data.size()*copies,q);
        if(!p) throw std::bad_alloc();
        allocations.push_back(p);
        for(int i=0;i<copies;++i) q.memcpy(p+i*data.size(),data.data(),sizeof(T)*data.size());
        q.wait_and_throw();
        return p;
    }
    template<class T> void verify(T* p,const Vec<T>& ref,int copies) {
        Vec<T> got(ref.size()*copies);
        q.memcpy(got.data(),p,got.size()*sizeof(T)).wait_and_throw();
        for(size_t i=0;i<got.size();++i) {
            T want=ref[i%ref.size()];
            if(std::bit_cast<U>(got[i])!=std::bit_cast<U>(want)) {
                std::fprintf(stderr,"index %zu got %.12g expected %.12g\n",i,double(got[i]),double(want));
                throw std::runtime_error("device mismatch");
            }
        }
    }
    ~Arena() { q.wait(); for(auto p:allocations) sycl::free(p,q); }
};

template<int bits>
void test(sycl::queue& q,int k,int order) {
    const int n=1048576/k, groups=k/32, count=16;
    Vec<U> lo(n*k/8),hi(n*k/16),expanded(n*k/4);
    Vec<B> meta(n*groups);
    Vec<H> scale(n);
    Vec<float> step(32),expected(n*32);
    Vec<I> raw(n*32),a(32*k/4),sums(32*groups);
    Vec<int8_t> plain(32*k);
    U seed=3127781;
    auto gen=[&](){ seed^=seed<<13; seed^=seed>>17; return seed^=seed<<5; };
    for(int j=0;j<32;++j) {
        step[j]=(1.f+(gen()%511)*0x1p-9f)*0x1p-19f;
        for(int i=0;i<k;++i) {
            int v=j==0?127:j==1?-127:j==2?0:int(gen()%255)-127;
            int at=(j/8*groups+i/32)*8+j%8;
            plain[j*k+i]=int8_t(v);
            a[at*8+i%32/4]|=std::bit_cast<I>((U(v)&255)<<(8*(i%4)));
            sums[at]+=v;
        }
    }
    for(int r=0;r<n;++r) {
        Vec<int64_t> oracle(32);
        scale[r]=H(0x1400+(gen()%8192));
        for(int t=0;t<groups;++t) {
            int w=r/16*groups+t, g=r<2?31:1+gen()%31, b=r<2?-4:int(gen()%8)-4;
            meta[w*16+r%16]=B((g<<3)|(b&7));
            for(int i=0;i<32;++i) {
                int u=r==0?(1<<bits)-1:r==1?0:int(gen()%(1<<bits));
                int centered=2*u-((1<<bits)-1)-(bits==6?4:1)*b;
                for(int j=0;j<32;++j) oracle[j]+=int64_t(plain[j*k+t*32+i])*g*centered;
                lo[w*64+i/8*16+r%16]|=U(u&15)<<(4*(i%8));
                if constexpr(bits==6) hi[w*32+i/16*16+r%16]|=U(((u>>4)-2)&3)<<(2*(i%16));
                expanded[w*128+i/4*16+r%16]|=U(centered&255)<<(8*(i%4));
            }
        }
        for(int j=0;j<32;++j) {
            int index=(j/8*(n/16)+r/16)*128+j%8*16+r%16;
            if(oracle[j]<INT32_MIN || oracle[j]>INT32_MAX) throw std::overflow_error("oracle");
            raw[index]=I(oracle[j]);
            expected[index]=(float(oracle[j])*float(std::bit_cast<sycl::half>(scale[r])))*step[j];
        }
    }
    Vec<I> cpu(n);
    for(int j=0;j<32;++j) {
        decode_cpu(bits,k,n,lo.data(),hi.data(),meta.data(),plain.data()+j*k,cpu.data());
        for(int r=0;r<n;++r)
            if(cpu[r]!=raw[(j/8*(n/16)+r/16)*128+j%8*16+r%16])
                throw std::runtime_error("AVX2 mismatch");
    }
    Arena mem{q};
    Device d{mem.upload(lo,count),mem.upload(hi,count),mem.upload(expanded,count),
             mem.upload(meta,count),mem.upload(scale,count),mem.upload(a,count),
             mem.upload(sums,count),mem.upload(step,count),mem.upload(Vec<I>(n*32),count),
             mem.upload(Vec<float>(n*32),count)};
    auto run=[&]<bool pair>(bool timing) {
        auto launch=[&]<bool trace>() {
            if constexpr(pair) prefill_reuse<bits,trace,4>(q,d,n/16,groups,count);
            else prefill_reuse<bits,trace,2>(q,d,n/16,groups,count);
        };
        q.memset(d.raw,0x80,n*32*count*4);
        q.memset(d.out,0xff,n*32*count*4);
        launch.template operator()<true>();
        mem.verify(d.raw,raw,count);
        mem.verify(d.out,expected,count);
        q.memset(d.out,0xff,n*32*count*4);
        launch.template operator()<false>();
        mem.verify(d.out,expected,count);
        if(!timing) return;
        auto start=Clock::now();
        for(int i=0;i<256;++i) launch.template operator()<false>();
        q.wait_and_throw();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(us<1000) throw std::runtime_error("short timing");
        mem.verify(d.out,expected,count);
        std::printf("time %d %d %d %.4f\n",k,bits,int(pair),us/256);
    };
    for(int i=0;i<(order<0?2:8);++i) {
        bool pair=(i%4==1 || i%4==2)^(order==1);
        if(pair) run.template operator()<true>(order>=0);
        else run.template operator()<false>(order>=0);
    }
    std::printf("checked %d %d %d\n",k,bits,n*32);
}

int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    int order=std::stoi(argv[1]);
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list es){
        for(auto &e:es) std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero) return 3;
    std::puts(name.c_str());
    for(int k:{2048,512}) { test<4>(q,k,order); test<6>(q,k,order); }
    std::puts("PASS");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
