// Original isolated Xe2 prefill kernels. Compare equal logical matrices in
// prearranged tile layouts, separate from route selection and device copies.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <array>
#include <limits>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>
#include <stdexcept>

void cpu(bool);
namespace e = sycl::ext::intel::esimd;
using Clock = std::chrono::steady_clock;
using H = sycl::half;
using U = uint32_t;
using I = int32_t;
using F = e::simd<float,128>;
using D = e::simd<I,128>;
using W = e::simd<U,128>;
enum Mode { Affine, Group, Byte, Half, Path, Offset };

struct Tiles {
    U *codes, *bytes;
    uint16_t *gain;
    float *scale, *offset, *sum;
    I *x;
    H *w16, *x16;
    float *out;
    float *step;
    I *raw;
};

template<Mode mode, bool trace=false, int reuse=1, bool expanded=false, bool biased=false>
void prefill(sycl::queue &q,Tiles p,int n,int k,int experts,int tiles) {
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(experts*tiles*n/16/reuse),sycl::range<1>(8)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int id=item.get_global_linear_id();
        int row=id%(n/16), token=id/(n/16)*reuse, expert=token/tiles;
        id=token*(n/16)+row;
        int wt=expert*(n/16)+row;
        F result[reuse];
        D dots[reuse];
#pragma unroll
        for(int u=0;u<reuse;++u) { result[u]=0; dots[u]=0; }
        for(int j=0;j<k/32;++j) {
            int b=wt*(k/32)+j, a=token*(k/32)+j;
            if constexpr(mode==Half) {
#pragma unroll
                for(int u=0;u<2;++u) {
                    auto wh=e::block_load<H,256>(p.w16+b*512+u*256);
                    auto ah=e::block_load<H,128>(p.x16+a*256+u*128);
                    result[0]=e::xmx::dpas<8,8,float,float,H,H>(result[0],wh,ah);
                }
            } else {
                W w;
                if constexpr(mode==Byte) w=e::block_load<U,128>(p.bytes+b*128);
                else {
                    auto bits=e::block_load<U,64>(p.codes+b*64);
                    e::simd<U,16> gain;
                    if constexpr(expanded) gain=e::block_load<U,16>(p.bytes+b*16);
                    else gain=e::convert<U>(e::block_load<uint16_t,16>(p.gain+b*16));
#pragma unroll
                    for(int u=0;u<4;++u) {
                        e::simd<U,16> z=bits.template select<16,1>(u*16);
                        int shift=(expanded?8:4)*u;
                        e::simd<U,16> g=(gain>>shift)&15u;
#pragma unroll
                        for(int r=0;r<2;++r) {
                            e::simd<U,16> v=(z>>(4*r))&0x0f0f0f0fu;
                            if constexpr(mode==Group || mode==Path || mode==Offset) {
                                // Each product fits one byte. Bias removal by
                                // adding the modular inverse cannot carry if
                                // performed on byte lanes.

                                e::simd<U,16> delta=0;
                                if constexpr(expanded) delta=(gain>>(shift+4))&15u;
                                else if constexpr(mode==Offset) delta=g>>1;
                                else if constexpr(mode==Path) {
                                    // Last two packets use pairs of groups of eight.
                                    int previous=j>=k/32-2 ? (u<2 ? -1 : 1) : u-1;
                                    if(previous>=0) {
                                        auto state=e::convert<U>((gain>>(4*previous))&1);
                                        delta=state*(g>>1);
                                    }
                                }
                                e::simd<U,16> bias=(g*8u-delta)*0x01010101u;
                                if constexpr(biased) {
                                    // 128 + signed weight stays in [8,240].
                                    // No byte carries even with a dword MAD.
                                    v=(v*g+(0x80808080u-bias))^0x80808080u;
                                } else {
                                    v*=g;
                                    auto a8=v.template bit_cast_view<uint8_t>();
                                    a8-=bias.template bit_cast_view<uint8_t>();
                                }
                            }
                            w.template select<16,1>((2*u+r)*16)=v;
                        }
                    }
                }
#pragma unroll
                for(int u=0;u<reuse;++u) {
                    auto x=e::block_load<I,64>(p.x+(a+u*(k/32))*64);
                    D start=mode==Affine?D(0):dots[u];
                    D z=e::xmx::dpas<8,8,I,I,U,I,e::xmx::dpas_argument_type::s8,
                        e::xmx::dpas_argument_type::s8>(start,w,x);
                    if constexpr(mode==Affine) {
                        auto s=e::block_load<float,16>(p.scale+b*16);
                        auto o=e::block_load<float,16>(p.offset+b*16);
                        auto sums=e::block_load<float,8>(p.sum+(a+u*(k/32))*8);
#pragma unroll
                        for(int m=0;m<8;++m) {
                            e::simd<I,16> part=z.template select<16,1>(m*16);
                            result[u].template select<16,1>(m*16)+=e::convert<float>(part)*s-o*float(sums[m]);
                        }
                    } else dots[u]=z;
                }
            }
        }
#pragma unroll
        for(int u=0;u<reuse;++u) {
            if constexpr(mode==Group || mode==Byte || mode==Path || mode==Offset) {
                if constexpr(trace) e::block_store<I,128>(p.raw+(id+u*(n/16))*128,dots[u]);
                auto s=e::block_load<float,16>(p.scale+wt*16);
                auto step=e::block_load<float,8>(p.step+(token+u)*8);
#pragma unroll
                for(int m=0;m<8;++m) {
                    e::simd<I,16> part=dots[u].template select<16,1>(m*16);
                    result[u].template select<16,1>(m*16)=e::convert<float>(part)*s*float(step[m]);
                }
            }
            e::block_store<float,128>(p.out+(id+u*(n/16))*128,result[u]);
        }
    });
}

template<class T>
T *upload(sycl::queue &q,const std::vector<T>& v) {
    auto p=sycl::malloc_device<T>(v.size(),q);
    if(!p) throw std::bad_alloc();
    q.memcpy(p,v.data(),sizeof(T)*v.size()).wait_and_throw();
    return p;
}

void common_compare_cpu(int,int,const U*,const uint16_t*,const I*,const float*,const float*,float*,I*);

void test(sycl::queue &q,int k,int experts,int tiles,bool reverse,bool smoke,bool stress=false) {
    int n=1048576/k, blocks=experts*n*k/512, acts=experts*tiles*k/32;
    std::vector<U> packed(blocks*64),bytes(blocks*128);
    std::vector<uint16_t> gain(blocks*16);
    std::vector<float> scale(blocks*16),offset(blocks*16),sums(acts*8);
    std::vector<I> x(acts*64);
    std::vector<H> wh(blocks*512),xh(acts*256);
    std::vector<float> ref(experts*tiles*n*8),out(ref.size());
    std::mt19937 gen(k);
    for(int a=0;a<acts;++a) for(int m=0;m<8;++m) for(int t=0;t<32;++t) {
        int val=int(gen()%255)-127;
        reinterpret_cast<uint8_t*>(x.data())[a*256+m*32+t]=uint8_t(val);
        sums[a*8+m]+=val;
        xh[a*256+t/16*128+m*16+t%16]=float(val);
    }
    for(int b=0;b<blocks;++b) for(int r=0;r<16;++r) {
        int g=gen()%15+1;
        for(int u=0;u<4;++u) {
            int sub=stress ? 1+int(gen()%15) : g;
            if (stress && b%(k/32)>=k/32-2 && u%2) sub=(gain[b*16+r]>>(4*(u-1)))&15;
            gain[b*16+r]|=sub<<(4*u);
        }
        scale[b*16+r]=float(g)/64;
        offset[b*16+r]=float(g)/8;
        for(int t=0;t<32;++t) {
            int val=gen()%16, w=(val-8)*((gain[b*16+r]>>(t/8*4))&15);
            packed[b*64+t/8*16+r]|=U(val)<<(t%4*8+t%8/4*4);
            bytes[b*128+t/4*16+r]|=U(uint8_t(w))<<(t%4*8);
            wh[b*512+t/2*32+r*2+t%2]=float(w)/64;
        }
    }
    // Integer reference for every output, independent of device arithmetic.
    for(int i=0;i<experts*tiles*n/16;++i) for(int m=0;m<8;++m) for(int r=0;r<16;++r) {
        I dot=0;
        int token=i/(n/16),wt=(token/tiles)*(n/16)+i%(n/16);
        for(int j=0;j<k/32;++j) for(int t=0;t<32;++t) {
            U word=packed[(wt*(k/32)+j)*64+t/8*16+r];
            int v=int((word>>(t%4*8+t%8/4*4))&15)-8;
            int g=(gain[(wt*(k/32)+j)*16+r]>>(t/8*4))&15;
            dot+=v*g*int(float(xh[(token*(k/32)+j)*256+t/16*128+m*16+t%16]));
        }
        ref[i*128+m*16+r]=float(dot)/64;
    }
    std::vector<float> one(n*experts,1.f/64), step(experts*tiles*8,1.f);
    std::vector<I> raw(out.size()), expected(out.size());
    auto scalar=upload(q,one);
    Tiles p{upload(q,packed),upload(q,bytes),upload(q,gain),upload(q,scale),upload(q,offset),
            upload(q,sums),upload(q,x),upload(q,wh),upload(q,xh),upload(q,out),upload(q,step),upload(q,raw)};
    auto call=[&](int mode){
        Tiles v=p;
        if(mode==Group||mode==Byte||mode==4||mode==5) v.scale=scalar;
        if(mode==6) prefill<Affine,false,2>(q,v,n,k,experts,tiles);
        if(mode==7) prefill<Affine,false,4>(q,v,n,k,experts,tiles);
        if(mode==4) prefill<Group,false,2>(q,v,n,k,experts,tiles);
        if(mode==5) prefill<Group,false,4>(q,v,n,k,experts,tiles);
        if(mode==Affine) prefill<Affine>(q,v,n,k,experts,tiles);
        if(mode==Group) prefill<Group>(q,v,n,k,experts,tiles);
        if(mode==Byte) prefill<Byte>(q,v,n,k,experts,tiles);
        if(mode==Half) prefill<Half>(q,v,n,k,experts,tiles);
    };
    auto verify=[&](int mode){
        q.memcpy(out.data(),p.out,out.size()*4).wait_and_throw();
        for(size_t i=0;i<out.size();++i)
            if(!(std::abs(out[i]-ref[i])<=0.0625f)) {
                std::fprintf(stderr,"mode %d at %zu got %f expected %f\n",mode,i,out[i],ref[i]);
                throw std::runtime_error("gpu dot");
            }
    };
    for(int m=stress?1:0;m<(tiles==4?(stress?6:8):4);++m) {
        q.fill(p.out,std::numeric_limits<float>::quiet_NaN(),out.size()).wait_and_throw();
        call(m);verify(m);
    }
    constexpr int order32[]={0,1,6,4,7,5,5,7,4,6,1,0};
    constexpr int order8[]={0,1,1,0};
    int size=tiles==4?12:4;
    auto order=tiles==4?order32:order8;
    if(!smoke) for(int j=0;j<3*size;++j) {
        int m=order[reverse?((j+size/2)%size):j%size];
        auto t=Clock::now();
        for(int i=0;i<512;++i) call(m);
        q.wait_and_throw();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        verify(m);
        if(us<1000) throw std::runtime_error("short sample");
        std::printf("gpu %d %d %d %d %.3f\n",k,tiles*8,experts,m,us/512);
    }
    if(stress) {
        if(tiles!=4 || experts!=1) throw std::runtime_error("parity geometry");
        for(auto &s:one) s=float(H((1+gen()%1000)*0.000013f));
        for(auto &s:step) s=(1+gen()%1024)*0.000031f;
        for(int t=0;t<tiles;++t)
            common_compare_cpu(n,k,packed.data(),gain.data(),x.data()+t*2*k,one.data(),step.data()+t*8,
                               ref.data()+t*8*n,expected.data()+t*8*n);
        q.memcpy(scalar,one.data(),n*4).wait_and_throw();
        q.memcpy(p.step,step.data(),tiles*8*4).wait_and_throw();
        Tiles v=p;
        v.scale=scalar;
        for(int reuse:{1,2,4}) {
            q.fill(p.out,std::numeric_limits<float>::quiet_NaN(),out.size()).wait_and_throw();
            q.fill(p.raw,std::numeric_limits<I>::min(),raw.size()).wait_and_throw();
            if(reuse==1) prefill<Group,true,1>(q,v,n,k,experts,tiles);
            if(reuse==2) prefill<Group,true,2>(q,v,n,k,experts,tiles);
            if(reuse==4) prefill<Group,true,4>(q,v,n,k,experts,tiles);
            q.memcpy(out.data(),p.out,out.size()*4).wait_and_throw();
            q.memcpy(raw.data(),p.raw,raw.size()*4).wait_and_throw();
            for(int m=0;m<tiles*8;++m) for(int i=0;i<n;++i) {
                int a=m*n+i, b=(m/8*n/16+i/16)*128+m%8*16+i%16;
                if(raw[b]!=expected[a] || std::memcmp(&out[b],&ref[a],4))
                    throw std::runtime_error("CPU/GPU integer or FP32 mismatch");
            }
            std::printf("parity %d %d reuse%d exact\n",k,tiles*8*n,reuse);
        }
    }
    for(void *v:std::array<void*,13>{scalar,p.codes,p.bytes,p.gain,p.scale,p.offset,p.sum,
                                      p.x,p.w16,p.x16,p.out,p.step,p.raw}) sycl::free(v,q);
}

#include "packet.hpp"

int main(int argc,char **argv) {
    if(argc!=2) return 2;
    std::string arg(argv[1]);
    bool reverse=arg=="reverse";
    bool smoke=arg=="smoke";
    if(!reverse && !smoke && arg!="forward") return 2;
    auto t=Clock::now();
    for(int i=0;i<1000;++i) (void)Clock::now();
    if(Clock::now()-t>std::chrono::milliseconds(1)) return 3;

    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list es){
        for(auto &ex:es) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    std::printf("%s\n", name.c_str());
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero)
        return 4;
    common_packet_parity(q,smoke,reverse);
    q.wait_and_throw();
    std::puts("verified");
}
