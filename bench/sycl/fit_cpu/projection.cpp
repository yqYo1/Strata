// Gate/up row-scale cost. Linear and symmetric nonuniform integer levels.
#include "qwen4_row_decode.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#include <sched.h>
#include <sys/resource.h>

using namespace strata::sycl_backend::qwen4_row;
using decode::V;
using decode::load;
using decode::fill;
constexpr int K=2048,N=512,items=192;
struct alignas(64) Matrix {
    uint32_t words[K*N/8];
    uint8_t meta[K*N/32];
};
using Input=std::array<int8_t,K*2>;
using Result=std::array<int32_t,N*2>;

constexpr uint8_t levels[16]={0,6,10,13,15,17,19,21,23,25,27,29,31,34,38,44};
template<int M,bool nonlinear>
void row(const Matrix& w,const Input& x,Result& out) {
    alignas(32) int a[M][K/4];
    int sum[M]={};
    const auto order=_mm256_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15,
                                     0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
    const auto lut=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(levels)));
    for(int m=0;m<M;m++) {
        for(int j=0;j<K;j++) sum[m]+=x[m*K+j];
        for(int j=0;j<K;j+=32) {
            auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x.data()+m*K+j));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a[m]+j/4),_mm256_shuffle_epi8(bytes,order));
        }
    }
    for(int r=0;r<N;r+=8) {
        V acc[M]={};
        for(int j=0;j<K;j+=32) {
            auto ptr=w.words+(r/16*K/32+j/32)*64+r%16;
            // 2*4*2*15*128 <= 30720. For the LUT use four groups
            // of four products per lane, each <= 4*44*128.
            for(int p=0;p<4;p+=(nonlinear?1:4)) {
                V pair[M]={};
                for(int s=p;s<p+(nonlinear?1:4);s++) {
                    V bits=load(ptr+16*s);
                    V u=bits&fill(0x0f0f0f0f);
                    V v=_mm256_srli_epi32(bits,4)&fill(0x0f0f0f0f);
                    if constexpr(nonlinear) {
                        u=_mm256_shuffle_epi8(lut,u);
                        v=_mm256_shuffle_epi8(lut,v);
                    }
                    for(int m=0;m<M;m++) {
                        auto even=_mm256_maddubs_epi16(u,fill(a[m][j/4+2*s]));
                        auto odd=_mm256_maddubs_epi16(v,fill(a[m][j/4+2*s+1]));
                        pair[m]=_mm256_add_epi16(pair[m],_mm256_add_epi16(even,odd));
                    }
                }
                for(int m=0;m<M;m++) acc[m]+=_mm256_madd_epi16(pair[m],_mm256_set1_epi16(nonlinear?1:2));
            }
        }
        for(int m=0;m<M;m++) {
            V y=acc[m]-fill((nonlinear?22:15)*sum[m]);
            std::memcpy(out.data()+N*m+r,&y,32);
        }
    }
}

template<int M>
void verify(const Matrix& w,const Input& x) {
    Result y={},z={},b={};
    decode::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),b.data());
    row<M,false>(w,x,y);
    row<M,true>(w,x,z);
    for(int r=0;r<N;r++) for(int m=0;m<M;m++) {
        int linear=0,lut=0,base=0;
        for(int k=0;k<K;k++) {
            int t=(r/16)*(K/32)+k/32;
            int tag=w.meta[t*16+r%16],bias=((tag&7)^4)-4;
            int q=(w.words[t*64+(k%32)/8*16+r%16]>>(4*(k%8)))&15;
            base+=(tag>>3)*(2*q-15-bias)*x[m*K+k];
            linear+=(2*q-15)*x[m*K+k];
            lut+=(levels[q]-22)*x[m*K+k];
        }
        if(z[m*N+r]!=lut || y[m*N+r]!=linear || b[m*N+r]!=base) std::abort();
    }
}

template<int M,int arm>
__attribute__((noinline)) void project_one(const Matrix& w,const Input& x,Result& y) {
    if constexpr(arm==0) decode::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),y.data());
    if constexpr(arm==1) row<M,false>(w,x,y);
    if constexpr(arm==2) row<M,true>(w,x,y);
}

double seconds(timeval t) { return t.tv_sec+t.tv_usec*1.e-6; }
template<int M>
void sweep(const std::vector<Matrix>& w,const Input& x,int threads,int direction) {
    using Clock=std::chrono::steady_clock;
    std::barrier gate(threads+1);
    std::vector<std::thread> workers;
    int arm=-1;
    constexpr int loops=24;
    for(int t=0;t<threads;t++) workers.emplace_back([&,t]{
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(t+1==6?0:t+1,&set);
        if(sched_setaffinity(0,sizeof set,&set)) std::abort();
        Result y={};
        for(;;) {
            gate.arrive_and_wait();
            if(arm<0) return;
            auto f=arm==0?project_one<M,0>:arm==1?project_one<M,1>:project_one<M,2>;
            for(int rep=0;rep<loops;rep++)
                for(int i=t*items/threads;i<(t+1)*items/threads;i++) {
                    f(w[i],x,y);
                    asm volatile(""::"m"(y):"memory");
                }
            gate.arrive_and_wait();
        }
    });
    for(int step=-3;step<12;step++) {
        int p=(step+6)%6;
        arm=p<3?p:5-p;
        if(direction) arm=2-arm;
        rusage before{},after{};
        if(getrusage(RUSAGE_SELF,&before)) std::abort();
        auto begin=Clock::now();
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        auto dt=std::chrono::duration<double>(Clock::now()-begin).count();
        if(getrusage(RUSAGE_SELF,&after)) std::abort();
        if(step>=0) std::printf("%d %d %d %.4f %.6f %.6f\n",M,threads,arm,dt*1.e6/(items*loops),
              seconds(after.ru_utime)-seconds(before.ru_utime),seconds(after.ru_stime)-seconds(before.ru_stime));
    }
    arm=-1;
    gate.arrive_and_wait();
    for(auto& t:workers) t.join();
}

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    int direction=std::atoi(argv[1]);
    std::mt19937 rng(5610);
    std::vector<Matrix> w(items);
    Input x;
    for(auto& a:x) a=int(rng()%255)-127;
    for(auto& m:w) {
        for(auto& q:m.words) q=rng();
        for(auto& g:m.meta) g=rng();
    }
    verify<1>(w.front(),x);
    verify<2>(w.back(),x);
    for(int v:{0,255,15,240}) {
        Matrix test;
        std::memset(&test,v,sizeof test);
        Input edge;
        std::fill_n(edge.begin(),K,127);
        std::fill_n(edge.begin()+K,K,-127);
        verify<2>(test,edge);
    }
    for(int t:{1,6}) {
        sweep<1>(w,x,t,direction);
        sweep<2>(w,x,t,direction);
    }
    std::puts("PASS");
}
