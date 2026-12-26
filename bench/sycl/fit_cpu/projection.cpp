// Zen 3 decode projection screen. FQ4 arithmetic from the FITQ 2.0 specification.
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
// Apache-2.0 / CC-BY-4.0. See docs/QWEN4_ARC.md for attribution and scope.
#include "qwen4_row_decode.hpp"
#include "fold.hpp"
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
using decode::dot4;
constexpr int K=2048,N=512,items=192;
struct alignas(64) Matrix {
    uint32_t words[K*N/8];
    uint8_t meta[K*N/32];
};
using Input=std::array<int8_t,K*2>;
using Result=std::array<int32_t,N*2>;
constexpr uint32_t k0[]={0xa4b0a0d3,0x56a38bfb,0x67bc822d,0xed744423};
constexpr uint32_t k1[]={0xca260199,0xe0a3bae7,0x30541ca5,0x6764aa37};

// Same 16x16 rings, grouped by 16 output rows then K for sequential CPU access.
// Each row's last coarse state is its own word. The three preceding
// states draw bytes from the previous row (cyclic within this tile).
template<int M>
void fq(const Matrix& w,const Input& x,Result& out) {
    int32_t a[M][K/4];
    std::memcpy(a,x.data(),sizeof a);
    int sum[M]={};
    for(int m=0;m<M;m++) for(int j=0;j<K;j++) sum[m]+=x[m*K+j];
    for(int i=0;i<N;i+=16) {
        V acc[2][M]={};
        for(int j=0;j<K;j+=16) {
            const auto* tile=w.words+(i/16*(K/16)+j/16)*32;
            V first=load(tile),last=load(tile+8);
            for(int h=0;h<2;h++) {
                V cur=h?last:first,other=h?first:last;
                V prev=_mm256_alignr_epi8(cur,_mm256_permute2x128_si256(other,cur,0x21),12);
                V fine=load(tile+16+8*h);
                for(int p=0;p<4;p++) {
                    V s=cur;
                    if(p<3) s=_mm256_slli_epi32(prev,8*(p+1))|_mm256_srli_epi32(cur,24-8*p);
                    V u=_mm256_mullo_epi32(s,fill(k0[p])),v=_mm256_mullo_epi32(s,fill(k1[p]));
                    V mask=fill(0x0f0f0f0f);
                    V coarse=_mm256_add_epi8(_mm256_add_epi8(u&mask,_mm256_srli_epi32(u,4)&mask),v&mask);
                    V code=_mm256_add_epi8(coarse,_mm256_slli_epi32(_mm256_srli_epi32(fine,2*p)&fill(0x03030303),2));
                    for(int m=0;m<M;m++) acc[h][m]+=dot4(code,a[m][j/4+p]);
                }
            }
        }
        for(int h=0;h<2;h++) for(int m=0;m<M;m++) {
            V y=acc[h][m]+acc[h][m]-fill(57*sum[m]);
            std::memcpy(out.data()+N*m+i+8*h,&y,32);
        }
    }
}

template<int M>
void verify(const Matrix& w,const Input& x) {
    Result y={},z={};
    decode::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),y.data());
    folded::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),z.data());
    if(y!=z) std::abort();
    fq<M>(w,x,z);
    for(int r=0;r<N;r++) for(int m=0;m<M;m++) {
        int dot=0,base=0;
        for(int j=0;j<K;j+=16) {
            auto tile=w.words+(r/16*(K/16)+j/16)*32;
            for(int p=0;p<4;p++) {
                uint32_t s=0;
                for(int b=0;b<4;b++) {
                    int idx=(4*r+p+61+b)%64;
                    s=(s<<8)|((tile[idx/4]>>(24-8*(idx%4)))&255);
                }
                for(int e=0;e<4;e++) {
                    int u=(s*k0[p]>>(8*e))&255,v=(s*k1[p]>>(8*e))&15;
                    int f=(tile[16+r%16]>>(8*e+2*p))&3;
                    dot+=(2*((u&15)+(u>>4)+v+4*f)-57)*x[m*K+j+4*p+e];
                }
            }
            for(int b=0;b<16;b++) {
                int k=j+b,t=(r/16)*(K/32)+k/32;
                int tag=w.meta[t*16+r%16],bias=((tag&7)^4)-4;
                int q=(w.words[t*64+(k%32)/8*16+r%16]>>(4*(k%8)))&15;
                base+=(tag>>3)*(2*q-15-bias)*x[m*K+k];
            }
        }
        if(z[m*N+r]!=dot || y[m*N+r]!=base) std::abort();
    }
}

template<int M,int arm>
__attribute__((noinline)) void project_one(const Matrix& w,const Input& x,Result& y) {
    if constexpr(arm==0) decode::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),y.data());
    if constexpr(arm==1) folded::project<false,true,M>(K,N,w.words,nullptr,w.meta,x.data(),y.data());
    if constexpr(arm==2) fq<M>(w,x,y);
}

double seconds(timeval t) { return t.tv_sec+t.tv_usec*1.e-6; }
template<int M>
void sweep(const std::vector<Matrix>& w,const Input& x,int threads,int direction) {
    using Clock=std::chrono::steady_clock;
    std::barrier gate(threads+1);
    std::vector<std::thread> workers;
    int arm=-1;
    constexpr int loops=4;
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
