// T=1 decode, 2048 -> 512. Standalone host screen, finite activation fixtures.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <thread>
#include <pthread.h>
#include <barrier>

namespace strata::quant::avx2 {
void quantize_q8_K_avx2(const float*, void*, int64_t);
void dot_q4_K_q8_K_opt(int, float*, const void*, const void*);
void quantize_q8_0(const float*,void*,int64_t);
void dot_q8_0_q8_0(int,float*,const void*,const void*);
void dot_q8_0_q8_0_opt(int,float*,const void*,const void*);
void dot_q8_0_q8_0_x4_avx2(int,float*,const void*,size_t,const void*);
void dot_q6_K_q8_K_opt(int,float*,const void*,const void*);
}
using namespace strata::quant::avx2;
using Byte=uint8_t;
constexpr int rows=512, n=2048, jobs=60, passes=50;
constexpr int q4=1152,q6=1680,q8=2176;
struct Matrix {
    int stride;
    std::vector<Byte> data;
    Matrix(FILE* fp,long offset,int bytes):stride(bytes),data(jobs*rows*bytes) {
        if(!fp || fseek(fp,offset+148L*rows*bytes,SEEK_SET) ||
           fread(data.data(),1,data.size(),fp)!=data.size()) std::abort();
    }
    const Byte* at(int id,int r=0) const { return data.data()+(id*rows+r)*stride; }
};
struct Pair {const Matrix& g; const Matrix& u;};
struct Input {
    alignas(64) Byte k[2336], plain[q8];
};
static double half(const Byte* p) {
    uint16_t d;
    memcpy(&d,p,2);
    return _cvtsh_ss(d);
}
// Independent scalar decoding of each weight and the actual quantized input.
static double value(const Byte* w,int bytes,int j) {
    if(bytes==q8) {
        w+=34*(j/32);
        return half(w)*int8_t(w[2+j%32]);
    }
    w+=(bytes/8)*(j/256);
    int i=j%256;
    if(bytes==q4) {
        int g=i/32;
        auto s=w+4;
        int scale=g<4?s[g]&63:(s[g+4]&15)+16*(s[g-4]>>6);
        int min=g<4?s[g+4]&63:(s[g+4]>>4)+16*(s[g]>>6);
        int code=(w[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
        return half(w)*scale*code-half(w+2)*min;
    }
    int lane=i%32, part=i/128, group=(i/32)%4;
    int lo=(w[64*part+32*(group%2)+lane]>>(4*(group/2)))&15;
    int hi=(w[128+32*part+lane]>>(2*group))&3;
    return half(w+208)*int8_t(w[192+i/16])*(lo+16*hi-32);
}
static double activation(const Input& a,int bytes,int j) {
    if(bytes==q8) return value(a.plain,q8,j);
    auto p=a.k+292*(j/256);
    float d;
    memcpy(&d,p,4);
    return double(d)*int8_t(p[4+j%256]);
}
template<int G,int U>
__attribute__((noinline)) static void run(Pair m,int id,const Input& a,float* y) {
    auto g=m.g.at(id),u=m.u.at(id);
    for(int r=0;r<rows;++r) {
        if constexpr(G==q8) dot_q8_0_q8_0(n,y+r,g+r*G,a.plain);
        else dot_q4_K_q8_K_opt(n,y+r,g+r*G,a.k);
        if constexpr(U==q8) dot_q8_0_q8_0(n,y+rows+r,u+r*U,a.plain);
        else dot_q6_K_q8_K_opt(n,y+rows+r,u+r*U,a.k);
    }
}
template<bool four>
static void converted(Pair m,int id,const Input& a,float* y) {
    for(int r=0;r<rows;r+=four?4:1) {
        if constexpr(four) {
            dot_q8_0_q8_0_x4_avx2(n,y+r,m.g.at(id,r),q8,a.plain);
            dot_q8_0_q8_0_x4_avx2(n,y+rows+r,m.u.at(id,r),q8,a.plain);
        } else {
            dot_q8_0_q8_0_opt(n,y+r,m.g.at(id,r),a.plain);
            dot_q8_0_q8_0_opt(n,y+rows+r,m.u.at(id,r),a.plain);
        }
    }
}
using Kernel=void(*)(Pair,int,const Input&,float*);
struct Arm {Pair m; Kernel fn;};
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    auto t=fopen(argv[1],"rb"),s=fopen(argv[2],"rb");
    Matrix g(t,6200838144L,q8),u(t,6489270272L,q8);
    Matrix gate(s,5005455328L,q4),up(s,5159669728L,q6);
    fclose(s); fclose(t);
    const Arm arms[]={{{g,u},run<q8,q8>},{{gate,u},run<q4,q8>},
                      {{g,up},run<q8,q6>},{{gate,up},run<q4,q6>}};
    std::mt19937 rng(418);
    Input x[jobs];
    for(auto& a:x) {
        float v[n];
        for(float& f:v) f=(int(rng()%65536)-32768)/8192.f;
        quantize_q8_0(v,a.plain,n);
        quantize_q8_K_avx2(v,a.k,n);
    }
    double worst[4]={},rel[4]={};
    for(int id=0;id<jobs;++id) {
        float y[4][2*rows];
        for(int b=0;b<4;++b) arms[b].fn(arms[b].m,id,x[id],y[b]);
        for(int b=0;b<4;++b) {
            int offset=(b/2)*rows;
            const Matrix& w=offset?arms[b].m.u:arms[b].m.g;
            auto result=y[b]+offset;
            if(memcmp(result,y[b^(offset?1:2)]+offset,rows*sizeof(float))) std::abort();
            for(int r=0;r<rows;++r) {
                double sum=0,mag=0;
                for(int j=0;j<n;++j) {
                    double term=value(w.at(id,r),w.stride,j)*activation(x[id],w.stride,j);
                    sum+=term; mag+=std::abs(term);
                }
                double e=std::abs(result[r]-sum);
                worst[b]=std::max(worst[b],e);
                rel[b]=std::max(rel[b],mag?e/mag:0.);
                if(!std::isfinite(e)||e>2e-6*mag) {
                    fprintf(stderr,"arm %d id %d row %d got %.9g expected %.9g mag %.9g\n",
                            b,id,r,result[r],sum,mag);
                    return 4;
                }
            }
        }
    }
    for(int i=0;i<4;++i) printf("oracle %d %.9g %.9g\n",i,worst[i],rel[i]);
    const Arm trial[]={arms[0],{{g,u},converted<false>},{{g,u},converted<true>},arms[3]};
    for(int id=0;id<jobs;++id) {
        float y[3][2*rows];
        for(int b=0;b<3;++b) trial[b].fn(trial[b].m,id,x[id],y[b]);
        if(memcmp(y[0],y[1],sizeof(y[0]))||memcmp(y[0],y[2],sizeof(y[0]))) return 5;
    }
    for(int workers:{1,6}) {
        std::barrier barrier(workers);
        double seconds[6]={},checks[6][4]={};
        auto worker=[&](int id) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(workers==1?3:id,&mask);
            if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask)) std::abort();
            alignas(64) float y[2*rows];
            for(int rep=0;rep<3;++rep) for(int b:{0,1,2,3,3,2,1,0}) {
                const auto arm=trial[b];
                barrier.arrive_and_wait();
                auto start=std::chrono::steady_clock::now();
                double sum=0;
                for(int pass=0;pass<passes;++pass) for(int i=id;i<jobs;i+=workers) {
                    arm.fn(arm.m,i,x[(i+pass)%jobs],y);
                    sum+=y[i]+y[rows+i];
                }
                seconds[id]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                if(!std::isfinite(sum)||(checks[id][b==3?3:0] && checks[id][b==3?3:0]!=sum)) std::abort();
                checks[id][b==3?3:0]=sum;
                barrier.arrive_and_wait();
                if(!id) {
                    printf("pool %d %d %d %.4f\n",workers,rep,b,
                           1e6*(*std::max_element(seconds,seconds+workers))/(jobs*passes));
                    fflush(stdout);
                }
            }
        };
        std::vector<std::thread> pool;
        for(int i=0;i<workers;++i) pool.emplace_back(worker,i);
        for(auto& t:pool) t.join();
    }
}
