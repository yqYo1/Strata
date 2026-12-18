#include <array>
#include <numeric>
#include <atomic>

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using Byte=uint8_t;
constexpr int rows=512, n=2048, jobs=64;
constexpr int q4=1152,q6=1680,q8=2176;
#include "strata/kernels/cpu/native_expert.hpp"
namespace cpu=strata::kernels::cpu;
struct Matrix {
    const Byte* ptr;
    size_t pitch;
    int stride;
    const Byte* at(int id,int r=0) const {return ptr+id*pitch+r*stride;}
};
struct Pair {Matrix g,u;};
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

template<int K> struct Quantized {
    int8_t x[K];
    float scale[K/32];
    int16_t sum[K/16];
};
using Activation=Quantized<n>;
using Hidden=Quantized<rows>;
static float fp16(const Byte* p) {
    uint16_t bits;
    __builtin_memcpy(&bits,p,2);
    return _cvtsh_ss(bits);
}
struct Route {
    int expert, first, width;
};
constexpr int tokens=8;
struct Routing {
    Route single[jobs]{}, tile[4][jobs]{}, group[32]{};
    int size[4]={};
    Routing() {
        int i=0;
        int heavy[]={8,7,6,5,4,3,2,2,2,2,2};
        for(int e=0;e<32;++e) {
            int width=e<11?heavy[e]:1;
            if(i+width>jobs) std::abort();
            group[e]={e,i,width};
            for(int t=0;t<width;++t) {
                single[i+t]={e,i+t,1};
            }
            for(int a=0;a<4;++a) {
                for(int t=0;t<width;) {
                    int take=1<<a;
                    while(take>width-t) take/=2;
                    tile[a][size[a]++]={e,i+t,take};
                    t+=take;
                }
            }
            i+=width;
        }
        if(i!=jobs) std::abort();
    }
};
#include "host.inc"

struct Layer {
    cpu::NativeFmt fmt[2];
    std::vector<Byte> blobs[2];
    Layer(FILE* t,FILE* s,int d,long g4,long g8,long up,long down) {
        for(int b=0;b<2;++b) {
            auto& f=fmt[b];
            std::string err;
            if(!cpu::native_fmt(8,d==q6?14:12,n,rows,f,err)) {
                fprintf(stderr,"%s\n",err.c_str()); std::abort();
            }
            if(f.up_off!=q8*rows||f.down_off!=2*q8*rows||f.bytes!=f.down_off+d*rows) std::abort();
            // Only native down is called on the mixed blob. It uses down_off.
            if(b) {
                f.up_off=q4*rows;
                f.down_off=(q4+q8)*rows;
                f.bytes=f.down_off+d*rows;
            }
            blobs[b].resize(32*f.bytes);
            auto read=[&](FILE* file,long offset,size_t dst,size_t length) {
                if(!file||fseek(file,offset,SEEK_SET)) std::abort();
                for(int e=0;e<32;++e)
                    if(fread(blobs[b].data()+e*f.bytes+dst,1,length,file)!=length) std::abort();
            };
            read(b?s:t,b?g4:g8,0,f.up_off);
            read(t,up,f.up_off,q8*rows);
            read(t,down,f.down_off,d*rows);
        }
    }
};
struct Scratch {
    alignas(64) Byte input[tokens][cpu::kNativeActBytes],hidden[tokens][cpu::kNativeHBytes];
    Activation a[tokens];
    Hidden h[tokens];
    alignas(64) float z[tokens*rows];
    void prepare(int arm,const Layer& layer,const float* x) {
        for(int i=0;i<tokens;++i) {
            if(arm%3) prepare_cpu(x+i*n,a[i]);
            else cpu::native_quant_act(layer.fmt[0],x+i*n,input[i]);
        }
    }
    template<int D>
    void run(int arm,const Layer& layer,Route rt,float* y) {
        int b=arm%3==2;
        const auto& f=layer.fmt[b];
        auto base=layer.blobs[b].data();
        auto blob=base+rt.expert*f.bytes;
        if(arm%3==0) {
            const void* act[tokens];
            float* ff[tokens];
            for(int j=0;j<rt.width;++j) {
                act[j]=input[(rt.first+j)%tokens];
                ff[j]=z+j*rows;
            }
            cpu::native_gu_rows(f,blob,act,rt.width,ff,0,rows);
        } else {
            Pair m{{base,f.bytes,b?q4:q8},{base+f.up_off,f.bytes,q8}};
            auto gu=b?route_cpu<q4,32>:route_cpu<q8,32>;
            gu(m,rt,a,z);
        }
        if(arm<3) {
            const void* hp[tokens];
            float* out[tokens];
            for(int j=0;j<rt.width;++j) {
                cpu::native_quant_h(f,z+j*rows,hidden[j]);
                hp[j]=hidden[j];
                out[j]=y+n*j;
            }
            cpu::native_down_rows(f,blob,hp,rt.width,out,0,n);
        } else {
            for(int j=0;j<rt.width;++j) prepare_cpu(z+j*rows,h[j]);
            for(int start=0;start<n;start+=32)
                for(int j=0;j<rt.width;++j)
                    for(int r=start;r<start+32;++r)
                        y[n*j+r]=projection<D>(blob+f.down_off+r*(D/4),h[j]);
        }
    }
};

template<int D>
static void compare(const Layer& layer,const float* x,const Routing& plan) {
    constexpr int total=jobs*n;
    std::vector<double> oracle(total);
    // Common oracle: original Q4_K gate, converted up, unchanged down, no A8 rounding.
    for(auto rt:plan.group) {
        const auto& f=layer.fmt[1];
        auto base=layer.blobs[1].data()+rt.expert*f.bytes;
        for(int t=0;t<rt.width;++t) {
            int id=rt.first+t;
            auto src=x+(id%tokens)*n;
            double h[rows];
            for(int r=0;r<rows;++r) {
                double g=0,u=0;
                for(int j=0;j<n;++j) {
                    g+=value(base+r*q4,q4,j)*src[j];
                    u+=value(base+f.up_off+r*q8,q8,j)*src[j];
                }
                h[r]=g/(1+std::exp(-g))*u;
            }
            for(int r=0;r<n;++r) {
                double sum=0;
                for(int j=0;j<rows;++j) sum+=value(base+f.down_off+r*(D/4),D,j)*h[j];
                oracle[id*n+r]=sum;
            }
        }
    }
    std::array<std::vector<float>,6> ref;
    for(int arm=0;arm<6;++arm) {
        Scratch sc;
        sc.prepare(arm,layer,x);
        auto& y=ref[arm];
        y.assign(total,NAN);
        for(auto rt:plan.group) sc.run<D>(arm,layer,rt,y.data()+rt.first*n);
        double err=0,sig=0;
        for(int i=0;i<total;++i) {
            double diff=y[i]-oracle[i];
            sig+=oracle[i]*oracle[i];
            err+=diff*diff;
        }
        if(!(sig>0 && std::isfinite(sig) && std::isfinite(err))) std::abort();
        printf("error %d %d %.9g\n",D,arm,std::sqrt(err/sig));
    }
    for(int workers:{1,6}) {
        std::atomic<int> next{0};
        std::barrier sync(workers);
        std::vector<float> output(total);
        std::array<double,6> elapsed{};
        auto worker=[&](int id) {
            cpu_set_t mask;
            CPU_ZERO(&mask); CPU_SET(id,&mask);
            if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask)) std::abort();
            Scratch sc;
            using Clock=std::chrono::steady_clock;
            int reps=workers==1?3:9;
            for(int round=-1;round<3;++round) for(int arm:{0,1,2,3,4,5,5,4,3,2,1,0}) {
                if(id==0) std::fill(output.begin(),output.end(),NAN);
                sync.arrive_and_wait();
                auto start=Clock::now();
                for(int pass=0;pass<reps;++pass) {
                    if(id==0) next.store(0,std::memory_order_relaxed);
                    sync.arrive_and_wait();
                    sc.prepare(arm,layer,x);
                    for(;;) {
                        int e=next.fetch_add(1,std::memory_order_relaxed);
                        if(e>=32) break;
                        auto rt=plan.group[(pass+e)%32];
                        sc.run<D>(arm,layer,rt,output.data()+rt.first*n);
                    }
                    sync.arrive_and_wait();
                }
                elapsed[id]=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/reps;
                sync.arrive_and_wait();
                if(id==0) {
                    if(memcmp(output.data(),ref[arm].data(),total*sizeof(float))) std::abort();
                    if(round>=0) printf("time %d %d %d %d %.4f\n",D,workers,round,arm,
                        *std::max_element(elapsed.begin(),elapsed.begin()+workers));
                }
            }
        };
        std::vector<std::thread> pool;
        for(int i=0;i<workers;++i) pool.emplace_back(worker,i);
        for(auto& th:pool) th.join();
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    auto t=fopen(argv[1],"rb"),s=fopen(argv[2],"rb");
    Routing plan{};
    std::vector<float> source(tokens*n);
    std::mt19937 rng(418);
    for(auto& v:source) v=(int(rng()%65536)-32768)/8192.f;
    for(int i=0;i<32;++i) {
        source[i]=0;
        source[i+32]=i==0?127.f:float(i-16)+.5f;
    }
    compare<q6>(Layer(t,s,q6,1342141664L,1342147840L,1630579968L,1120832768L),source.data(),plan);
    compare<q4>(Layer(t,s,q4,3859466720L,4656390656L,4944822784L,4504281600L),source.data(),plan);
    fclose(t); fclose(s);
    puts("decode PASS");
}
