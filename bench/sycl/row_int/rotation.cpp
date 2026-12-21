#include "rotation.hpp"
#include <barrier>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#include <pthread.h>

using namespace row_engine::decode_rotation;
using namespace strata::sycl_backend::qwen4_row;
static void require(bool b) { if(!b) std::abort(); }

template<int K>
struct alignas(64) Record {
    float x[K],sign[K],rotated[K],step;
    int8_t codes[K];
    void check(const Record& ref) const {
        require(!std::memcmp(rotated,ref.rotated,sizeof rotated));
        require(!std::memcmp(&step,&ref.step,sizeof step));
        require(!std::memcmp(codes,ref.codes,sizeof codes));
    }
};

template<int K,int mode>
[[gnu::noinline]] void run(Record<K>& r) {
    const float norm=float(1./std::sqrt(double(K)));
    if constexpr(mode<0) decode::decode_prepare(K,r.x,r.sign,norm,r.rotated,r.codes,&r.step);
    else prepare<K,(mode&1)!=0,(mode&2)!=0>(r.x,r.sign,norm,r.rotated,r.codes,&r.step);
}

template<int K>
void measure(bool reverse) {
    constexpr int workers=6, batch=16, loops=8192;
    std::vector<Record<K>> ref(workers*batch);
    uint32_t seed=4759;
    for(int j=0;j<workers*batch;++j) {
        auto& r=ref[j];
        for(int i=0;i<K;++i) {
            seed=seed*1664525u+1013904223u;
            r.x[i]=std::ldexp(float(int(seed>>16)-32768),j%41-30);
            r.sign[i]=seed&0x8000?1.f:-1.f;
            if(j==0) r.x[i]=i%2?-0.f:0.f;
            if(j==1) r.x[i]*=1.e-32f;
            if(j==2) r.x[i]=float(i==K-1);
        }
        run<K,-1>(r);
        auto tmp=r;
        for(auto fn:{run<K,0>,run<K,1>,run<K,2>,run<K,3>}) {
            std::memset(tmp.rotated,255,sizeof tmp.rotated);
            fn(tmp);
            tmp.check(r);
        }
    }
    auto work=ref;
    std::barrier sync(workers+1);
    std::vector<std::thread> pool;
    using Fn=void(*)(Record<K>&);
    Fn fn[]={run<K,-1>,run<K,0>,run<K,1>,run<K,2>,run<K,3>};
    auto order=[=](int s){int j=s%10<5?s%10:9-s%10;return reverse?4-j:j;};
    for(int id=0;id<workers;++id) pool.emplace_back([&,id] {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(id,&mask);
        require(!pthread_setaffinity_np(pthread_self(),sizeof mask,&mask));
        for(int s=0;s<35;++s) {
            auto f=fn[order(s)];
            sync.arrive_and_wait();
            for(int j=0;j<loops;++j) f(work[id*batch+j%batch]);
            sync.arrive_and_wait();
        }
    });
    for(int s=0;s<35;++s) {
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
        for(int i=0;i<workers*batch;++i) work[i].check(ref[i]);
        if(s>=5) std::printf("ns %d %d %.4f\n",K,order(s),ns/loops);
    }
    for(auto& t:pool) t.join();
}

int main(int argc,char** argv) {
    require(argc==2);
    measure<2048>(argv[1][0]=='1');
    measure<512>(argv[1][0]=='1');
    std::puts("PASS");
}
