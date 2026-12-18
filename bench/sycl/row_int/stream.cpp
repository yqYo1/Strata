// CPU-only four-token projection screen with a working set larger than L3.
#include <algorithm>
#include <barrier>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <pthread.h>
#include <thread>
#include <vector>

void decode_cpu(int,int,int,const uint32_t*,const uint32_t*,const uint8_t*,const int8_t*,int32_t*);
decltype(decode_cpu) decode_packed, decode_four;

constexpr int copies=96;
template<class T> auto take(std::ifstream& f,int len,int count=1) {
    std::vector<T> a(len*count);
    if(!f.read(reinterpret_cast<char*>(a.data()),len*sizeof(T))) std::abort();
    for(int i=1;i<count;++i) std::copy_n(a.data(),len,a.data()+i*len);
    return a;
}

void trial(std::ifstream& f,int layer,int part,int reverse) {
    int k=part==2?512:2048,n=1048576/k,bits=part==2 && layer==5?6:4;
    f.seekg((32*k+k)*4,std::ios::cur);
    auto a=take<int8_t>(f,32*k);
    f.seekg(32*4+n*k*2,std::ios::cur);
    auto ref=take<int32_t>(f,32*n);
    f.seekg(32*n*4,std::ios::cur);
    auto lo=take<uint32_t>(f,n*k/8,copies);
    auto hi=bits==6?take<uint32_t>(f,n*k/16,copies):std::vector<uint32_t>(1);
    auto meta=take<uint8_t>(f,n*k/32,copies);
    f.seekg(n*2,std::ios::cur);
    std::vector<int32_t> out(4*n*copies);
    auto run=[&](int mode,int i,int row){
        for(int j=0;j<4;j+=mode?4:1) (mode?decode_four:decode_packed)(bits,k,n,lo.data()+i*(n*k/8),
            hi.data()+(bits==6?i*(n*k/16):0),meta.data()+i*(n*k/32),
            a.data()+(row+j)*k,out.data()+(4*i+j)*n);
    };
    auto verify=[&](int row){
        for(int i=0;i<copies;++i)
            if(!std::equal(ref.data()+row*n,ref.data()+(row+4)*n,out.data()+4*i*n)) std::abort();
    };
    for(int mode:{0,1}) for(int row=0;row<32;row+=4) {
        run(mode,row,row);
        if(!std::equal(ref.data()+row*n,ref.data()+(row+4)*n,out.data()+4*row*n)) std::abort();
    }
    for(int threads:{1,6}) {
        std::barrier sync(threads+1);
        std::vector<std::thread> workers;
        for(int id=0;id<threads;++id) workers.emplace_back([&,id]{
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET((id+2)%6,&set);
            if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set)) std::abort();
            for(int s=0;s<10;++s) {
                sync.arrive_and_wait();
                int mode=((s%4==0 || s%4==3)?1:0)^reverse;
                for(int r=0;r<4;++r) for(int i=id;i<copies;i+=threads)
                    run(mode,i,4*((s*4+r)%8));
                sync.arrive_and_wait();
            }
        });
        std::printf("us %d %d %d",layer,part,threads);
        for(int s=0;s<10;++s) {
            auto start=std::chrono::steady_clock::now();
            sync.arrive_and_wait();
            sync.arrive_and_wait();
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            verify(4*((4*s+3)%8));
            if(s>=2) std::printf(" %.4f",us/(copies*4));
        }
        for(auto& t:workers) t.join();
        std::puts("");
    }
}

int main(int argc,char** argv) {
    if(argc!=3) return 2;
    std::ifstream f(argv[1],std::ios::binary);
    for(int layer:{0,5}) for(int part=0;part<3;++part) trial(f,layer,part,std::atoi(argv[2]));
    if(!f || f.peek()!=std::char_traits<char>::eof()) return 1;
    std::puts("PASS");
}
