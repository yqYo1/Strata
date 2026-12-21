// Decode-only. Group repeated uses of one expert without changing row order.
#include "group.hpp"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace strata::sycl_backend::qwen4_row;
using Bytes=std::span<const uint8_t>;
using Floats=std::span<const float>;
constexpr int jobs=180;

static void require(bool ok,int line=__builtin_LINE()) {
    if(!ok) {
        std::fprintf(stderr,"failed line %d\n",line);
        throw std::runtime_error("invalid job or reduction");
    }
}

static void measure(Bytes file,Floats signs,int layer,Floats input,int rows,int workers,bool reverse) {
    const int stride=rows*2048;
    constexpr int passes=2;
    std::vector<float> ref(jobs*stride),out(ref.size());
    auto run=[&](int mode,int id,int count,std::span<float> result) {
        decode::Workspace w;
        float x[4*2048],y[4*2048];
        for(int i=id;i<jobs;i+=count) {
            auto blob=Layout::expert(file,layer,(53*i+97)%256);
            for(int t=0;t<rows;) {
                int left=rows-t;
                int n=(mode&2) && left>=4 ? 4 :
                      (mode&1) && left>=3 && left!=4 ? 3 : std::min(2,left);
                // Mode 3 keeps five as 3+2 instead of leaving a singleton.
                if(mode==3 && left==5) n=3;
                auto offset=[&](int r) { return ((t+r)*jobs+i)*2048; };
                if(n==1) {
                    decode::expert<1>(blob,layer,signs,input.subspan(offset(0),2048),
                                      result.subspan(offset(0),2048),w);
                } else {
                    for(int r=0;r<n;++r)
                        std::memcpy(x+2048*r,input.data()+offset(r),2048*sizeof(float));
                    if(n==2) {
                        decode::Input<2> a;
                        decode::prepare(a,layer,signs,{x,4096},w);
                        decode::prepared_expert(blob,layer,signs,a,{y,4096},w);
                    } else if(n==3) {
                        decode::expert<3>(blob,layer,signs,{x,6144},{y,6144},w);
                    } else {
                        decode::expert<4>(blob,layer,signs,{x,8192},{y,8192},w);
                    }
                    for(int r=0;r<n;++r)
                        std::memcpy(result.data()+offset(r),y+2048*r,2048*sizeof(float));
                }
                t+=n;
            }
        }
    };
    run(0,0,1,ref);
    for(float v:ref) require(std::isfinite(v));
    std::barrier sync(workers+1);
    std::vector<std::thread> pool;
    for(int id=0;id<workers;++id) pool.emplace_back([&,id] {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET((id+2)%6,&mask);
        require(!pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask));
        for(int s=0;s<20;++s) {
            int mode=(s%8<4?s%8:7-s%8)^(reverse?3:0);
            sync.arrive_and_wait();
            for(int p=0;p<passes;++p) run(mode,id,workers,out);
            sync.arrive_and_wait();
        }
    });
    using Clock=std::chrono::steady_clock;
    std::printf("us %d %d %d",layer,rows,workers);
    for(int s=0;s<20;++s) {
        std::fill(out.begin(),out.end(),-12345.f);
        auto start=Clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(std::memcmp(ref.data(),out.data(),ref.size()*sizeof(float))) {
            for(size_t i=0;i<ref.size();++i) if(std::memcmp(&ref[i],&out[i],sizeof(float))) {
                std::fprintf(stderr,"layer %d rows %d workers %d sample %d index %zu got %a expected %a\n",
                             layer,rows,workers,s,i,out[i],ref[i]);
                require(false);
            }
        }
        if(s>=4) std::printf(" %.5f",us/(passes*jobs));
    }
    for(auto& t:pool) t.join();
    std::puts("");
}

int main(int argc,char** argv) {
    require(argc==3);
    std::filesystem::path root=argv[1];
    std::ifstream header(root/"native_experts.txt"),f(root/"row-signs.bin",std::ios::binary);
    std::vector<float> signs(Layout::sign_count),x(jobs*8*2048);
    require(f.read(reinterpret_cast<char*>(signs.data()),signs.size()*4).good() && f.peek()==EOF);
    auto path=root/"experts.bin";
    Layout::validate(header,std::filesystem::file_size(path),signs);
    int fd=open(path.c_str(),O_RDONLY);
    require(fd>=0);
    auto p=mmap(nullptr,Layout::total_bytes,PROT_READ,MAP_PRIVATE,fd,0);
    require(p!=MAP_FAILED && !close(fd));
    Bytes file(static_cast<const uint8_t*>(p),Layout::total_bytes);
    uint32_t seed=4351;
    for(float& v:x) {
        seed=seed*1664525u+1013904223u;
        v=(int(seed>>16)-32768)*0x1p-16f;
    }
    for(int l:{0,5}) for(int rows=3;rows<=8;++rows)
        measure(file,signs,l,x,rows,6,argv[2][0]=='1');
    require(!munmap(p,Layout::total_bytes));
    std::puts("PASS");
}
