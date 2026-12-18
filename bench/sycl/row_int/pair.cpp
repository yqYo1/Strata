// Full row-v1 CPU decode jobs. One group uses three different expert
// records for the same two tokens. No timing for dispatch or reduction.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <algorithm>
#include <barrier>
#include "prior.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace strata::sycl_backend::qwen4_row;
namespace fs = std::filesystem;
using Bytes = std::span<const uint8_t>;
using Floats = std::span<const float>;
constexpr int groups=60, fanout=3, width=2048, pair_size=width*2;

static void require(bool valid) {
    if (!valid) throw std::runtime_error("invalid decode job or result");
}

template<int rows, bool reuse>
static void group(Bytes file, Floats signs, int layer, int index, Floats tokens,
                  std::span<float> out, decode::Workspace& scratch) {
    decode::Input<rows> prepared[2/rows];
    for(int e=0;e<fanout;++e) {
        auto record=Layout::expert(file,layer,(53*(index*fanout+e)+97)%256);
        for(int t=0;t<2;t+=rows) {
            auto& a=prepared[t/rows];
            if(!reuse || !e)
                decode::prepare(a,layer,signs,tokens.subspan(t*width,rows*width),scratch);
            decode::prepared_expert(record,layer,signs,a,
                out.subspan(e*pair_size+t*width,rows*width),scratch);
        }
    }
}

static void check_layer(Bytes file, Floats signs, int layer, Floats x) {
    auto rec=Layout::expert(file,layer,255);
    decode::Workspace scratch;
    prior::Workspace original;
    std::array<float,width*4> ref,all;
    for(int r=0;r<4;++r)
        prior::expert<1>(rec,layer,signs,x.subspan(r*width,width),
                         std::span(ref).subspan(r*width,width),original);
    decode::expert<4>(rec,layer,signs,x.first(4*width),all,scratch);
    require(std::memcmp(ref.data(),all.data(),sizeof(ref))==0);
    decode::Input<2> a;
    decode::prepare(a,layer,signs,x.first(pair_size),scratch);
    decode::prepared_expert(rec,layer,signs,a,std::span(all).first(pair_size),scratch);
    require(std::memcmp(ref.data(),all.data(),pair_size*sizeof(float))==0);
    try {
        decode::prepared_expert(rec,(layer+1)%40,signs,a,std::span(all).first(pair_size),scratch);
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("stale input accepted");
}

static void measure(Bytes file, Floats signs, int layer, Floats tokens, int count, bool reverse) {
    using Clock=std::chrono::steady_clock;
    constexpr int stride=pair_size*fanout;
    std::vector<float> ref(groups*stride), result(ref.size());
    prior::Workspace original;
    for(int i=0;i<groups;++i) for(int e=0;e<fanout;++e) for(int r=0;r<2;++r) {
        auto record=Layout::expert(file,layer,(53*(i*fanout+e)+97)%256);
        prior::expert<1>(record,layer,signs,tokens.subspan(i*pair_size+r*width,width),
                         std::span(ref).subspan(i*stride+e*pair_size+r*width,width),original);
    }
    for(float f:ref) require(std::isfinite(f));
    std::barrier sync(count+1);
    std::vector<std::thread> workers;
    constexpr int samples=25, passes=3;
    auto mode=[=](int s) { int i=s%10; int arm=i<5?i:9-i; return reverse?4-arm:arm; };
    for(int id=0;id<count;++id) workers.emplace_back([&,id] {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((id+2)%6,&set);
        require(!pthread_setaffinity_np(pthread_self(),sizeof(set),&set));
        decode::Workspace work;
        prior::Workspace baseline;
        decltype(&group<1,false>) methods[]={group<1,false>,group<1,true>,group<2,false>,group<2,true>};
        for(int s=0;s<samples;++s) {
            auto fn=mode(s)?methods[mode(s)-1]:nullptr;
            sync.arrive_and_wait();
            for(int p=0;p<passes;++p)
                for(int i=id;i<groups;i+=count) {
                    if(fn) {
                        fn(file,signs,layer,i,tokens.subspan(i*pair_size,pair_size),
                           std::span(result).subspan(i*stride,stride),work);
                    } else {
                        for(int e=0;e<fanout;++e) {
                            auto record=Layout::expert(file,layer,(53*(i*fanout+e)+97)%256);
                            for(int r=0;r<2;++r)
                                prior::expert<1>(record,layer,signs,tokens.subspan(i*pair_size+r*width,width),
                                    std::span(result).subspan(i*stride+e*pair_size+r*width,width),baseline);
                        }
                    }
                }
            sync.arrive_and_wait();
        }
    });
    std::printf("us %d %d",layer,count);
    for(int s=0;s<samples;++s) {
        std::fill(result.begin(),result.end(),-12345.f);
        auto start=Clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        require(!std::memcmp(ref.data(),result.data(),ref.size()*sizeof(float)));
        if(s>=5) std::printf(" %.4f",elapsed/(groups*fanout*passes));
    }
    for(auto& t:workers) t.join();
    std::puts("");
}

int main(int argc,char** argv) {
    require(argc==3);
    fs::path root=argv[1];
    std::vector<float> signs(Layout::sign_count), tokens(groups*pair_size);
    std::ifstream f(root/"row-signs.bin",std::ios::binary), header(root/"native_experts.txt");
    require(f.read(reinterpret_cast<char*>(signs.data()),signs.size()*sizeof(float)).good());
    require(f.peek()==EOF);
    auto path=root/"experts.bin";
    Layout::validate(header,fs::file_size(path),signs);
    int fd=open(path.c_str(),O_RDONLY);
    require(fd>=0);
    void* base=mmap(nullptr,Layout::total_bytes,PROT_READ,MAP_PRIVATE,fd,0);
    require(base!=MAP_FAILED && !close(fd));
    Bytes file(static_cast<const uint8_t*>(base),Layout::total_bytes);
    uint32_t seed=4351;
    for(float& v:tokens) {
        seed=seed*1664525u+1013904223u;
        v=(int(seed>>16)-32768)*0x1p-16f;
    }
    for(int l=0;l<Layout::layers;++l) check_layer(file,signs,l,tokens);
    for(int l:{0,5}) for(int workers:{1,5}) measure(file,signs,l,tokens,workers,std::atoi(argv[2]));
    require(!munmap(base,Layout::total_bytes));
    std::puts("PASS");
}
