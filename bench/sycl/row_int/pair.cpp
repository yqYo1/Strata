// Full row-v1 CPU decode jobs. One group uses three different expert
// records for the same two tokens. No timing for dispatch or reduction.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <algorithm>
#include <atomic>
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

// Reuse the checked single-row reference on each CPU slot. The layer
// barrier includes dispatch, gather, scatter and the longest worker tail.
struct Frame {
    int layer, batch;
    int32_t res[256], ids[64];
    std::vector<float> x,expected,actual;
};

struct Job {
    int expert, count, slot[4];
};

static int schedule(const Frame& f, int mode, Job* jobs) {
    int length=0;
    uint64_t taken=0;
    for(int i=0;i<f.batch*8;++i) {
        int e=f.ids[i];
        if(f.res[e]>=0 || ((taken>>i)&1)) continue;
        auto& job=jobs[length++];
        job.expert=e;
        job.slot[0]=i;
        int found=1;
        for(int j=i+1;mode && j<f.batch*8 && found<4;++j)
            if(f.ids[j]==e) job.slot[found++]=j;
        job.count=(mode&2) && found==4 ? 4 : (mode&1) && found>=2 ? 2 : 1;
        for(int j=1;j<job.count;++j) taken|=uint64_t(1)<<job.slot[j];
    }
    return length;
}

template<int rows>
static void serve(Bytes record,Floats signs,Frame& f,const Job& job,decode::Workspace& work) {
    std::array<float,rows*width> x,y;
    for(int r=0;r<rows;++r)
        std::memcpy(x.data()+r*width,f.x.data()+job.slot[r]/8*width,width*sizeof(float));
    if constexpr(rows==2) {
        decode::Input<2> prepared;
        decode::prepare(prepared,f.layer,signs,x,work);
        decode::prepared_expert(record,f.layer,signs,prepared,y,work);
    } else {
        decode::expert<4>(record,f.layer,signs,x,y,work);
    }
    for(int r=0;r<rows;++r)
        std::memcpy(f.actual.data()+job.slot[r]*width,y.data()+r*width,width*sizeof(float));
}

static int dispatch(const Frame& f,int mode,Job* jobs,int workers) {
    int length=schedule(f,1,jobs);
    if(mode&2) {
        for(int i=0;i<length && length<workers;++i) {
            if(jobs[i].count!=2) continue;
            jobs[i].count=1;
            jobs[length++]={jobs[i].expert,1,{jobs[i].slot[1]}};
        }
    }
    if(mode&1) {
        int first=0;
        for(int i=0;i<length;++i)
            if(jobs[i].count==2) {
                if(first!=i) std::swap(jobs[first],jobs[i]);
                ++first;
            }
    }
    return length;
}

static void replay(Bytes file,Floats signs,const char* path,bool reverse,bool policy) {
    std::ifstream source(path,std::ios::binary);
    std::vector<Frame> frames(480);
    prior::Workspace reference;
    int total=0;
    for(int i=0;i<480;++i) {
        auto& f=frames[i];
        auto read=[&](void* dst,int bytes) {
            require(source.read(static_cast<char*>(dst),bytes).good());
        };
        read(&f.layer,4);
        read(&f.batch,4);
        require(f.layer==i%40 && f.batch>=1 && f.batch<=8);
        read(f.res,sizeof(f.res));
        read(f.ids,32*f.batch);
        source.seekg(32*f.batch,std::ios::cur);
        f.x.resize(f.batch*width);
        read(f.x.data(),4*f.batch*width);
        f.expected.resize(f.batch*8*width,-12345.f);
        f.actual.resize(f.expected.size());
        for(int j=0;j<f.batch*8;++j) {
            int e=f.ids[j];
            require(e>=0 && e<256);
            if(f.res[e]>=0) continue;
            prior::expert<1>(Layout::expert(file,f.layer,e),f.layer,signs,
                             std::span(f.x).subspan(j/8*width,width),
                             std::span(f.expected).subspan(j*width,width),reference);
            ++total;
        }
    }
    require(total==6835 && source.peek()==EOF);
    constexpr int workers=5, samples=20;
    std::barrier sync(workers+1);
    std::vector<std::thread> pool;
    Job jobs[64]{};
    std::atomic<int> cursor;
    int length=0;
    for(int id=0;id<workers;++id) pool.emplace_back([&,id] {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((id+2)%6,&set);
        require(!pthread_setaffinity_np(pthread_self(),sizeof(set),&set));
        decode::Workspace work;
        for(int s=0;s<samples;++s) for(auto& f:frames) {
            sync.arrive_and_wait();
            for(;;) {
                int j=cursor.fetch_add(1,std::memory_order_relaxed);
                if(j>=length) break;
                const auto& job=jobs[j];
                auto record=Layout::expert(file,f.layer,job.expert);
                if(job.count==4) serve<4>(record,signs,f,job,work);
                else if(job.count==2) serve<2>(record,signs,f,job,work);
                else decode::expert<1>(record,f.layer,signs,
                    std::span(f.x).subspan(job.slot[0]/8*width,width),
                    std::span(f.actual).subspan(job.slot[0]*width,width),work);
            }
            sync.arrive_and_wait();
        }
    });
    for(int s=0;s<samples;++s) {
        int mode=((s&4)?3-(s&3):s&3)^(reverse?3:0);
        for(auto& f:frames) std::fill(f.actual.begin(),f.actual.end(),-12345.f);
        int count=0;
        auto begin=std::chrono::steady_clock::now();
        for(auto& f:frames) {
            length=policy?dispatch(f,mode,jobs,workers):schedule(f,mode,jobs);
            count+=length;
            cursor.store(0,std::memory_order_relaxed);
            sync.arrive_and_wait();
            sync.arrive_and_wait();
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        for(auto& f:frames) require(!std::memcmp(f.actual.data(),f.expected.data(),f.actual.size()*sizeof(float)));
        if(s>=4) std::printf("pool %d %d %.5f\n",mode,count,ms);
    }
    for(auto& t:pool) t.join();
}

int main(int argc,char** argv) {
    require(argc==3 || argc==4 || (argc==5 && std::string(argv[4])=="policy"));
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
    if(argc>=4) {
        replay(file,signs,argv[3],std::atoi(argv[2]),argc==5);
        require(!munmap(base,Layout::total_bytes));
        std::puts("PASS");
        return 0;
    }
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
