// Decode-only projection screen. Templates are generated from the same owned
// CPU header, changing only the M6 high-bit unpack.
#include "qwen4_row_layout.hpp"
#include <atomic>
using namespace strata::sycl_backend::qwen4_row;
static std::span<const float> rotations;
struct Job {
    const uint8_t* blob;
    int nt;
    const float* nact[2];
    float* out[2];
};
struct Batch {
    int layer;
    Job* jobs;
    std::atomic<bool> failed{false};
};
#include "arm0.hpp"
#include "arm1.hpp"
#include "arm2.hpp"
#include "arm3.hpp"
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

// Maximal bytes make the narrow lanes approach their signed limits.
// 0xffff xor 0xaaaa gives high bits 01, so use 0x5555 to obtain 11.
static void limits() {
    uint32_t lo[64],hi[32];
    uint8_t tags[16];
    int8_t x[32];
    int32_t y[16];
    std::fill_n(lo,64,~0u);
    std::fill_n(hi,32,0x55555555u);
    for(int tag=0;tag<256;++tag)
    for(int a:{-128,-127,127}) for(int bits:{4,6}) {
        std::fill_n(tags,16,tag);
        std::fill_n(x,32,a);
        int mode=0;
        for(auto fn:{arm0::decode_packed,arm1::decode_packed,arm2::decode_packed,arm3::decode_packed}) {
            fn(bits,32,16,lo,hi,tags,x,y);
            const int expected=(tag>>3)*((1<<bits)-1-(((tag&7)^4)-4)*(bits==6?4:1))*32*a;
            for(int v:y) if(v!=expected) {
                std::fprintf(stderr,"limit mode %d tag %d a %d bits %d got %d expected %d\n",
                             mode,tag,a,bits,v,expected);
                require(false);
            }
            ++mode;
        }
    }
    std::fill_n(tags,16,248);
    for(int b=0;b<256;++b) {
        for(int j=0;j<32;++j) hi[j]=0x01010101u*unsigned(b)+0x23456789u*j;
        for(int j=0;j<64;++j) lo[j]=0x76543210u+0x13579bdfu*j;
        for(int i=0;i<32;++i) {
            std::fill_n(x,32,0);
            x[i]=-127;
            for(auto fn:{arm0::decode_packed,arm1::decode_packed,arm2::decode_packed,arm3::decode_packed}) {
                fn(6,32,16,lo,hi,tags,x,y);
                for(int j=0;j<16;++j) {
                    int low=(lo[i/8*16+j]>>(4*(i%8)))&15;
                    int high=((hi[i/16*16+j]>>(2*(i%16)))&3)^2;
                    require(y[j]==-127*31*(2*(low+16*high)-63));
                }
            }
        }
    }
}

template<int rows>
static void measure(Bytes file,Floats signs,int layer,Floats input,int count,bool reverse) {
    constexpr int stride=rows*2048, passes=3;
    std::vector<float> ref(jobs*stride),out(ref.size());
    Job entries[jobs];
    for(int i=0;i<jobs;++i) {
        auto blob=Layout::expert(file,layer,(53*i+97)%256);
        auto x=input.subspan(i*stride,stride);
        auto& j=entries[i];
        j.blob=blob.data();
        j.nt=rows;
        for(int r=0;r<rows;++r) {
            j.nact[r]=x.data()+2048*r;
            j.out[r]=out.data()+i*stride+2048*r;
        }
        arm0::Workspace w;
        arm0::Input<rows> input_ref;
        arm0::prepare(input_ref,layer,signs,x,w);
        arm0::prepared_expert(blob,layer,signs,input_ref,{ref.data()+i*stride,stride},w);
    }
    constexpr int workers=6;
    std::barrier phase(workers);
    Batch batch{layer,entries};
    split0::Columns c0{batch,6/count};
    split1::Columns c1{batch,6/count};
    split2::Columns c2{batch,6/count};
    split3::Columns c3{batch,6/count};
    auto run=[&](int mode,int id) {
        using Fn=void(*)(void*,int) noexcept;
        Fn gate[]={split0::column_worker<false>,split1::column_worker<false>,
                   split2::column_worker<false>,split3::column_worker<false>};
        Fn down[]={split0::column_worker<true>,split1::column_worker<true>,
                   split2::column_worker<true>,split3::column_worker<true>};
        void* group[]={&c0,&c1,&c2,&c3};
        for(int i=0;i<jobs;i+=count) {
            if(!id) batch.jobs=entries+i;
            phase.arrive_and_wait();
            gate[mode](group[mode],id);
            phase.arrive_and_wait();
            down[mode](group[mode],id);
            phase.arrive_and_wait();
        }
    };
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
            for(int p=0;p<passes;++p) run(mode,id);
            sync.arrive_and_wait();
        }
    });
    using Clock=std::chrono::steady_clock;
    std::printf("us %d %d %d",layer,rows,count);
    for(int s=0;s<20;++s) {
        std::fill(out.begin(),out.end(),-12345.f);
        auto start=Clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        require(!batch.failed.load());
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
    limits();
    std::filesystem::path root=argv[1];
    std::ifstream header(root/"native_experts.txt"),f(root/"row-signs.bin",std::ios::binary);
    std::vector<float> signs(Layout::sign_count),x(jobs*4096);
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
    rotations=signs;
    for(int l:{5,39}) for(int rows:{1,2}) for(int count:{1,2,3})
        (rows==1?measure<1>:measure<2>)(file,signs,l,x,count,argv[2][0]=='1');
    require(!munmap(p,Layout::total_bytes));
    std::puts("PASS");
}
