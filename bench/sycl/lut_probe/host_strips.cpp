// Unbound host decode. Exercise the real M=1,2 kernels and the same
// 16-column slice boundary used by the six-core expert pool.
#include "qwen4_row_decode.hpp"
#include <barrier>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <pthread.h>
#include <random>
#include <source_location>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace strata::sycl_backend::qwen4_row;
using namespace strata::sycl_backend::qwen4_row::decode;
namespace {
void require(bool ok,std::source_location loc=std::source_location::current()) {
    if(!ok) {
        std::fprintf(stderr,"host parity failure at %s:%u\n",loc.file_name(),loc.line());
        std::abort();
    }
}
void lane_check() {
    // Reproduce the failed packed addition on signed low lanes.
    const auto neg=_mm256_set1_epi16(-1),one=_mm256_set1_epi16(1);
    V previous=_mm256_madd_epi16(neg,one)+_mm256_madd_epi16(neg,one);
    V fixed=_mm256_add_epi32(_mm256_madd_epi16(neg,one),_mm256_madd_epi16(neg,one));
    std::printf("lanes %d %d %d %d\n",previous[0],previous[1],fixed[0],fixed[1]);
    std::fflush(stdout);
    for(int i=0;i<8;i++) require(fixed[i]==-4);
}
constexpr int samples=192;
struct Dataset {
    std::span<const uint8_t> file;
    std::array<Projection,samples> projection;
    Dataset(const char* path, bool lut) {
        int fd=open(path,O_RDONLY);
        const auto size=lut?MixedLayout::total_bytes:Layout::total_bytes;
        require(fd>=0 && lseek(fd,0,SEEK_END)==off_t(size));
        void* addr=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        require(addr!=MAP_FAILED && close(fd)==0);
        file={static_cast<const uint8_t*>(addr),size};
        for(int j=0;j<samples;j++) {
            int layer=16+j/12, role=(j/6)&1, id=(j*73+17)&255;
            projection[j]=lut ? MixedLayout::projection(MixedLayout::expert(file,layer,id),layer,role)
                              : Layout::projection(Layout::expert(file,layer,id),layer,role);
        }
    }
    ~Dataset() { munmap(const_cast<uint8_t*>(file.data()),file.size()); }
};
struct alignas(64) Trial {
    Workspace work;
    int8_t a[4*2048];
    float y[4*512+16],step[4]={0x1p-20f,0x1.9p-19f,0x1p-19f,0x1.4p-20f};
    explicit Trial(unsigned seed) {
        std::mt19937 rng(seed);
        for(auto& x:a) x=int(rng()&255)-128;
    }
};
template<int rows,int arm>
[[gnu::noinline]] void project_one(const Projection& p,Trial& t) {
    if constexpr(arm==4) project_rows<rows>(p,t.work,t.y,t.a,t.step);
    else compact_rows<rows,arm>(p,t.work,t.y,t.a,t.step);
}
template<int rows> constexpr auto functions=std::array{
    project_one<rows,0>,project_one<rows,1>,project_one<rows,2>,project_one<rows,3>,project_one<rows,4>
};

// Independent nibble indexing, including combinations that do not occur
// in a real model. Check the integer sum before any conversion to float.
template<int rows> void parity(Projection p,int edge) {
    Trial t(570+edge);
    if(edge) for(int j=0;j<rows*2048;j++) {
        bool negative=edge==1 || (edge==3 && (j&1)) || (edge==4 && (j/2048)%2);
        t.a[j]=negative?-128:127;
    }
    int32_t exact[4*512];
    float expected[4*512];
    constexpr int levels[]={-22,-16,-12,-9,-7,-5,-3,-1,1,3,5,7,9,12,16,22};
    for(int m=0;m<rows;++m) for(int r=0;r<p.n;++r) {
        int sum=0;
        for(int j=0;j<2048;++j) {
            const auto word=p.low[(r/16*256+j/8)*16+r%16];
            sum+=levels[word>>(4*(j%8))&15]*t.a[m*2048+j];
        }
        exact[m*p.n+r]=sum;
        expected[m*p.n+r]=(float(sum)*float(std::bit_cast<_Float16>(p.unit[r])))*t.step[m];
    }
    for(int arm=0;arm<(rows>2?2:4);++arm) {
        std::memset(t.work.dot,0x80,sizeof(t.work.dot));
        std::memset(t.y,0xff,sizeof(t.y));
        if constexpr(rows<=2) functions<rows>[arm](p,t);
        else if(!arm) project_one<rows,0>(p,t);
        else project_one<rows,1>(p,t);
        for(int j=0;j<rows*p.n;j++) if(exact[j]!=t.work.dot[j]) {
            std::fprintf(stderr,"dot M=%d arm=%d edge=%d cols=%d j=%d expected=%d got=%d\n",
                         rows,arm,edge,p.n,j,exact[j],t.work.dot[j]);
            require(false);
        }
        for(int j=0;j<rows*p.n;++j) require(std::isfinite(t.y[j]));
        require(!std::memcmp(expected,t.y,rows*p.n*sizeof(float)));
        for(size_t j=rows*p.n;j<std::size(t.work.dot);j++)
            require(uint32_t(t.work.dot[j])==0x80808080U);
        for(size_t j=rows*p.n;j<std::size(t.y);j++)
            require(std::bit_cast<uint32_t>(t.y[j])==0xffffffffU);
    }
}

// Same 16-output tile ranges as the pool. The scalar check uses the
// sliced base, whereas a full projection uses all 32 tiles.
Projection slice(Projection p,int first,int n) {
    require(n>0 && first>=0 && first+n<=p.n && !(n%16) && !(first%16));
    p.low+=first*256;
    p.unit+=first;
    if(p.tags) p.tags+=first*64;
    p.n=n;
    return p;
}

long long cpu_ns() {
    timespec t;
    require(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)==0);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}
template<int rows> void time_shape(const Dataset& lut,const Dataset& tagged,int cols,bool stream) {
    constexpr int threads=6;
    std::barrier sync(threads+1);
    std::vector<std::thread> workers;
    // Streaming passes address 192 distinct projections. Repeated jobs
    // use either six independent full projections or six warm 80-column
    // slices. The latter omits the extra columns of a ragged pool split.
    int passes=cols==512?6:32;
    std::array<float,threads> sinks{};
    std::vector<int> order{0,1,2,3,4};
    for(int i=0;i<5;i++) for(int j=0;j<5;j++) order.push_back((i+j)%5);
    for(int i=29;i>=5;--i) order.push_back(order[i]);
    for(int tid=0;tid<threads;++tid) workers.emplace_back([&,tid]{
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(tid,&set);
        require(!pthread_setaffinity_np(pthread_self(),sizeof(set),&set));
        Trial trial(570+tid);
        for(int arm:order) {
            auto fn=functions<rows>[arm];
            auto& data=arm==4?tagged:lut;
            float sum=0;
            sync.arrive_and_wait();
            for(int pass=0;pass<passes;pass++) for(int j=tid;j<samples;j+=threads) {
                Projection p=data.projection[stream?j:tid];
                if(cols!=512) p=slice(data.projection[0],16*(32*tid/6),cols);
                fn(p,trial);
                for(int m=0;m<rows;m++) sum+=trial.y[m*cols+(j+pass)%cols];
            }
            sinks[tid]=sum;
            sync.arrive_and_wait();
        }
    });
    for(size_t s=0;s<order.size();++s) {
        const auto cpu=cpu_ns();
        auto start=std::chrono::steady_clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        auto wall=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
        auto elapsed=cpu_ns()-cpu;
        for(float v:sinks) require(std::isfinite(v));
        if(s>=5) std::printf("host %d %d %d %d %zu %d %lld %lld\n",rows,cols,int(stream),order[s],s-5,
                             samples*passes,(long long)wall,elapsed);
    }
    for(auto& w:workers) w.join();
}
}
int main(int argc,char** argv) {
    require(argc==3);
    lane_check();
    Dataset lut(argv[1],true),tagged(argv[2],false);
    for(auto p:lut.projection) {
        parity<1>(p,0);
        parity<2>(p,0);
        for(int count:{2,3,6}) for(int s=0;s<count;s++) {
            int start=32*s/count, end=32*(s+1)/count;
            auto sub=slice(p,16*start,16*(end-start));
            parity<1>(sub,0);
            parity<2>(sub,0);
        }
    }
    alignas(64) std::array<uint32_t,2048*512/8> extreme;
    auto p=lut.projection[0];
    p.low=extreme.data();
    for(uint32_t v:{0U,0xffffffffU,0x76543210U,0xfedcba98U}) {
        extreme.fill(v);
        for(int edge:{1,2,3,4}) for(int cols:{16,80,96,160,176,256,512}) {
            auto sub=slice(p,512-cols,cols);
            parity<1>(sub,edge);
            parity<2>(sub,edge);
            parity<4>(sub,edge);
        }
    }
    std::puts("parity 192 11 112");
    std::fflush(stdout);
    for(int mode=0;mode<3;mode++) {
        time_shape<1>(lut,tagged,mode?512:80,mode==2);
        time_shape<2>(lut,tagged,mode?512:80,mode==2);
    }
    std::puts("complete");
}
