// Zen 3. The host expert pool splits a six-bit Down projection by
// 16-column tiles or consumes a whole expert. Test both schedules.
#include "qwen4_row_decode.hpp"
#include "decode_down.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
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
constexpr int threads=6, count=192;
void check(bool ok, std::source_location loc=std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr,"failure at %d\n",int(loc.line()));
        std::exit(1);
    }
}
long long ns(clockid_t clock) {
    timespec now;
    check(!clock_gettime(clock,&now));
    return 1000000000LL*now.tv_sec+now.tv_nsec;
}
struct Dataset {
    std::span<const uint8_t> data;
    Projection p[count];
    explicit Dataset(const char* path) {
        int fd=open(path,O_RDONLY);
        check(fd>=0 && lseek(fd,0,SEEK_END)==off_t(MixedLayout::total_bytes));
        auto* base=mmap(nullptr,MixedLayout::total_bytes,PROT_READ,MAP_PRIVATE,fd,0);
        check(base!=MAP_FAILED && close(fd)==0);
        data={static_cast<const uint8_t*>(base),MixedLayout::total_bytes};
        for (int i=0;i<count;++i) {
            int l=5+(i*13)%35;
            p[i]=MixedLayout::projection(MixedLayout::expert(data,l,(i*61+25)%256),l,2);
            check(p[i].high && p[i].bits==6 && p[i].k==512 && p[i].n==2048);
        }
    }
    ~Dataset() { munmap(const_cast<uint8_t*>(data.data()),data.size()); }
};

Projection slice(Projection p, int i, int parts) {
    const int begin=128*i/parts, end=128*(i+1)/parts;
    p.low+=begin*16*64;
    p.high+=begin*16*32;
    p.tags+=begin*16*16;
    p.unit+=begin*16;
    p.n=16*(end-begin);
    return p;
}

struct alignas(64) Trial {
    Workspace work;
    alignas(64) float y[2*2048+16];
    int8_t x[2*512];
    float step[2]={0x1.25p-21f,0x1.6p-18f};
    explicit Trial(int seed) {
        std::mt19937 gen(seed);
        for(int8_t& a:x) a=int(gen()&255)-128;
    }
};

template<int m,int arm>
[[gnu::noinline]] void run(const Projection& p,Trial& t) {
    if constexpr(arm==0) project_rows<m>(p,t.work,t.y,t.x,t.step);
    else down_trial::decode_down<m,arm>(p,t.work,t.y,t.x,t.step);
}
template<int m> constexpr auto functions=std::array{run<m,0>,run<m,1>,run<m,2>,run<m,3>};

// Direct scalar address calculation, no activation shuffle or SIMD.
template<int m> void parity(Projection p,int pattern) {
    Trial t(563+pattern);
    for(int j=0;j<512*m && pattern;++j) {
        bool negative=pattern==1 || (pattern==3 && (j&1)) || (pattern==4 && !(j&1))
                      || (pattern==5 && j>=512) || (pattern==6 && j<512);
        t.x[j]=negative?-128:127;
    }
    int32_t ref[2*2048];
    float expect[2*2048];
    for (int row=0;row<m;++row) for(int r=0;r<p.n;++r) {
        int64_t exact=0;
        for(int j=0;j<512;++j) {
            const int base=512*(r/16);
            const int lo=(p.low[16*((base+j)/8)+r%16]>>(4*(j%8)))&15;
            const int hi=((p.high[16*((base+j)/16)+r%16]>>(2*(j%16)))&3)^2;
            int tag=p.tags[16*((base+j)/32)+r%16];
            int bias=(tag&7)-8*bool(tag&4), gain=tag/8;
            exact+=gain*(2*(lo+16*hi)-63-4*bias)*int(t.x[row*512+j]);
        }
        check(exact>=INT32_MIN && exact<=INT32_MAX);
        ref[row*p.n+r]=int32_t(exact);
        expect[row*p.n+r]=float(exact)*float(std::bit_cast<_Float16>(p.unit[r]))*t.step[row];
    }
    for (int arm=0;arm<4;++arm) {
        std::memset(t.work.dot,0x80,sizeof(t.work.dot));
        std::memset(t.y,0xff,sizeof(t.y));
        functions<m>[arm](p,t);
        for (int j=0;j<m*p.n;++j) {
            if (ref[j]!=t.work.dot[j] || !std::isfinite(t.y[j]) ||
                std::memcmp(expect+j,t.y+j,sizeof(float))) {
                std::fprintf(stderr,"arm %d rows %d cols %d edge %d j %d dot %d expected %d\n",
                             arm,m,p.n,pattern,j,t.work.dot[j],ref[j]);
                check(false);
            }
        }
        for (size_t j=m*p.n;j<std::size(t.work.dot);++j) check(uint32_t(t.work.dot[j])==0x80808080u);
        for (size_t j=m*p.n;j<std::size(t.y);++j) check(std::bit_cast<uint32_t>(t.y[j])==0xffffffffu);
    }
}

struct alignas(64) Sample {
    long long start, stop, cpu, run, delay;
    float sink;
};

struct Sched {
    int fd=open("/proc/thread-self/schedstat",O_RDONLY|O_CLOEXEC);
    std::array<long long,2> read_pair() {
        char buf[128]{};
        check(fd>=0 && pread(fd,buf,sizeof(buf)-1,0)>0);
        std::array<long long,2> v{};
        check(std::sscanf(buf,"%lld %lld",&v[0],&v[1])==2);
        return v;
    }
    ~Sched(){ close(fd); }
};
void pin(int id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(id,&set);
    check(!pthread_setaffinity_np(pthread_self(),sizeof(set),&set));
}
// A barrier is outside each phase. Distinguish host overhead and thread
// imbalance from run-queue delay. There is no spin interval in this fixture.
template<int m> void time_shape(const Dataset& data,int mode,int passes) {
    std::barrier barrier(threads+1);
    std::array<Sample,threads> samples;
    std::vector<std::thread> workers;
    // Time the full synchronization and observation path without a
    // projection. Discard the first two rendezvous and warm up all arms
    // once before the Latin square. Keep controls out of the work samples.
    constexpr size_t empty=34, start_work=empty+4;
    std::vector<int> order(empty,-1);
    for (int arm=0;arm<4;++arm) order.push_back(arm);
    for (int i=0;i<4;++i) for(int j=0;j<4;++j) order.push_back((i+j)%4);
    for (int i=15;i>=0;--i) order.push_back(order[start_work+i]);
    for (int tid=0;tid<threads;++tid) workers.emplace_back([&,tid] {
        pin(tid);
        Sched sched;
        Trial trial(570+tid);
        for (int arm:order) {
            auto fn=functions<m>[arm<0?0:arm];
            const int loops=arm<0?0:passes;
            Sample& s=samples[tid];
            float sum=0;
            barrier.arrive_and_wait();
            auto [start_run,start_delay]=sched.read_pair();
            auto cpu=ns(CLOCK_THREAD_CPUTIME_ID);
            s.start=ns(CLOCK_MONOTONIC);
            for (int pass=0;pass<loops;++pass) for(int j=tid;j<count;j+=threads) {
                Projection p=mode==0?slice(data.p[0],tid,threads):data.p[mode==1?tid:j];
                fn(p,trial);
                for (int i=0;i<m;++i) sum+=trial.y[i*p.n+(j+pass)%p.n];
            }
            s.stop=ns(CLOCK_MONOTONIC);
            s.cpu=ns(CLOCK_THREAD_CPUTIME_ID)-cpu;
            auto [stop_run,stop_delay]=sched.read_pair();
            s.run=stop_run-start_run;
            s.delay=stop_delay-start_delay;
            s.sink=sum;
            barrier.arrive_and_wait();
        }
    });
    // Preserve deterministic M and arm counts. Host CPU includes both
    // barriers, the per-thread clocks include the work loop alone.
    std::array<long long,empty-2> overhead;
    for (size_t i=0;i<order.size();i++) {
        const auto before=ns(CLOCK_PROCESS_CPUTIME_ID);
        const auto start=ns(CLOCK_MONOTONIC);
        barrier.arrive_and_wait();
        barrier.arrive_and_wait();
        const auto end=ns(CLOCK_MONOTONIC);
        const auto cpu=ns(CLOCK_PROCESS_CPUTIME_ID)-before;
        if (i>=2 && i<empty) overhead[i-2]=end-start;
        if (i<start_work) continue;
        if (i==start_work) {
            std::printf("empty %d %d %d",m,mode,passes);
            for (auto d:overhead) std::printf(" %lld",d);
            std::puts("");
        }
        std::printf("down %d %d %d %zu %d %lld %lld",m,mode,passes,i-start_work,order[i],end-start,cpu);
        for (auto& s:samples) {
            check(std::isfinite(s.sink) && start<=s.start && s.start<s.stop && s.stop<=end);
            std::printf(" %lld %lld %lld %lld %lld",s.start-start,s.stop-start,s.cpu,s.run,s.delay);
        }
        std::puts("");
    }
    for (auto& t:workers) t.join();
}
}
int main(int argc,char** argv) {
    check(argc==2);
    Dataset data(argv[1]);
    for (int i=0;i<count;i++) {
        auto p=data.p[i];
        parity<1>(p,0);
        parity<2>(p,0);
        if (i<35) for (int parts:{2,3,6}) for(int j=0;j<parts;j++) {
            auto sub=slice(p,j,parts);
            parity<1>(sub,0);
            parity<2>(sub,0);
        }
    }
    // All 63 with A8=-128 is the strongest test for signed pair sums.
    alignas(64) uint32_t lo[16*512/8], hi[16*512/16];
    alignas(64) uint8_t tag[16*512/32];
    alignas(64) uint16_t unit[16];
    std::fill_n(unit,16,0x3c00);
    for(int code:{0,15,16,31,32,47,48,63}) {
        std::fill_n(lo,std::size(lo),0x11111111u*(code&15));
        std::fill_n(hi,std::size(hi),0x55555555u*((code>>4)^2));
        for (size_t i=0;i<std::size(tag);++i) tag[i]=uint8_t(i);
        Projection p{lo,hi,tag,unit,512,16,6};
        for(int edge=0;edge<=6;++edge) {
            parity<1>(p,edge);
            parity<2>(p,edge);
        }
    }
    std::puts("verified 192 385 56");
    pin(6);
    for(int mode:{0,1,2}) {
        int passes=mode==0?96:16;
        time_shape<1>(data,mode,passes);
        time_shape<2>(data,mode,passes);
    }
    // Reverse the row order and amortize fixed overhead over longer streams.
    time_shape<2>(data,2,48);
    time_shape<1>(data,2,48);
    std::puts("complete");
}
