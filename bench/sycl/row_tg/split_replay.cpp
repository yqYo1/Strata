// Serial TG host service. Use only the CPU assignments of the recorded windows.
#include "engine_host.hpp"
#include "split_projection.hpp"
#include <filesystem>
#include <unistd.h>
#include <utility>
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/core/window_jobs.hpp"
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <sched.h>
#include <sys/resource.h>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;
namespace decode = strata::sycl_backend::qwen4_row::decode;

namespace row_engine {
void set_tg_split(unsigned);
}

namespace {
void require(bool ok,const char* msg) {
    if(!ok) throw std::runtime_error(msg);
}

struct Timer {
    timespec time{};
    rusage r{};
    Timer() {
        require(!getrusage(RUSAGE_SELF,&r) && !clock_gettime(CLOCK_MONOTONIC_RAW,&time),"counters");
    }
    static long us(timeval t) { return 1000000L*t.tv_sec+t.tv_usec; }
    long ns(const Timer& a) const {
        return (time.tv_sec-a.time.tv_sec)*1000000000L+time.tv_nsec-a.time.tv_nsec;
    }
    void report(const Timer& a) const {
        std::printf(" %ld %ld %ld %ld %ld %ld %ld\n",ns(a),us(r.ru_utime)-us(a.r.ru_utime),
                    us(r.ru_stime)-us(a.r.ru_stime),r.ru_nvcsw-a.r.ru_nvcsw,
                    r.ru_nivcsw-a.r.ru_nivcsw,r.ru_minflt-a.r.ru_minflt,r.ru_majflt-a.r.ru_majflt);
    }
};

namespace row = strata::sycl_backend::qwen4_row;

// Exercise saturated byte inputs, both alternating signs, nonzero origins,
// all gain fields, and two column widths at nonuniform partition boundaries.
template<int M>
static int edges() {
    int checks=0;
    const float step[]={0x1p-12f,0x1.8p-13f};
    std::array<int8_t,2*2048> a{};
    for (bool six:{false,true}) {
        const int k=six ? 512 : 2048;
        const int n=six ? 352 : 96;
        const int blocks=n*k/32;
        std::vector<uint32_t> lo(4*blocks,0xffffffffu),hi(2*blocks,0x55555555u);
        std::vector<uint8_t> tags(blocks);
        std::vector<uint16_t> unit(n,0x3c00);
        for(int j=0;j<blocks;++j) tags[j]=uint8_t(29*j+252);
        const row::Projection p{lo.data(),six ? hi.data() : nullptr,tags.data(),unit.data(),k,n,six?6:4};
        for (int mode:{0,1,2,3,4}) {
            for (int m=0;m<M;++m) for (int j=0;j<k;++j) {
                const bool inv=mode>=2 && (j&1);
                a[m*k+j]=mode==4 ? int8_t(0) : ((mode^int(inv)^m)&1 ? 127 : -128);
            }
            decode::Workspace ref, opt;
            std::array<float,2*2048+16> y,z;
            std::memset(y.data(),255,sizeof(y));
            decode::project_rows<M>(p,ref,y.data(),a.data(),step);
            for(int variant=1;variant<=(six?3:1);++variant) {
                std::memset(z.data(),255,sizeof(z));
                std::memset(opt.dot,165,sizeof(opt.dot));
                if(!six) decode::split_trial::gate<M>(p,opt,z.data(),a.data(),step);
                else if(variant==1) decode::split_trial::down<M,1>(p,opt,z.data(),a.data(),step);
                else if(variant==2) decode::split_trial::down<M,2>(p,opt,z.data(),a.data(),step);
                else decode::split_trial::down<M,3>(p,opt,z.data(),a.data(),step);
                require(!std::memcmp(y.data(),z.data(),sizeof(y)) &&
                        !std::memcmp(ref.dot,opt.dot,4*n*M),"edge output");
                for(int m=0;m<M;++m) for(int r=0;r<n;++r) {
                    int64_t expected=0;
                    for (int t=0;t<k/32;++t) {
                        const int tag=tags[((r/16)*(k/32)+t)*16+r%16];
                        const int b=(tag&7)<4 ? (tag&7) : (tag&7)-8;
                        const int w=(tag>>3)*(six ? 63-4*b : 15-b);
                        for(int j=0;j<32;++j) expected+=w*a[k*m+t*32+j];
                    }
                    require(opt.dot[m*n+r]==expected && std::isfinite(z[m*n+r]),"scalar sum");
                }
                for(int i=M*n;i<M*n+16;++i)
                    require(std::bit_cast<uint32_t>(opt.dot[i])==0xa5a5a5a5u &&
                            std::bit_cast<uint32_t>(z[i])==0xffffffffu,"edge padding");
                ++checks;
            }
        }
    }
    return checks;
}

static std::array<int,6> thread_ids() {
    std::array<int,6> tid{};
    for(const auto& file:std::filesystem::directory_iterator("/proc/self/task")) {
        const int id=std::stoi(file.path().filename().string());
        std::string name;
        std::ifstream names(file.path()/"comm");
        std::getline(names,name);
        if (id!=getpid() && !name.starts_with("strata-pool-")) continue;
        cpu_set_t affinity;
        CPU_ZERO(&affinity);
        require(!sched_getaffinity(id,sizeof(affinity),&affinity) && CPU_COUNT(&affinity)==1,"mask");
        for(int c=0;c<6;++c) if (CPU_ISSET(c,&affinity)) {
            require(!tid[c] && (c==0)==(id==getpid()),"duplicate affinity");
            tid[c]=id;
        }
    }
    for(int id:tid) require(id>0,"missing core");
    return tid;
}

static auto thread_times(const std::array<int,6>& tids) {
    std::array<long,6> times{};
    for(int c=0;c<6;++c) {
        std::ifstream is("/proc/self/task/"+std::to_string(tids[c])+"/schedstat");
        require(bool(is>>times[c]) && times[c]>=0,"thread time");
    }
    return times;
}

struct Step {
    int layer=0, width=0, entries=0, jobs=0;
    int32_t ids[64]{}, kind[64]{};
    std::vector<float> raw;

    void load(std::ifstream& routes,int l,int t,uint32_t& seed) {
        uint16_t row[64];
        require(bool(routes.read(reinterpret_cast<char*>(row),16*t)),"short routes");
        layer=l;
        width=t;
        int seen[256]={};
        for(int i=0;i<8*t;++i) {
            const int e=row[i]&255;
            ids[i]=e;
            kind[i]=row[i]<256 ? -1 : 0;
            int sign=kind[i]==0 ? 1 : -1;
            require(row[i]<512 && seen[e]*sign>=0,"placement");
            if(kind[i]<0) {
                jobs+=seen[e]==0;
                ++entries;
            }
            seen[e]=sign;
            for(int j=i-i%8;j<i;++j) require(ids[j]!=e,"duplicate expert");
        }
        raw.resize(t*2048);
        for(auto& x:raw) {
            seed=1664525u*seed+1013904223u;
            x=float(int(seed>>8)-8388608)*0x1p-23f;
        }
    }
};

struct Output {
    alignas(64) float values[66][2048];

    void compare(const Output& rhs,const Step& s) const {
        for(int i=-1;i<=64;++i) {
            const bool used=i>=0 && i<8*s.width && s.kind[i]<0;
            const auto* a=values[i+1];
            const auto* b=rhs.values[i+1];
            if(used) {
                require(!std::memcmp(a,b,8192),"mismatch");
                for(int k=0;k<2048;++k) require(std::isfinite(a[k]),"unwritten row");
            } else {
                for(int k=0;k<2048;++k)
                    require(std::bit_cast<uint32_t>(a[k])==0xffffffffu &&
                            std::bit_cast<uint32_t>(b[k])==0xfefefefeu,"sentinel");
            }
        }
    }
};

struct Worker {
    const cpu::ExpertLayout& layout;
    const uint8_t* bank;
    cpu::ExpertPool& pool;
    std::vector<int16_t> map=std::vector<int16_t>(256,-1);
    std::vector<cpu::ExpertJobMulti> jobs=std::vector<cpu::ExpertJobMulti>(64);

    void one(const Step& s,Output& y) {
        constexpr size_t pitch=2048;
        alignas(64) float copy[8*pitch];
        std::memcpy(copy,s.raw.data(),s.width*pitch*4);
        int count=0;
        core::WindowJobs plan(map,jobs,count);
        auto wf=core::build_window_jobs(plan,s.ids,s.width,8,256,s.kind,[](auto){},[](auto){},
            [&](int64_t e){return bank+layout.offset[s.layer]+e*layout.bytes[s.layer];},
            [&](auto& j,int64_t t,int64_t i) {
                j.nact[j.nt]=copy+t*pitch;
                j.out[j.nt]=y.values[1+i];
                ++j.nt;
            });
        require(wf.status==core::WindowStatus::Ok && count==s.jobs,"window jobs");
        if(count) {
            require(row_engine::serve(pool,s.layer,jobs.data(),count),"expert service");
        }
    }

    void replay(std::ifstream& file,int task,int turn,bool reverse) {
        uint32_t fields[3];
        require(bool(file.read(reinterpret_cast<char*>(fields),12)) && fields[0]==task &&
                fields[1]==turn && fields[2]>0 && fields[2]<=1200,"job header");
        const int n=fields[2];
        auto ref=std::make_unique<Output>(), out=std::make_unique<Output>();
        uint32_t seed=12345+100*task+10*turn;
        std::array<std::vector<Step>,4> groups;
        int total=0;
        for(int w=0;w<n;++w) {
            int t=file.get();
            require(t>=1 && t<=8,"width");
            for(int l=0;l<40;++l) {
                Step s;
                s.load(file,l,t,seed);
                if(s.jobs<1 || s.jobs>3) continue;
                groups[s.jobs].emplace_back(std::move(s));
                ++total;
            }
        }
        require(total>0,"no split cases");
        for(int i=0;i<3;++i) {
            const int count=reverse ? 3-i : 1+i;
            auto& steps=groups[count];
            int entries=0, six=0, repeats=0;
            for(const auto& s:steps) {
                entries+=s.entries;
                six+=s.layer>=5;
                repeats+=s.entries>count;
                std::memset(ref.get(),255,sizeof(Output));
                row_engine::set_tg_split(0);
                one(s,*ref);
                for(int arm=1;arm<=7;++arm) {
                    std::memset(out.get(),254,sizeof(Output));
                    row_engine::set_tg_split(arm);
                    one(s,*out);
                    ref->compare(*out,s);
                }
            }
            const auto ids=thread_ids();
            require(six>0 && repeats>0 && steps.size()>=128,"coverage");
            std::printf("group %d %d %d %zu %d %d %d\n",task,turn,count,steps.size(),entries,six,repeats);
            std::fflush(stdout);
            constexpr int seq[]={0,1,7,2,6,3,5,4};
            for (int r=0;r<8;++r) for (int c=0;c<8;++c) {
                int arm=(r+seq[reverse ? 7-c : c])%8;
                row_engine::set_tg_split(arm);
                const auto before=thread_times(ids);
                Timer start;
                for(const auto& s:steps) one(s,*out);
                Timer stop;
                const auto after=thread_times(ids);
                std::printf("host %d %d %d",r,c,arm);
                for(int j=0;j<6;++j) std::printf(" %ld",after[j]-before[j]);
                stop.report(start);
                std::fflush(stdout);
            }
            require(thread_ids()==ids,"thread placement changed");
            row_engine::set_tg_split(0);
        }
    }
};

void run(const char* file,bool reverse) {
    require(row_engine::active() && std::fegetround()==FE_TONEAREST &&
            _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST,"rounding");
    cpu::ExpertLayout lay{};
    lay.native=true;
    lay.n_layers=40;
    lay.n_expert=256;
    lay.fmt.resize(40);
    lay.offset.resize(40);
    lay.bytes.resize(40);
    for(auto& f:lay.fmt) {
        f.n_embd=2048;
        f.n_ff=512;
    }
    row_engine::configure(lay);
    require(lay.total==19524485120LL && lay.max_blob==1939456,"row geometry");
    for(int l=0;l<40;++l) {
        require(lay.bytes[l]==(l<5 ? 1677312 : 1939456) &&
                lay.offset[l]+256*lay.bytes[l]==(l==39 ? lay.total : lay.offset[l+1]),"stride");
    }
    std::unique_ptr<uint8_t,decltype(&std::free)> bank(
        static_cast<uint8_t*>(std::aligned_alloc(256,lay.total)),std::free);
    std::ifstream data(row_engine::root()+"/experts.bin",std::ios::binary);
    require(bank && data.read(reinterpret_cast<char*>(bank.get()),lay.total) && data.peek()==EOF,"bank");
    std::ifstream f(file,std::ios::binary);
    char magic[4];
    require(f.read(magic,4) && !std::memcmp(magic,"TGJ1",4),"routes");
    cpu::ExpertPool pool(0,true,true,cpu::PoolAffinity::All);
    auto cores=pool.worker_cores();
    (void)cpu::pin_current_thread(0);
    require(pool.host_works() && pool.workers()==5 && cores.size()>=5 && sched_getcpu()==0,"host placement");
    std::printf("placement %s\n",pool.placement_line().c_str());
    std::sort(cores.begin(),cores.begin()+5);
    for(int i=0;i<5;++i) require(cores[i]==i+1,"worker placement");
    Worker worker{lay,bank.get(),pool};
    require(edges<1>()==20 && edges<2>()==20,"edge count");
    std::puts("integer 40");
    Timer origin;
    for(int i=0;i<8192;++i) Timer{};
    std::printf("timer 8192 %ld\n",Timer{}.ns(origin));
    for(int task:{0,1}) for(int turn:{0,1}) worker.replay(f,task,turn,reverse);
    require(f.peek()==EOF,"trailing routes");
}
}

int main(int argc,char** argv) {
    try {
        require(argc==3 && (!std::strcmp(argv[2],"0") || !std::strcmp(argv[2],"1")),"arguments");
        run(argv[1],*argv[2]=='1');
        std::puts("PASS");
    } catch(const std::exception& e) {
        std::fprintf(stderr,"TG host replay error %s\n",e.what());
        return 1;
    }
}
