// Serial TG host service. Use only the CPU assignments of the recorded windows.
#include "engine_host.hpp"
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

namespace row_engine::tg_a8 {
bool serve(cpu::ExpertPool&,int,cpu::ExpertJobMulti*,int);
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

struct Step {
    int layer=0, width=0, entries=0, jobs=0;
    int32_t ids[64], kind[64];
    std::vector<float> raw, wire;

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
        wire.resize(t*514);
        for(auto& x:raw) {
            seed=1664525u*seed+1013904223u;
            x=float(int(seed>>8)-8388608)*0x1p-23f;
        }
        alignas(64) float tmp[2048];
        for(int i=0;i<t;++i) {
            auto* p=wire.data()+514*i;
            decode::decode_prepare(2048,raw.data()+2048*i,row_engine::signs()+l*2560,
                float(1./std::sqrt(2048.)),tmp,reinterpret_cast<int8_t*>(p),p+512);
            p[513]=0;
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

    template<bool compact>
    void one(const Step& s,Output& y) {
        constexpr size_t pitch=compact ? 514 : 2048;
        alignas(64) float copy[8*pitch];
        std::memcpy(copy,(compact ? s.wire : s.raw).data(),s.width*pitch*4);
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
            auto service=compact ? row_engine::tg_a8::serve : row_engine::serve;
            require(service(pool,s.layer,jobs.data(),count),"expert service");
        }
    }

    void replay(std::ifstream& file,int task,int turn,int width,bool reverse) {
        uint32_t fields[4];
        require(bool(file.read(reinterpret_cast<char*>(fields),16)) && fields[0]==task &&
                fields[1]==turn && fields[2]==width && fields[3]>0 && fields[3]<=1200,"group header");
        const int n=fields[3];
        std::vector<Step> steps(n*40);
        int empty=0,split=0,entries=0,njobs=0;
        uint32_t seed=12345+100*task+10*turn+width;
        auto ref=std::make_unique<Output>(), out=std::make_unique<Output>();
        for(int i=0;i<n*40;++i) {
            auto& s=steps[i];
            s.load(file,i%40,width,seed);
            empty+=!s.jobs;
            split+=s.jobs && s.jobs<=3;
            entries+=s.entries;
            njobs+=s.jobs;
            std::memset(ref.get(),0xff,sizeof(Output));
            std::memset(out.get(),0xfe,sizeof(Output));
            one<false>(s,*ref);
            one<true>(s,*out);
            ref->compare(*out,s);
        }
        std::printf("group %d %d %d %d %d %d %d %d\n",task,turn,width,n,empty,split,njobs,entries);
        const int reps=(16+n-1)/n;
        int run=0;
        for(int k:{0,1,0,1,1,0,1,0,0,1}) {
            int arm=k^int(reverse);
            Timer start;
            for(int j=0;j<reps;++j) {
                if(arm) for(const auto& s:steps) one<true>(s,*out);
                else for(const auto& s:steps) one<false>(s,*out);
            }
            Timer stop;
            std::printf("host %d %d %d",run++-2,arm,n*reps);
            stop.report(start);
            std::fflush(stdout);
        }
    }
};

void reject_bad_input(Worker& worker) {
    auto out=std::make_unique<Output>();
    alignas(64) float wire[514]={};
    cpu::ExpertJobMulti jobs[4]{};
    for(int i=0;i<4;++i) {
        jobs[i].blob=worker.bank+i*worker.layout.bytes[0];
        jobs[i].nt=1;
        jobs[i].nact[0]=wire;
        jobs[i].out[0]=out->values[i+1];
    }
    for(int count:{1,4}) {
        for(int fault:{0,1,2,3}) {
            wire[512]=fault==2 ? -1.f : (fault==3 ? std::numeric_limits<float>::infinity() : 0.f);
            wire[513]=std::bit_cast<float>(uint32_t(fault==1));
            bool ok=row_engine::tg_a8::serve(worker.pool,0,jobs,count);
            require(ok==(fault==0),"TG status");
            if(ok) {
                for(int i=0;i<count;++i) for(float x:out->values[i+1]) require(x==0.f,"zero result");
            }
        }
    }
}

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
    require(f.read(magic,4) && !std::memcmp(magic,"A8R1",4),"routes");
    cpu::ExpertPool pool(0,true,true,cpu::PoolAffinity::All);
    auto cores=pool.worker_cores();
    (void)cpu::pin_current_thread(0);
    require(pool.host_works() && pool.workers()==5 && cores.size()>=5 && sched_getcpu()==0,"host placement");
    std::printf("placement %s\n",pool.placement_line().c_str());
    std::sort(cores.begin(),cores.begin()+5);
    for(int i=0;i<5;++i) require(cores[i]==i+1,"worker placement");
    Worker worker{lay,bank.get(),pool};
    reject_bad_input(worker);
    std::puts("negative 2 6");
    Timer origin;
    for(int i=0;i<8192;++i) Timer{};
    std::printf("timer 8192 %ld\n",Timer{}.ns(origin));
    for(int task:{0,1}) for(int turn:{0,1}) for(int width:{4,8})
        worker.replay(f,task,turn,width,reverse);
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
