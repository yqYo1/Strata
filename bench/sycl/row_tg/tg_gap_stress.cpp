// Exercise the actual G25 range scheduler without an engine or a GPU.
#include "tg_gap.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <sched.h>

namespace cpu = strata::kernels::cpu;
namespace tg = cpu::tg_gap;

namespace {
void require(bool test) {
    if(!test) throw std::runtime_error("TG gap stress");
}

struct Targets {
    std::array<std::atomic<unsigned>,64> visit{};
    std::atomic<bool> invalid{false};
    int n=0;

    static void mark(void* data,int i) noexcept {
        auto& b=*static_cast<Targets*>(data);
        if(i<0 || i>=b.n) b.invalid.store(true);
        else b.visit[i].fetch_add(1);
    }

    void check(cpu::ExpertPool& pool,int count) {
        n=count;
        for(auto& v:visit) v.store(0);
        pool.run_range(n,mark,this);
        require(!invalid.load());
        for(int i=0;i<64;++i) require(visit[i].load()==unsigned(i<n));
    }
};

void trial(int pass) {
    cpu::ExpertPool pool(0,true,true,cpu::PoolAffinity::All);
    (void)cpu::pin_current_thread(0);
    require(pool.workers()==5 && pool.host_works() && sched_getcpu()==0);
    Targets target;
    tg::Record ok;
    for(int i=0;i<2048;++i) {
        target.check(pool,2+i%63);
        {
            tg::Interval gap(ok,pool,1);
            if(i%64==0) std::this_thread::sleep_for(std::chrono::milliseconds(4));
            if(i%16==0) std::this_thread::yield();
            if((i&1)==pass) { gap.wake(); gap.wake(); }
        }
        target.check(pool,i%8+1);
    }
    // Leaving a window early must be equivalent to an explicit wake.
    try {
        tg::Interval gap(ok,pool,1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        throw pass;
    } catch(int id) { require(id==pass); }
    target.check(pool,64);
    require(ok.rounds==2049 && ok.gaps==2049 && !ok.lost);
    for(auto n:ok.worker) require(n>0 && n<=ok.gaps);
    // Force a publication in a window that promised not to submit work.
    // All claimed rows must finish, and its owner must see a failed gap.
    tg::Record fault;
    {
        tg::Interval gap(fault,pool,1);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        target.check(pool,64);
    }
    require(fault.gaps==1 && fault.lost==1);
    target.check(pool,6);
    // The regular long-idle path must still work afterwards.
    std::this_thread::sleep_for(std::chrono::milliseconds(45));
    target.check(pool,17);
    std::printf("stress %d %u %u %u %u %u %u %u %u\n",pass,ok.gaps,ok.arrived,
                ok.worker[0],ok.worker[1],ok.worker[2],ok.worker[3],ok.worker[4],fault.lost);
}
}

int main() {
    try {
        trial(0);
        trial(1);
        std::puts("TG gap stress PASS");
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n", e.what());
        return 1;
    }
}
