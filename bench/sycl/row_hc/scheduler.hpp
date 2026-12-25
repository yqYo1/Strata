#pragma once
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <unistd.h>

namespace row_hc::decode {
class Scheduler {
    struct Usage { long long run, delay, slices; int tid; };
    std::map<std::string,Usage> before;
    long long busy_before = 0;
    const bool enabled=std::getenv("STRATA_ROW_HC_INTERVAL")!=nullptr;
public:
    void snapshot(bool last) {
        if (!enabled) return;
        const auto start=std::chrono::steady_clock::now();
        long long user,nice,system,idle,iowait,irq,softirq,steal;
        std::string label;
        if (!(std::ifstream("/proc/stat")>>label>>user>>nice>>system>>idle>>iowait>>irq>>softirq>>steal)
            || label!="cpu") throw std::runtime_error("HC host counters");
        const auto busy=user+nice+system+irq+softirq;
        if (!last) busy_before=busy;
        else std::fprintf(stderr,"ROWHCBUSY %lld %ld\n",busy-busy_before,sysconf(_SC_CLK_TCK));
        std::map<std::string,Usage> current;
        for (const auto& item: std::filesystem::directory_iterator("/proc/self/task")) {
            auto path=item.path();
            const int tid=std::stoi(path.filename().string());
            std::string name;
            if (tid==getpid()) name="request";
            else {
                std::ifstream(path/"comm") >> name;
                if (name.rfind("strata-pool-",0)!=0) continue;
            }
            Usage u{};
            u.tid=tid;
            if (!(std::ifstream(path/"schedstat")>>u.run>>u.delay>>u.slices) ||
                !current.emplace(name,u).second) throw std::runtime_error("HC schedstat");
        }
        if (current.size()!=6) throw std::runtime_error("HC thread count");
        if (!last) before=current;
        else for (const auto& [name,u]:current) {
            auto a=before.at(name);
            if (a.tid!=u.tid || u.run<a.run || u.delay<a.delay || u.slices<a.slices)
                throw std::runtime_error("HC scheduler delta");
            std::fprintf(stderr,"ROWHCSCHED %s %lld %lld %lld\n",name.c_str(),
                         u.run-a.run,u.delay-a.delay,u.slices-a.slices);
        }
        auto dt=std::chrono::steady_clock::now()-start;
        std::fprintf(stderr,"ROWHCOST %lld\n",(long long)std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count());
    }
};
}
