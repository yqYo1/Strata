#include <vector>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
// One in-order prefill queue. Host regions and queue intervals overlap.
namespace row_prefill_trial {
class QueueClock {
    using U = unsigned long long;
    struct Sample { U wall, cpu; };
    static U ns(clockid_t id) {
        timespec t{};
        if (clock_gettime(id, &t)) throw std::runtime_error("PP clock");
        return U(t.tv_sec)*1000000000 + t.tv_nsec;
    }
    static Sample now() { return {ns(CLOCK_MONOTONIC), ns(CLOCK_THREAD_CPUTIME_ID)}; }
    struct Cut { sycl::event e; unsigned phase; };
    std::vector<Cut> cuts;
    sycl::queue& q;
    Sample first{}, prev{};
    static constexpr int controls=32;
public:
    enum Host { submit, route_copy, route_wait, sort, upload, groups, drain, kinds };
    enum Device { dense, gdn, qsa_setup, index, attention, shared, routing, gap, transfer, moe, stages };
    U wall[kinds]{}, cpu[kinds]{}, calls[kinds]{};
    Host active=submit;
    const bool on=std::getenv("STRATA_ROW_PP_QUEUE_CLOCK")!=nullptr;
    explicit QueueClock(sycl::queue& queue):q(queue) {
        if (!on) return;
        if (!q.is_in_order() || !q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag))
            throw std::runtime_error("PP queue");
        cuts.reserve(4096);
        for (int i=0;i<=controls;++i) mark(dense);
        first=prev=now();
    }
    void mark(Device phase) {
        if (!on) return;
        if (cuts.size()>=4096) throw std::runtime_error("PP cuts");
        cuts.push_back({sycl::ext::oneapi::experimental::submit_profiling_tag(q),phase});
    }
    void host(Host next) {
        if (!on) return;
        auto s=now();
        if (s.cpu<prev.cpu || s.wall<prev.wall) throw std::runtime_error("PP host order");
        wall[active]+=s.wall-prev.wall;
        cpu[active]+=s.cpu-prev.cpu;
        ++calls[active];
        active=next;
        prev=s;
    }
    void finish(int rows) {
        if (!on) return;
        host(submit);
        U times[stages]{}, hits[stages]{}, start=0, base=0, last=0;
        for (size_t i=0;i<cuts.size();++i) {
            auto& c=cuts[i];
            if (c.e.get_info<sycl::info::event::command_execution_status>()!=sycl::info::event_command_status::complete)
                throw std::runtime_error("pending tag");
            U t=c.e.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (!t || t<last) throw std::runtime_error("PP queue order");
            if (!i) start=t;
            if (i==controls) base=t;
            if (i>controls) { times[c.phase]+=t-last; ++hits[c.phase]; }
            last=t;
        }
        std::fprintf(stderr,"PPQUEUE %d %llu %llu %llu %llu",rows,prev.wall-first.wall,
                     prev.cpu-first.cpu,base-start,last-base);
        for (int i=0;i<kinds;++i) std::fprintf(stderr," %llu/%llu/%llu",calls[i],wall[i],cpu[i]);
        for (int i=0;i<stages;++i) std::fprintf(stderr," %llu/%llu",hits[i],times[i]);
        std::fputc('\n',stderr);
    }
};
}
