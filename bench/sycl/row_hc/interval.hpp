#pragma once
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <vector>

namespace row_hc::prefill {
class Interval {
    using Clock = std::chrono::steady_clock;
    sycl::queue& q;
    std::vector<sycl::event> tags;
    Clock::time_point start;
    long long cpu_start = 0, wall = 0, cpu = 0;
    int groups = 0;
    const bool early;
    static constexpr int controls = 32;

    static long long thread_ns() {
        timespec ts{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)) throw std::runtime_error("HC CPU clock");
        return ts.tv_sec*1000000000LL + ts.tv_nsec;
    }
    static long long elapsed(Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
    }
    void stamp() { tags.push_back(sycl::ext::oneapi::experimental::submit_profiling_tag(q)); }
    static bool complete(const sycl::event& e) {
        return e.get_info<sycl::info::event::command_execution_status>()==
               sycl::info::event_command_status::complete;
    }

public:
    Interval(sycl::queue& queue, bool ahead): q(queue), early(ahead) {
        if (!std::getenv("STRATA_ROW_HC_INTERVAL")) return;
        if (!q.is_in_order() || !q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag) ||
            q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)
            throw std::runtime_error("HC timing queue");
        tags.reserve(controls+120);
        for (int i=0;i<=controls;++i) stamp();
    }
    void restore(int layer) {
        if (tags.empty()) return prepare_layer(q,layer);
        const int gaps = early && layer>0 ? layer-1 : 0;
        if (tags.size()!=controls+1+2*layer+gaps) throw std::logic_error("HC interval order");
        stamp();
        prepare_layer(q,layer);
        stamp();
    }
    void begin_group(int layer) {
        if (tags.empty() || layer==39) return;
        if (layer!=groups) throw std::logic_error("HC group order");
        start=Clock::now();
        cpu_start=thread_ns();
    }
    void end_group(int layer) {
        if (tags.empty() || layer==39) return;
        cpu+=thread_ns()-cpu_start;
        wall+=elapsed(start);
        if (early) stamp();
        ++groups;
    }
    void report() const {
        if (tags.empty()) return;
        if (groups!=39 || tags.size()!=controls+81+(early ? 39 : 0))
            throw std::logic_error("HC interval coverage");
        unsigned long long first=0, prev=0, control=0, initial=0, rest=0, gap=0;
        for (size_t i=0;i<tags.size();++i) {
            if (!complete(tags[i])) throw std::runtime_error("HC interval pending");
            auto t=tags[i].get_profiling_info<sycl::info::event_profiling::command_end>();
            if (!t || t<prev) throw std::runtime_error("HC tag order");
            if (i==0) first=t;
            if (i==controls) control=t-first;
            if (i==controls+2) initial=t-prev;
            if (i>controls+2) {
                const int edge=(i-controls-3)%(early ? 3 : 2);
                if (edge==1) rest+=t-prev;
                if (edge==2) gap+=t-prev;
            }
            prev=t;
        }
        std::fprintf(stderr,"ROWHCGAP %llu %llu %llu %lld %lld %llu\n",
                     control,initial,rest,wall,cpu,gap);
    }
};
}
