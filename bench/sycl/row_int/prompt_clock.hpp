#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace row_prefill_trial {
// Queue intervals, including host gaps, for one 32K layer-major prompt.
// Never install a global dispatch observer or insert a drain.
class PromptClock {
public:
    enum Stage { other, input, ple, norm, down, up, inject, mix, gd_in, gd_conv, gd_rec,
                 gd_out, score, select, attention, router, shared, residual, experts, count };
private:
    struct Cut { sycl::event tag; Stage stage; };
    sycl::queue& q;
    std::vector<Cut> cuts;
    static constexpr int controls=32;
public:
    explicit PromptClock(sycl::queue& queue):q(queue) {
        if(!q.is_in_order() || !q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag) ||
           q.ext_oneapi_get_state()!=sycl::ext::oneapi::experimental::queue_state::executing)
            throw std::runtime_error("row prompt clock queue");
        cuts.reserve(24576);
        for(int i=0;i<=controls;++i) mark(other);
    }
    void mark(Stage s) {
        if(cuts.size()>=24576) throw std::runtime_error("row clock capacity");
        cuts.push_back({sycl::ext::oneapi::experimental::submit_profiling_tag(q),s});
    }
    void finish() const {
        std::array<uint64_t,count> ns{},calls{};
        uint64_t first=0,start=0,prev=0;
        for(size_t i=0;i<cuts.size();++i) {
            const auto& cut=cuts[i];
            if(cut.tag.get_info<sycl::info::event::command_execution_status>()!=
               sycl::info::event_command_status::complete) throw std::runtime_error("pending row tag");
            auto now=cut.tag.get_profiling_info<sycl::info::event_profiling::command_end>();
            if(!now || now<prev) throw std::runtime_error("row tag order");
            if(!i) first=now;
            if(i==controls) start=now;
            if(i>controls) {
                ns[cut.stage]+=now-prev;
                ++calls[cut.stage];
            }
            prev=now;
        }
        std::fprintf(stderr,"ROWSPAN %zu %llu %llu",cuts.size(),
                     (unsigned long long)(start-first),(unsigned long long)(prev-start));
        for(int i=0;i<count;++i)
            std::fprintf(stderr," %llu/%llu",(unsigned long long)calls[i],(unsigned long long)ns[i]);
        std::fputc('\n',stderr);
    }
};
}
