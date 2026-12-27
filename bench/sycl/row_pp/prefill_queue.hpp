#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <sycl/sycl.hpp>
#include <vector>

// All intervals are queue time until the next measured edge. Include
// submission bubbles, waits and asynchronous overlap in their original
// order. The sum must equal the observed queue span, never the CPU time.
namespace row_pp::timeline {
enum Edge {
    rest,
    x,
    ple,
    norm,
    down,
    up,
    inject,
    mix_tap,
    gd_in,
    conv,
    recurrence,
    gd_out,
    qkv,
    stage,
    append,
    index,
    scores,
    selection,
    attention,
    project,
    router,
    shared,
    residual,
    routes,
    upload_wait,
    experts,
    count
};
using Wall = std::chrono::steady_clock;

struct Cut {
    sycl::event event;
    Edge tag;
};
class Window {
    sycl::queue &queue;
    std::vector<Cut> cuts;
    static constexpr size_t capacity = 20000, controls = 32;
    Wall::time_point start;

  public:
    explicit Window(sycl::queue &q) : queue(q) {
        if (!q.is_in_order() || !q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag) ||
            q.ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::executing)
            throw std::runtime_error("PP timeline queue");
        cuts.reserve(capacity);
        start = Wall::now();
        for (size_t j = 0; j <= controls; ++j)
            mark(rest);
    }
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    void mark(Edge tag) {
        if (cuts.size() >= capacity)
            throw std::runtime_error("PP timeline extent");
        cuts.push_back({sycl::ext::oneapi::experimental::submit_profiling_tag(queue), tag});
    }

    void finish(int64_t origin, int64_t n) const {
        auto stop = Wall::now();
        uint64_t a = 0, b = 0, prev = 0;
        std::array<uint64_t, count> times{}, calls{};
        for (size_t i = 0; i < cuts.size(); ++i) {
            const auto &item = cuts[i];
            if (item.event.get_info<sycl::info::event::command_execution_status>() !=
                sycl::info::event_command_status::complete)
                throw std::runtime_error("PP pending marker");
            uint64_t t = item.event.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (!t || t < prev)
                throw std::runtime_error("PP marker order");
            if (!i)
                a = t;
            if (i == controls)
                b = t;
            if (i > controls) {
                ++calls[item.tag];
                times[item.tag] += t - prev;
            }
            prev = t;
        }
        std::fprintf(stderr, "ROWPPWINDOW %lld %lld %zu %llu %llu %lld", (long long)origin, (long long)n,
                     cuts.size(), (unsigned long long)(b - a), (unsigned long long)(prev - b),
                     (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        for (int i = 0; i < count; ++i)
            std::fprintf(stderr, " %llu/%llu", (unsigned long long)calls[i], (unsigned long long)times[i]);
        std::fputc('\n', stderr);
    }
};
} // namespace row_pp::timeline
