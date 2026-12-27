#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <sycl/sycl.hpp>
#include <thread>
#include <time.h>
#include <vector>

// All intervals are queue time until the next measured edge. Include
// submission bubbles, waits and asynchronous overlap in their original
// order. The sum must equal the observed queue span, never the CPU time.
namespace row_pp::timeline {
enum Edge { rest, recurrence, attention, routes, upload_wait, experts, count };
enum HostEdge { outside, download, host_wait, grouping, begin_layer, dispatch, drain, regions };

struct HostClock {
    uint64_t last_wall = 0, last_cpu = 0;
    std::array<uint64_t, regions> wall{}, cpu{}, samples{};
    static uint64_t read(clockid_t id) {
        timespec now{};
        if (clock_gettime(id, &now) != 0)
            throw std::runtime_error("PP host clock failure");
        return uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
    }
    void start() {
        last_wall = read(CLOCK_MONOTONIC_RAW);
        last_cpu = read(CLOCK_THREAD_CPUTIME_ID);
    }
    void end(HostEdge edge) {
        const auto stop = read(CLOCK_THREAD_CPUTIME_ID);
        const auto at = read(CLOCK_MONOTONIC_RAW);
        if (last_wall > at || last_cpu > stop)
            throw std::runtime_error("PP host clock reversal");
        cpu[edge] += stop - last_cpu;
        wall[edge] += at - last_wall;
        ++samples[edge];
        last_wall = at;
        last_cpu = stop;
    }
    void report(int64_t origin) const {
        const auto start = read(CLOCK_MONOTONIC_RAW);
        HostClock probe;
        probe.start();
        for (unsigned n = 0; n < 4096; ++n)
            probe.end(outside);
        const auto cost = read(CLOCK_MONOTONIC_RAW) - start;
        std::fprintf(stderr, "ROWPPCPU %lld %llu", static_cast<long long>(origin),
                     static_cast<unsigned long long>(cost));
        for (unsigned i = 0; i < regions; ++i)
            std::fprintf(stderr, " %llu/%llu/%llu", static_cast<unsigned long long>(samples[i]),
                         static_cast<unsigned long long>(wall[i]), static_cast<unsigned long long>(cpu[i]));
        std::fputc('\n', stderr);
    }
};
using Wall = std::chrono::steady_clock;

// The stalled request thread owns none of the copy or compute work
// while the route download runs. Allow other work on its CPU. Only
// the normal compute_ready drain can certify the downloaded arrays.
class RoutePause {
    bool enabled = false;
    int calls = 0;
    int expired = 0;
    uint64_t polls = 0;
    uint64_t waiting = 0;

  public:
    explicit RoutePause(bool supported) {
        const char *s = std::getenv("STRATA_ROW_ROUTE_PAUSE");
        if (!s || std::string_view(s) == "0")
            return;
        if (std::string_view(s) != "1" || !supported)
            throw std::runtime_error("route pause shape");
        enabled = true;
    }
    void before_drain(sycl::queue &q) {
        if (!enabled)
            return;
        ++calls;
        if (expired)
            return;
        const auto start = Wall::now();
        while (!q.ext_oneapi_empty()) {
            // This is a hint. Give up on ambiguous status or a backend
            // waiting for an explicit flush. The original wait follows.
            if (Wall::now() - start >= std::chrono::seconds(1)) {
                ++expired;
                break;
            }
            ++polls;
            std::this_thread::sleep_for(std::chrono::microseconds(192));
        }
        waiting += std::chrono::duration_cast<std::chrono::nanoseconds>(Wall::now() - start).count();
    }
    void report(int64_t offset) const {
        if (enabled)
            std::fprintf(stderr, "ROWROUTEPAUSE %lld %d %d %llu %llu\n", static_cast<long long>(offset),
                         calls, expired, static_cast<unsigned long long>(polls),
                         static_cast<unsigned long long>(waiting));
    }
};

struct Cut {
    sycl::event event;
    Edge tag;
};
class Window {
    sycl::queue &queue;
    std::vector<Cut> cuts;
    static constexpr size_t capacity = 768, controls = 32;
    Wall::time_point start;

  public:
    HostClock thread;
    explicit Window(sycl::queue &q) : queue(q) {
        if (!q.is_in_order() || !q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag) ||
            q.ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::executing)
            throw std::runtime_error("PP timeline queue");
        cuts.reserve(capacity);
        start = Wall::now();
        thread.start();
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

    void finish(int64_t origin, int64_t n) {
        thread.end(drain);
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
        thread.report(origin);
    }
};
} // namespace row_pp::timeline
