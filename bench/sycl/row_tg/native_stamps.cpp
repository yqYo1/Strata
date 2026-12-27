// Probe graph-local clock reads with ordered, data-dependent work.
// A clock that cannot both order and resolve the regions is unusable.
#include "native_stamps.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace {
using namespace row_tg::observer;
namespace xp = sycl::ext::oneapi::experimental;

constexpr int bins = 3, repeats = 4, stride = 8;
constexpr int nodes = bins * repeats, slots = (nodes + 3) * stride;
constexpr uint64_t poison = 0xabadbeef12345678ull;
constexpr int n = 1 << 21;
constexpr int sizes[] = {4096, 262144, n};
constexpr int rounds = 8;

void must(bool cond, const char *why) {
    if (!cond)
        throw std::runtime_error(why);
}

struct Sample {
    double wall, user, system;
    static Sample now() {
        timespec ts;
        rusage r;
        must(!getrusage(RUSAGE_SELF, &r) && !clock_gettime(CLOCK_MONOTONIC_RAW, &ts), "host clock");
        auto micro = [](const timeval &tv) { return 1e6 * tv.tv_sec + tv.tv_usec; };
        return {1e6 * ts.tv_sec + ts.tv_nsec / 1000., micro(r.ru_utime), micro(r.ru_stime)};
    }
};

uint32_t apply(uint32_t x, int stage) {
    return (x ^ uint32_t(0x3ac27b09u + stage)) * 1664525u + 1013904223u;
}

struct Buffer {
    sycl::queue &q;
    void *ptr;
    Buffer(sycl::queue &q, size_t bytes) : q(q), ptr(sycl::aligned_alloc_device(64, bytes, q)) {
        if (!ptr)
            throw std::bad_alloc();
    }
    ~Buffer() {
        q.wait();
        sycl::free(ptr, q);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

class NativePayload;

struct Recorded {
    int mode;
    int inserted = 0;
    using Exec = xp::command_graph<xp::graph_state::executable>;
    std::unique_ptr<Exec> run;
    Recorded(sycl::queue &q, int how, uint32_t *x, uint64_t *stamps) : mode(how) {
        xp::command_graph graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        for (int k = 0; k <= nodes; ++k) {
            if (mode) {
                submit_clock(q, stamps + (k + 1) * stride);
                ++inserted;
            }
            if (k == nodes)
                break;
            int size = sizes[k % bins];
            q.parallel_for<NativePayload>(sycl::range<1>(size),
                                          [=](sycl::id<1> i) { x[i[0]] = apply(x[i[0]], k); });
        }
        graph.end_recording(q);
        run = std::make_unique<Exec>(graph.finalize());
        check();
    }
    void check() const { must(inserted == (mode ? nodes + 1 : 0), "recorded stamps"); }
};

void probe(bool trace) {
    sycl::queue q{sycl::gpu_selector_v,
                  [](sycl::exception_list es) {
                      for (const auto &e : es)
                          std::rethrow_exception(e);
                  },
                  sycl::property::queue::in_order{}};
    must(q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos, "device");
    GlobalCounter clock(q);
    must(clock.mask / clock.frequency >= 4, "timer wrap");
    std::printf("counter %u %llu\n", clock.bits, (unsigned long long)clock.frequency);
    std::fflush(stdout);
    Buffer data(q, n * sizeof(uint32_t)), sample(q, slots * sizeof(uint64_t));
    auto x = static_cast<uint32_t *>(data.ptr);
    auto words = static_cast<uint64_t *>(sample.ptr);
    std::vector<uint32_t> ref(n), out(n);
    std::array<uint64_t, slots> read{};
    Recorded base(q, 0, x, words), plain(q, 1, x, words);
    std::array<Recorded *, 2> paths{&base, &plain};

    std::array<uint64_t, nodes + 1> history{};
    bool previous = false;
    auto measure = [&](int seq, int mode) {
        auto &path = *paths.at(mode);
        for (int i = 0; i < n; ++i)
            ref[i] = uint32_t((seq + 5) * 97) ^ uint32_t(i);
        q.memcpy(x, ref.data(), n * sizeof(uint32_t)).wait_and_throw();
        double wall = 0, user = 0, system = 0, before = 0, inside = 0, after = 0;
        std::array<double, bins> costs{};
        const int count = trace ? 2 : rounds;
        for (int pass = 0; pass < count; ++pass) {
            q.fill(words, poison, slots).wait_and_throw();
            auto boundary = Sample::now();
            auto start = clock.now();
            auto a = Sample::now();
            q.ext_oneapi_graph(*path.run).wait_and_throw();
            auto b = Sample::now();
            auto stop = clock.now();
            auto end = Sample::now();
            path.check();
            const auto upper = end.wall - boundary.wall;
            must(upper < 1e6 && b.wall > a.wall && clock.ticks(start, stop) > 0 &&
                     clock.us(start, stop) <= upper + 10. + 2.e-3 * upper,
                 "host/device time envelope");
            wall += b.wall - a.wall;
            user += b.user - a.user;
            system += b.system - a.system;
            q.memcpy(read.data(), words, sizeof(read)).wait_and_throw();
            for (int j = 0; j < slots; ++j)
                must((read[j] != poison) ==
                         bool(mode && j % stride == 0 && j >= stride && j < (nodes + 2) * stride),
                     "native coverage or overwrite");
            if (!mode)
                continue;
            const uint64_t extent = clock.ticks(start, stop);
            uint64_t last = read[stride] & clock.mask;
            // Check offsets from one epoch as well as adjacent gaps.
            // Summing wrapped deltas alone can hide a 64-bit reversal.
            for (int j = 0; j <= nodes; ++j) {
                auto tick = read[(j + 1) * stride] & clock.mask;
                auto relative = clock.ticks(start, tick);
                if (!j && pass == 0 && trace)
                    std::fprintf(stderr, "ticks start=%llu first=%llu stop=%llu\n",
                                 (unsigned long long)start, (unsigned long long)tick,
                                 (unsigned long long)stop);
                must(relative > 0 && relative <= extent &&
                         (!j || relative > clock.ticks(start, read[j * stride] & clock.mask)),
                     "unordered stamp outside clock interval");
                if (previous)
                    must(history[j] != tick, "stale replay");
                history[j] = tick;
            }
            previous = true;
            uint64_t total = clock.ticks(start, last);
            before += clock.us(start, last);
            for (int j = 0; j < nodes; ++j) {
                auto next = read[(j + 2) * stride] & clock.mask;
                auto delta = clock.ticks(last, next);
                must(delta > 0 && delta <= clock.ticks(start, stop), "reversed or unresolved marker");
                total += delta;
                double us = clock.us(last, next);
                costs[j % bins] += us;
                inside += us;
                last = next;
            }
            total += clock.ticks(last, stop);
            after += clock.us(last, stop);
            must(total == clock.ticks(start, stop), "counter bounds");
        }
        q.memcpy(out.data(), x, n * sizeof(uint32_t)).wait_and_throw();
        for (int pass = 0; pass < count; pass++)
            for (int k = 0; k < nodes; k++)
                for (int j = 0; j < sizes[k % bins]; j++)
                    ref[j] = apply(ref[j], k);
        must(ref == out, "ordered replay data");
        std::printf("sample %d %d %.3f %.0f %.0f %.3f %.3f %.3f %.3f %.3f %.3f\n", seq, mode, wall, user,
                    system, before, inside, after, costs[0], costs[1], costs[2]);
        std::fflush(stdout);
    };
    if (trace) {
        measure(-1, 1);
        q.wait_and_throw();
        return;
    }
    for (int mode = 0; mode < 2; ++mode)
        measure(mode - 2, mode);
    int seq = 0;
    for (int rotate = 0; rotate < 3; ++rotate)
        for (int i : {0, 1, 1, 0})
            measure(seq++, (rotate + i) % 2);
    q.wait_and_throw();
}
} // namespace
int main(int argc, char **argv) try {
    must(argc == 1 || (argc == 2 && std::string(argv[1]) == "trace"), "probe");
    probe(argc == 2);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ESIMD timestamp probe: %s\n", e.what());
    return 1;
}
