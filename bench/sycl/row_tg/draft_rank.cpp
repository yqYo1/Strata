// DFlash2 top-16 in the serial TG graph. Check both the intermediate
// candidate lists and the final selected IDs against independent CPU sorts.
#include "strata/kernels/dflash2.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <utility>
#include <vector>

#include "draft_rank.hpp"
#include "draft_reference.inc"
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::rank_test {
static void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
using U32 = uint32_t;
static U32 noise(U32 i) {
    // Pure index mapping, independent of library random engines.
    i += 0x4b218be5u;
    i = 0x2c1b3c6du * (i ^ (i >> 16));
    return i ^ (i >> 13);
}
template <class T> struct Array {
    sycl::queue &q;
    const size_t size;
    T *data;
    Array(sycl::queue &stream, size_t n) : q(stream), size(n), data(sycl::malloc_device<T>(n, q)) {
        if (!data)
            throw std::bad_alloc();
    }
    ~Array() {
        q.wait();
        sycl::free(data, q);
    }
    Array(const Array &) = delete;
    Array &operator=(const Array &) = delete;
    void upload(const std::vector<T> &src) {
        require(src.size() == size, "input capacity");
        q.memcpy(data, src.data(), sizeof(T) * size).wait_and_throw();
    }
};

struct Stamp {
    int64_t ns, user, sys, nv, ni;
    static Stamp now() {
        timespec w{};
        rusage u{};
        require(!getrusage(RUSAGE_SELF, &u) && !clock_gettime(CLOCK_MONOTONIC_RAW, &w), "cpu clocks");
        auto us = [](timeval v) -> int64_t { return int64_t(v.tv_sec) * 1000000 + v.tv_usec; };
        return {int64_t(w.tv_sec) * 1000000000 + w.tv_nsec, us(u.ru_utime), us(u.ru_stime), u.ru_nvcsw,
                u.ru_nivcsw};
    }
};

using Graph = sx::command_graph<sx::graph_state::executable>;
constexpr int guard = 32, inputs = 8, inner = 16;

template <class T> struct Checked {
    Array<T> buf;
    std::vector<T> expected;
    T* ptr() { return buf.data + guard; }
    Checked(sycl::queue& q, std::size_t n) : buf(q, n + 2 * guard), expected(buf.size) {
        static_assert(sizeof(T) == 4);
    }
    void poison(int byte) {
        std::memset(expected.data(), byte, expected.size() * 4);
        buf.q.memset(buf.data, byte, expected.size() * 4);
    }
    void compare(const char* what) {
        std::vector<T> got(buf.size);
        buf.q.memcpy(got.data(), buf.data, got.size() * 4).wait_and_throw();
        if (std::memcmp(got.data(), expected.data(), got.size() * 4)) {
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (std::bit_cast<U32>(got[i]) != std::bit_cast<U32>(expected[i])) {
                    std::fprintf(stderr, "%s offset %zu expected %08x got %08x\n", what, i,
                                 std::bit_cast<U32>(expected[i]), std::bit_cast<U32>(got[i]));
                    break;
                }
            }
            throw std::runtime_error("rank mismatch");
        }
    }
};

struct Batch {
    sycl::queue& q;
    const int n, rows;
    Array<float> x;
    Array<int> mapping;
    Checked<U32> work;
    Checked<float> values;
    Checked<int> tokens;
    std::vector<float> host;
    std::vector<int> ids;

    Batch(sycl::queue& stream, int columns, int m)
        : q(stream), n(columns), rows(m), x(q, n * rows * inputs), mapping(q, n),
          work(q, rows * 2048), values(q, rows * 16), tokens(q, rows * 16), host(x.size), ids(n) {
        static_assert(native::kDf2TopK == 16 && native::kDf2TopBlocks == 64);
        for (int i = 0; i < n; ++i) ids[i] = n - i - 1;
        mapping.upload(ids);
    }
    void setup(bool edge) {
        for (std::size_t j = 0; j < host.size(); ++j) {
            const U32 v = noise(U32(j));
            float s = float(int(v % 1048576) - 524288) / 32768.f;
            if (edge) {
                const int i = int(j % n);
                switch ((j / n) % 7) {
                case 0: s = i % 2 ? 0.f : -0.f; break;
                case 1: s = i % 3 ? -INFINITY : NAN; break;
                case 2: s = i % 41 ? -3.f : INFINITY; break;
                case 3: s = (i % 256 == 0 && i < 4096) ? 128.f - i / 256.f : -4.f; break;
                case 4: s = i < 9 ? float(i) : -INFINITY; break;
                case 5: s = -float(1 + v % 9); break;
                case 6: s = i + 16 >= n ? 1.f : -5.f; break;
                }
            }
            host[j] = s;
        }
        x.upload(host);
    }
    void launch(int mode, int j, bool remap) {
        auto* src = x.data + n * rows * j;
        const int* map = remap ? mapping.data : nullptr;
        if (mode < 0)
            native::df2_topk(src, n, map, rows, work.ptr(), values.ptr(), tokens.ptr(), &q);
        else
            rank_baseline::split(src, n, map, rows, work.ptr(), values.ptr(), tokens.ptr(), &q, mode);
    }
    Graph capture(int mode, int count, bool remap) {
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        for (int j = 0; j < count; ++j) launch(mode, j, remap);
        g.end_recording();
        return g.finalize();
    }
    void check_batch(Graph &graph, int j, bool remap, int byte) {
        work.poison(byte);
        values.poison(byte);
        tokens.poison(byte);
        const int width = (n + 63) / 64;
        std::vector<int> order;
        for (int r = 0; r < rows; ++r) {
            const float* a = host.data() + (j * rows + r) * n;
            for (int b = 0; b <= 64; ++b) {
                order.clear();
                const int begin = b == 64 ? 0 : b * width;
                const int end = b == 64 ? n : std::min(n, begin + width);
                for (int i = begin; i < end; ++i)
                    if (a[i] > -INFINITY) order.push_back(i);
                std::partial_sort(order.begin(), order.begin() + std::min<std::size_t>(16, order.size()),
                                  order.end(), [a](int u, int v) {
                                      return a[u] > a[v] || (a[u] == a[v] && u < v);
                                  });
                for (int k = 0; k < 16; ++k) {
                    const int id = k < int(order.size()) ? order[k] : -1;
                    const float v = id < 0 ? -INFINITY : a[id];
                    if (b < 64) {
                        const int index = guard + (r * 64 + b) * 16 + k;
                        work.expected[index] = std::bit_cast<U32>(v);
                        work.expected[index + rows * 1024] = std::bit_cast<U32>(id);
                    } else {
                        const int index = guard + r * 16 + k;
                        values.expected[index] = v;
                        tokens.expected[index] = id < 0 ? 0 : (remap ? ids[id] : id);
                    }
                }
            }
        }
        q.ext_oneapi_graph(graph);
        q.wait_and_throw();
        work.compare("intermediate");
        tokens.compare("token IDs");
        values.compare("top values");
    }
};

static void validate(sycl::queue &q, int n, int rows, bool remap) {
    Batch b(q, n, rows);
    b.setup(true);
    for (int mode = -1; mode <= 3; ++mode) {
        auto graph = b.capture(mode, 1, remap);
        b.check_batch(graph, 0, remap, 0x96);
    }
    std::printf("checked %d %d %d\n", n, rows, int(remap));
}

static void timing(sycl::queue &q) {
    Batch b(q, 248320, 7);
    b.setup(false);
    std::vector<Graph> graphs;
    for (int mode = -1; mode <= 3; ++mode) {
        auto& g = graphs.emplace_back(b.capture(mode, inputs, false));
        b.check_batch(g, inputs-1, false, 0x66);
    }
    for (int rep = 0; rep < 2; ++rep)
        for (int rev = 0; rev < 2; ++rev)
            for (int s = 0; s < 5; ++s)
                for (int t = 0; t < 5; ++t) {
                    const int row = rev ? 4-s : s, col = rev ? 4-t : t;
                    const int j = (row + col) % 5;
                    auto& g = graphs[j];
                    q.ext_oneapi_graph(g);
                    q.wait_and_throw();
                    auto a = Stamp::now();
                    for (int k = 0; k < inner; ++k) q.ext_oneapi_graph(g);
                    q.wait_and_throw();
                    auto z = Stamp::now();
                    std::printf("row %d %d %d %d %d %ld %ld %ld %ld %ld\n", rep, rev, row,
                                col, j-1, long(z.ns-a.ns), long(z.user-a.user), long(z.sys-a.sys),
                                long(z.nv-a.nv), long(z.ni-a.ni));
                }
    for (auto& g : graphs) b.check_batch(g, inputs-1, false, 0xa5);
    std::printf("recheck %d %d\n", inputs, inner);
}
static int run() {
    require(!std::getenv("STRATA_DF2_GEMM4"), "unexpected kernel override");
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (auto &e : errors)
                std::rethrow_exception(e);
        },
        sycl::property::queue::in_order{});
    require(q.is_in_order() && q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos,
            "wrong device");
    require(q.get_device().get_info<sycl::info::device::local_mem_size>() >= 16448 &&
                q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256,
            "SLM or group budget");
    auto begin = Stamp::now();
    int64_t last = begin.ns;
    for (int i = 0; i < 8192; ++i) {
        auto now = Stamp::now();
        require(now.ns >= last, "nonmonotonic timer");
        last = now.ns;
    }
    std::printf("timer 8192 %ld\n", long(last - begin.ns));
    validate(q, 131, 7, true);
    validate(q, 248320, 7, false);
    validate(q, 262144, 7, true);
    timing(q);
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::rank_test

int main() {
    try {
        return row_tg::rank_test::run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "top-16 trial failed: %s\n", error.what());
        return 1;
    }
}
