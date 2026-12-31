// Serial TG component. Inputs are deterministic and disjoint by invocation.
// Compare SG16 attention tiles and linked DFlash2 attention on one in-order queue.
#include "strata/kernels/dflash2.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <vector>

#include "draft_attention.inc"
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::attention {
static void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
using U32 = uint32_t;
using U8 = uint8_t;
static U32 noise(U32 i) {
    // Pure index mapping, independent of library random engines.
    i += 0x4b218be5u;
    i = 0x2c1b3c6du * (i ^ (i >> 16));
    return i ^ (i >> 13);
}
static int code(U32 seq, int i) { return int(noise(seq * 83111u + i) % 255) - 127; }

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
constexpr int Heads = 16, Kv = 2, Dim = 128, Rows = 8, Slots = 2064, Window = 2048;
constexpr int Chunks = 33, Count = 5, Queries = Rows * Heads * Dim;
constexpr int Words = Chunks * Heads * Rows * (Dim + 2);
constexpr int Epoch = 119, Launches = 16;
static_assert(native::kDf2Rows == Rows && native::kDf2PartChunks == Chunks && native::kDf2Hd == Dim);

template <class T> struct Output {
    static constexpr size_t Pad = 256 / sizeof(T);
    Array<T> storage;
    std::vector<T> copy;
    std::vector<T> gold;
    Output(sycl::queue &q, int size) : storage(q, size + 2 * Pad), copy(storage.size), gold(size) {}
    T *ptr() { return storage.data + Pad; }
    void fill(U8 byte) { storage.q.memset(storage.data, byte, storage.size * sizeof(T)); }
    const T *pull(U8 byte) {
        const size_t bytes = storage.size * sizeof(T);
        storage.q.memcpy(copy.data(), storage.data, bytes).wait_and_throw();
        const auto *p = reinterpret_cast<const U8 *>(copy.data());
        for (size_t i = 0; i < 256; ++i)
            require(p[i] == byte && p[bytes - i - 1] == byte, "guard changed");
        return copy.data() + Pad;
    }
    void read(U8 byte, bool baseline, const char *why) {
        const T *v = pull(byte);
        if (baseline)
            std::memcpy(gold.data(), v, gold.size() * sizeof(T));
        else if (std::memcmp(gold.data(), v, gold.size() * sizeof(T))) {
            for (size_t i = 0; i < gold.size(); ++i)
                if (std::memcmp(&gold[i], v + i, sizeof(T))) {
                    std::fprintf(stderr, "%s %zu first %.10g %.10g\n", why, i, double(gold[i]), double(v[i]));
                    throw std::runtime_error(why);
                }
        }
    }
};

struct Input {
    Array<float> gpu;
    std::vector<float> host;
    Input(sycl::queue &q, int size, int seq) : gpu(q, size), host(size) {
        for (int j = 0; j < size; ++j)
            host[j] = float(code(seq, j)) / 128.f;
        gpu.upload(host);
    }
};

struct Session {
    sycl::queue &q;
    Array<int32_t> pos, epoch;
    Array<int64_t> tags;
    std::vector<int64_t> versions;
    int s = 0;
    Session(sycl::queue &stream) : q(stream), pos(q, 1), epoch(q, 1), tags(q, Slots), versions(Slots) {
        epoch.upload({Epoch});
    }
    void set(int anchor, bool holes) {
        s = anchor;
        std::fill(versions.begin(), versions.end(), -1);
        for (int k = std::max(0, s - (Window - 1)); k < s; ++k) {
            if (holes && k % 7 == 0)
                continue;
            auto epoch_id = Epoch - int(holes && k % 3 == 0);
            versions[k % Slots] = (int64_t(epoch_id) << 32) + k + int(holes && k % 11 == 0) * Slots;
        }
        tags.upload(versions);
        pos.upload({s});
    }
};

struct Layer {
    Input q, k, v, kb, vb;
    Output<float> part, scales;
    Output<int8_t> packed;
    Layer(sycl::queue &stream, int id)
        : q(stream, Queries, 5 * id), k(stream, Kv * Slots * Dim, 5 * id + 1),
          v(stream, Kv * Slots * Dim, 5 * id + 2), kb(stream, Rows * Kv * Dim, 5 * id + 3),
          vb(stream, Rows * Kv * Dim, 5 * id + 4), part(stream, Words), scales(stream, Queries / 32),
          packed(stream, Queries) {}

    template <int Mask> void enqueue(Session &b) {
        // Reference is the actual linked dispatch, not the extracted control.
        auto call = [&](auto fn) {
            fn(q.gpu.data, k.gpu.data, v.gpu.data, kb.gpu.data, vb.gpu.data, b.pos.data, Slots,
               Window, Heads, Kv, part.ptr(), packed.ptr(), scales.ptr(), &b.q, b.tags.data,
               b.epoch.data, true);
        };
        if constexpr (Mask < 0)
            call(static_cast<decltype(&launch<0>)>(&native::df2_attention));
        else
            call(&launch<Mask>);
    }

    // Recompute two full causal attention rows directly, without partitioning,
    // using absolute positions and FP64. Quantization is the last operation.
    void oracle(const Session &b, int row, int h) {
        const int sub = h / (Heads / Kv), base = (row * Heads + h) * Dim;
        double den = 0, top = -INFINITY;
        std::array<double, Dim> acc{};
        for (int j = std::max(0, b.s + row - Window + 1); j <= b.s + row; ++j) {
            const bool history = j < b.s;
            if (history && b.versions[j % Slots] != (int64_t(Epoch) << 32) + j)
                continue;
            const int addr = (history ? sub * Slots + j % Slots : (j - b.s) * Kv + sub) * Dim;
            const float *key = (history ? k : kb).host.data() + addr;
            const float *val = (history ? v : vb).host.data() + addr;
            double dot = 0;
            for (int d = 0; d < Dim; ++d)
                dot += double(key[d]) * q.host[base + d];
            dot /= std::sqrt(double(Dim));
            top = std::max(top, dot);
            // Input magnitudes < 1 give |dot| < sqrt(Dim).
            double w = std::exp(dot);
            den += w;
            for (int d = 0; d < Dim; ++d)
                acc[d] += w * val[d];
        }
        require(den > 0 && std::isfinite(top), "causal oracle");
        for (int d = 0; d < Dim; ++d) {
            const float step = scales.gold[(base + d) / 32];
            double err = std::abs(acc[d] / den - step * packed.gold[base + d]);
            if (!(step > 0 && std::isfinite(step) && err <= 0.501 * step + 2e-6)) {
                std::fprintf(stderr, "oracle %d %d %d %d %.9g %.9g\n", b.s, row, h, d, err, step);
                throw std::runtime_error("FP64 check");
            }
        }
    }
};

struct Bench {
    Session b;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<Graph> graphs;
    template <int Mask> void add() {
        sx::command_graph<sx::graph_state::modifiable> g(b.q.get_context(), b.q.get_device());
        g.begin_recording(b.q);
        for (auto &layer : layers)
            layer->enqueue<Mask>(b);
        g.end_recording();
        graphs.push_back(g.finalize());
        if constexpr (Mask < 7)
            add<Mask + 1>();
    }
    Bench(sycl::queue &q) : b(q) {
        for (int i = 0; i < Count; ++i)
            layers.emplace_back(std::make_unique<Layer>(q, i));
        add<-1>();
    }
    void verify(int s, bool holes) {
        b.set(s, holes);
        for (int i = 0; i < int(graphs.size()); ++i) {
            U8 byte = i == 0 ? 0x5a : 0xa5;
            for (auto &layer : layers) {
                layer->part.fill(byte);
                layer->packed.fill(byte);
                layer->scales.fill(byte);
            }
            b.q.ext_oneapi_graph(graphs[i]);
            b.q.wait_and_throw();
            for (int l = 0; l < Count; ++l) {
                auto &y = *layers[l];
                y.part.read(byte, i == 0, "partial");
                y.packed.read(byte, i == 0, "code");
                y.scales.read(byte, i == 0, "scale");
                if (!i) {
                    for (size_t t = 0; t < y.part.gold.size(); ++t)
                        require(std::isfinite(y.part.gold[t]) ||
                                    (t % 130 == 0 && y.part.gold[t] == -INFINITY), "partial finite");
                    for (float d : y.scales.gold)
                        require(std::isfinite(d) && d > 0, "nonzero scale");
                    y.oracle(b, 0, l);
                    y.oracle(b, 7, 15 - l);
                }
            }
        }
        std::printf("equal %d %d %zu %d %d %d %d\n", s, int(holes), graphs.size(), Count, Words,
                    Queries, Queries / 32);
        std::fflush(stdout);
    }
    void time(int pos) {
        verify(pos, false);
        const int n = int(graphs.size());
        for (int rep = 0; rep < 2; ++rep)
            for (int rev = 0; rev < 2; ++rev)
                for (int a = 0; a < n; ++a)
                    for (int col = 0; col < n; ++col) {
                        int i = (a + col) % n;
                        if (rev)
                            i = n - 1 - i;
                        auto &g = graphs[i];
                        b.q.ext_oneapi_graph(g);
                        b.q.wait_and_throw();
                        const auto t0 = Stamp::now();
                        for (int batch = 0; batch < Launches; ++batch)
                            b.q.ext_oneapi_graph(g);
                        b.q.wait_and_throw();
                        const auto t1 = Stamp::now();
                        std::printf("batch %d %d %d %d %d %d %d %ld %ld %ld %ld %ld\n", pos, rep, rev, a,
                                    col, i - 1, Launches, long(t1.ns - t0.ns), long(t1.user - t0.user),
                                    long(t1.sys - t0.sys), long(t1.nv - t0.nv), long(t1.ni - t0.ni));
                    }
        verify(pos, false);
    }
};
#include "draft_round.hpp"

static int run(bool inspect) {
    require(!std::getenv("STRATA_DF2_ATTN") && !std::getenv("STRATA_DF2_ATTN_CHUNK"), "unexpected kernel override");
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
    require(q.get_device().get_info<sycl::info::device::local_mem_size>() >= 43040 &&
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
    Bench bench(q);
    if (inspect) {
        for (int s : {0, 1, 24, 31, 32, 57, 2047, 2064, 32769, 34843, 1048568})
            inspect_rounds(bench, s, false);
        for (int s : {0, 1, 9, 24})
            inspect_rounds(bench, s, true);
        return 0;
    }
    for (int s : {0, 1, 24, 31, 32, 56, 57, 63, 64, 2047, 2048, 2064, 34843, 1048568})
        bench.verify(s, s == 34843 || s == 1048568);
    bench.time(32769);
    bench.time(1048568);
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::attention

int main(int argc, char **argv) {
    try {
        return row_tg::attention::run(argc == 2 && std::string(argv[1]) == "inspect");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "attention trial failed: %s\n", error.what());
        return 1;
    }
}
