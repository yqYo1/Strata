// Serial verification only. This fixture leaves KV resolution, the prefix
// policy and both production execution graphs unchanged.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include <cfloat>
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
#include <sys/resource.h>
#include <time.h>
#include <vector>

#include "qsa_graph.inc"
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::vector_decode {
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
constexpr int Cap = 2051, Resident = 5120, Cells = Resident * 2 * 4;
constexpr int Heads = 16, KV = 2, Width = Heads * HD, Layers = 10, Launches = 16;
constexpr int Chunks = (Cap + CHUNK - 1) / CHUNK;
constexpr int Dense = Chunks * Heads * HD, Stats = Chunks * Heads;
constexpr int Stride = Dense + 2 * Stats + 64;
static_assert(G == 8 && HD == 256 && CHUNK == 64 && THREADS == 256);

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
    void exact(U8 byte, bool baseline, const char *reason) {
        const T *p = pull(byte);
        for (size_t j = 0; j < gold.size(); ++j)
            require(std::isfinite(p[j]), reason);
        if (baseline)
            std::memcpy(gold.data(), p, gold.size() * sizeof(T));
        else
            require(!std::memcmp(gold.data(), p, gold.size() * sizeof(T)), reason);
    }
};

template <class T> struct Data {
    Array<T> gpu;
    std::vector<T> cpu;
    Data(sycl::queue &q, int size) : gpu(q, size), cpu(size) {}
    void send() { gpu.upload(cpu); }
};

struct Bank {
    Data<int8_t> kv;
    Data<U8> scale;
    Bank(sycl::queue &q, U32 salt) : kv(q, Cells * HD / 2), scale(q, Cells * HD / 16) {
        for (size_t i = 0; i < kv.cpu.size(); ++i)
            kv.cpu[i] = int8_t(noise(salt + i) & 255);
        for (size_t i = 0; i < scale.cpu.size(); ++i)
            scale.cpu[i] = U8(noise(salt + 13 * i) % 48);
        kv.send();
        scale.send();
    }
    double at(int i, int d) const {
        const U8 p = U8(kv.cpu[(i * HD + d) / 2]);
        const U8 u = scale.cpu[(i * HD + d) / 16];
        const int w = (p >> (4 * (d & 1))) & 15;
        constexpr int twice[] = {0, 1, 2, 3, 4, 6, 8, 12};
        double factor = std::ldexp(double((u & 7) + (u < 8 ? 0 : 8)), std::max(1, u >> 3) - 11);
        return (w < 8 ? 1 : -1) * twice[w & 7] * factor;
    }
};

struct Case {
    sycl::queue &q;
    const int n, seq;
    const QsaShapes shape;
    QsaAttnPools pools{};
    Data<int32_t> table, ids, step;
    Data<float> query;
    Bank keys, values;
    Output<float> partial, result;
    Case(sycl::queue &stream, int rows, int layer)
        : q(stream), n(rows), seq(layer), shape(qsa_real_shapes()),
          table(q, 262144), ids(q, n * Cap), step(q, n * kStepCount), query(q, n * Width),
          keys(q, (2 * seq + 1) * 0x63b58fa9u), values(q, (2 * seq + 2) * 0x63b58fa9u),
          partial(q, n * Stride), result(q, n * Width) {
        require(shape.n_head == Heads && shape.n_head_kv == KV && shape.head_dim == HD &&
                    shape.page_size == 4 && shape.idx_top_k == 2048 &&
                    qsa_decode_attn_scratch_floats(Cap, shape) == Stride, "QSA geometry");
        for (int j = 0; j < n * Width; ++j)
            query.cpu[j] = float(code(seq, j)) / 128.f;
        query.send();
        pools.nvfp4 = true;
        pools.page_table = table.gpu.data;
        pools.k_q = keys.kv.gpu.data;
        pools.v_q = values.kv.gpu.data;
        pools.k_scale = reinterpret_cast<const uint16_t *>(keys.scale.gpu.data);
        pools.v_scale = reinterpret_cast<const uint16_t *>(values.scale.gpu.data);
    }

    // 0/1 exercise edge widths and missing pages. 2/3 are full active
    // sparse blocks with compact and permuted resident-page mappings.
    void configure(int kind) {
        std::fill(table.cpu.begin(), table.cpu.end(), -1);
        std::fill(ids.cpu.begin(), ids.cpu.end(), -1);
        constexpr int lengths[] = {0, 1, 3, 31, 32, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 2050, 2051};
        for (int r = 0; r < n; ++r) {
            const int w = kind < 2 ? lengths[(seq * n + r + 8 * kind) % 16] : Cap;
            step.cpu[r * kStepCount + kStepWidth] = w;
            for (int j = 0; j < w; ++j) {
                const int block = j / 4;
                // Sorted unique pages within each query, overlap across rows.
                const int page = 15 * block + (seq + ((block + r) % 5)) % 14;
                ids.cpu[r * Cap + j] = page * 4 + j % 4;
                if (kind == 1 && (block == 1 || block % 23 == 12))
                    continue;
                const int ordinal = block * 5 + (page + 14 - seq) % 14;
                const int physical = kind == 2 ? ordinal : (ordinal * 2137 + 17 * seq) % Resident;
                require(physical < Resident, "page overflow");
                table.cpu[page] = physical;
            }
        }
        table.send();
        ids.send();
        step.send();
    }

    template <int Mask> void enqueue() {
        auto *x = query.gpu.data;
        auto *pages = ids.gpu.data;
        auto *s = step.gpu.data;
        auto *scratch = partial.ptr();
        auto *y = result.ptr();
        const auto p = pools;
        const auto sh = shape;
        if constexpr (Mask < 0) {
            qsa_decode_attn_batch(x, p, pages, s, Cap, sh, scratch, y, n, &q);
        } else {
            const int chunks = (Cap + CHUNK - 1) / CHUNK;
            const long long stride = qsa_decode_attn_scratch_floats(Cap, sh);
            auto *m = scratch + size_t(chunks) * sh.n_head * HD;
            auto *l = m + size_t(chunks) * sh.n_head;
            const float scale = 1.f / std::sqrt(float(HD));
            q.parallel_for(sycl::nd_range<3>({size_t(n), size_t(sh.n_head_kv), size_t(chunks * THREADS)},
                                             {1, 1, THREADS}),
                           [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                chunk_vector_codes_kernel<4, Mask>(x, p, pages, s, sh.n_head_kv, sh.page_size, scale,
                                                    scratch, m, l, chunks, Cap, stride);
            });
            q.parallel_for(sycl::nd_range<3>({1, size_t(n), size_t(sh.n_head * THREADS)}, {1, 1, THREADS}),
                           [=](sycl::nd_item<3>) {
                attn_merge_active_kernel(scratch, m, l, chunks, y, stride, s);
            });
        }
    }

    void reference(int r, int h) const {
        std::array<double, HD> sum{};
        double denom = 0;
        const int base = (r * Heads + h) * HD;
        for (int i = 0; i < step.cpu[r * kStepCount + kStepWidth]; ++i) {
            const int u = ids.cpu[r * Cap + i];
            const int p = table.cpu[u / 4];
            if (p < 0)
                continue;
            const int row = (p * KV + h / G) * 4 + u % 4;
            double dot = 0;
            for (int j = 0; j < HD; ++j)
                dot += query.cpu[base + j] * keys.at(row, j);
            const double prob = std::exp(dot / std::sqrt(double(HD)));
            denom += prob;
            for (int j = 0; j < HD; ++j)
                sum[j] += prob * values.at(row, j);
        }
        for (int j = 0; j < HD; ++j) {
            const double expected = denom > 0 ? sum[j] / denom : 0.;
            require(std::abs(result.gold[base + j] - expected) <= 4e-6, "FP64 reference");
        }
    }

    void check(U8 byte, bool base) {
        // The linked kernel intentionally does not write the vector part of
        // empty chunks. Normalize those only after checking every poison byte.
        const float *v = partial.pull(byte);
        for (int r = 0; r < n; ++r) {
            const int w = step.cpu[r * kStepCount + kStepWidth];
            for (int j = 0; j < Stride; ++j) {
                int i = r * Stride + j;
                const bool empty = j < Dense && ((j / HD / G) % Chunks) * CHUNK >= w;
                if (empty || j >= Dense + 2 * Stats) {
                    const U8 *p = reinterpret_cast<const U8 *>(v + i);
                    for (int d = 0; d < 4; ++d)
                        require(p[d] == byte, "unused scratch changed");
                    continue;
                }
                if (!std::isfinite(v[i]) || (!base && std::memcmp(&v[i], &partial.gold[i], 4))) {
                    std::fprintf(stderr, "partial %d %d %d %.10g %.10g\n", seq, r, j,
                                 partial.gold[i], v[i]);
                    throw std::runtime_error("QSA scratch");
                }
                if (base)
                    partial.gold[i] = v[i];
            }
        }
        result.exact(byte, base, "QSA output");
        if (base) {
            reference(0, seq % G);
            reference(n - 1, Heads - 1 - seq % G);
        }
    }
};

struct Bench {
    sycl::queue &q;
    int n;
    std::vector<std::unique_ptr<Case>> layers;
    std::vector<Graph> graphs;
    template <int Mask> void add() {
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        for (auto &layer : layers)
            layer->enqueue<Mask>();
        g.end_recording();
        graphs.push_back(g.finalize());
        if constexpr (Mask < 7)
            add<Mask + 1>();
    }
    Bench(sycl::queue &queue, int rows) : q(queue), n(rows) {
        for (int l = 0; l < Layers; ++l)
            layers.emplace_back(std::make_unique<Case>(q, n, l));
        add<-1>();
    }
    void verify(int kind) {
        for (auto &l : layers)
            l->configure(kind);
        for (int i = 0; i < int(graphs.size()); ++i) {
            U8 byte = i == 0 ? 0xff : 0xfe;
            for (auto &l : layers) {
                l->result.fill(byte);
                l->partial.fill(byte);
            }
            q.ext_oneapi_graph(graphs[i]);
            q.wait_and_throw();
            for (auto &l : layers) {
                try {
                    l->check(byte, i == 0);
                } catch (...) {
                    std::fprintf(stderr, "failed width %d kind %d arm %d layer %d\n", n, kind, i - 1, l->seq);
                    throw;
                }
            }
        }
        std::printf("equal %d %d %zu %d %d %d\n", n, kind, graphs.size(), Layers, Stride, Width);
        std::fflush(stdout);
    }
    void time(int kind) {
        verify(kind);
        const int n = int(graphs.size());
        for (int rep = 0; rep < 2; ++rep)
            for (int rev = 0; rev < 2; ++rev)
                for (int a = 0; a < n; ++a)
                    for (int col = 0; col < n; ++col) {
                        int i = (a + col) % n;
                        if (rev)
                            i = n - 1 - i;
                        auto &g = graphs[i];
                        q.ext_oneapi_graph(g);
                        q.wait_and_throw();
                        const auto t0 = Stamp::now();
                        for (int batch = 0; batch < Launches; ++batch)
                            q.ext_oneapi_graph(g);
                        q.wait_and_throw();
                        const auto t1 = Stamp::now();
                        std::printf("batch %d %d %d %d %d %d %d %ld %ld %ld %ld %ld\n", 10 * this->n + kind, rep, rev, a,
                                    col, i - 1, Launches, long(t1.ns - t0.ns), long(t1.user - t0.user),
                                    long(t1.sys - t0.sys), long(t1.nv - t0.nv), long(t1.ni - t0.ni));
                    }
        verify(kind);
    }
};
static void levels(sycl::queue &q) {
    Data<U32> bits(q, 4096);
    auto *result = bits.gpu.data;
    q.memset(result, 0xff, 4096 * sizeof(U32));
    q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {
        const int n = i[0];
        const float x = table_code(n & 15) * table_scale(n >> 4);
        result[n] = sycl::bit_cast<uint32_t>(x);
    });
    q.memcpy(bits.cpu.data(), result, 4096 * sizeof(U32)).wait_and_throw();
    constexpr int mag[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int n = 0; n < 4096; ++n) {
        const int u = n >> 4;
        const double scale = u < 127 ? std::ldexp(double((u & 7) + (u < 8 ? 0 : 8)), std::max(1, u >> 3) - 11) : 0;
        const float x = float(((n & 8) ? -1 : 1) * mag[n & 7] * scale);
        require(!std::memcmp(&bits.cpu[n], &x, 4), "NVFP4 conversion");
    }
    std::printf("NVFP4 4096\n");
}
static int run() {
    require(!std::getenv("STRATA_SYCL_QSA_CHUNK_DOWN") &&
                !std::getenv("STRATA_SYCL_QSA_VALUE8_K8_VEC") &&
                !std::getenv("STRATA_PRIVATE_B60_DECODE_LAYOUT"), "unexpected kernel override");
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
    require(q.get_device().get_info<sycl::info::device::local_mem_size>() >= 16384 &&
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
    levels(q);
    for (int width : {2, 3, 1, 4}) {
        Bench bench(q, width);
        bench.verify(0);
        bench.verify(1);
        bench.time(2);
        bench.time(3);
    }
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::vector_decode

int main() {
    try {
        return row_tg::vector_decode::run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "attention trial failed: %s\n", error.what());
        return 1;
    }
}
