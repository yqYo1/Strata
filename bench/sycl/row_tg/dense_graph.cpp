// Serial TG dense projection graph. Each matrix has its own full-sized
// SoA weights. Do not time host changes or share an output between ops.
#include "dense_tg.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace strata::kernels {
void b60_mtp_q8_multi_soa_probe(const void *, const void *, float *, int, int, int, void *);
}
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::dense_fixture {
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
constexpr int Guard = 16;
constexpr int Out = 665600;
constexpr int Calls = 250;
constexpr int Batch = 4;

// Half and its exact value use the same normal exponent (2^-7).
static U32 scale_bits(U32 id) {
    U32 z = noise(id);
    return id % 31 == 0 ? 0 : (0x2000u | (z & 1023u) | (z & 0x8000u));
}
static float scale(U32 id) {
    U32 h = scale_bits(id);
    float a = h ? float(1024 + (h & 1023u)) / 131072.f : 0.f;
    return h & 0x8000u ? -a : a;
}
static void write_scale(U8 *dst, U32 id) {
    const auto h = scale_bits(id);
    dst[0] = h;
    dst[1] = h >> 8;
}
static int weight(U32 id, int s) {
    return int(noise(id * 127u + s) & 255) - 128;
}
static int activation(U32 id, int s, int pattern) {
    if (pattern)
        return (id % 3 == 0) ? 0 : ((id + s) & 1u) ? -127 : 127;
    return int(noise(id * 131u + s) % 255) - 127;
}
struct Matrix {
    int k, n, offset;
    U32 seed;
    Array<U8> w;
    Matrix(sycl::queue &q, int k_, int n_, int o, U32 serial)
        : k(k_), n(n_), offset(o), seed(524288u * serial), w(q, size_t(n) * k / 32 * 34) {
        std::vector<U8> host(w.size);
        for (int first = 0; first < n; first += 16)
            for (int b = 0; b < k / 32; ++b) {
                U8 *dst = host.data() + (size_t(first / 16) * (k / 32) + b) * 544;
                for (int j = 0; j < 16; ++j) {
                    U32 id = seed + (first + j) * (k / 32) + b;
                    write_scale(dst + j * 2, id);
                    for (int s = 0; s < 32; ++s)
                        dst[32 + (s / 4) * 64 + j * 4 + s % 4] = U8(weight(id, s));
                }
            }
        w.upload(host);
    }
    float oracle(int t, int c, int pattern, U32 in, int order = 0) const {
#pragma clang fp contract(off)
        // Rebuild a scalar answer without reading the packed images.
        float sums[8]{};
        for (int b = 0; b < k / 32; ++b) {
            const U32 wid = seed + c * (k / 32) + b, aid = in + t * (k / 32) + b;
            int dot = 0;
            for (int s = 0; s < 32; ++s)
                dot += weight(wid, s) * activation(aid, s, pattern);
            const float w = scale(wid), a = scale(aid), factor = w * a;
            if (order == 1) {
                sums[b % 8] = std::fma(factor, float(dot), sums[b % 8]);
            } else {
                const float product = order == 2 ? (w * float(dot)) * a :
                                      order == 3 ? (a * float(dot)) * w : factor * float(dot);
                sums[b % 8] = sums[b % 8] + product;
            }
        }
        for (int stride = 4; stride; stride /= 2)
            for (int i = 0; i < stride; ++i)
                sums[i] += sums[i + stride];
        return sums[0];
    }
};
struct Input {
    int k;
    U32 seed;
    Array<U8> a;
    Input(sycl::queue &q, int cols, U32 serial)
        : k(cols), seed(0xa0000000u + 4096 * serial), a(q, size_t(4 * k / 32 * 36)) {}
    void fill(int rows, int pattern) {
        std::vector<U8> host(a.size, 0xff);
        for (int i = 0; i < k / 32 * rows; ++i) {
            U8 *p = host.data() + 36 * i;
            write_scale(p, seed + i);
            // The sum word is unused for symmetric int8 x int8.
            for (int s = 0; s < 32; ++s)
                p[4 + s] = U8(activation(seed + i, s, pattern));
        }
        a.upload(host);
    }
};
struct Model {
    sycl::queue &q;
    Array<float> y;
    std::vector<std::unique_ptr<Matrix>> matrices;
    std::vector<std::unique_ptr<Input>> inputs;
    std::vector<Input *> x;
    int end = Guard;
    explicit Model(sycl::queue &queue) : q(queue), y(q, Out * 4 + Guard * (Calls + 1)) {
        for (int l = 0; l < 40; ++l) {
            if (l % 4 == 3) {
                add(2048, 512);
                add(2048, 512, true);
                add(2048, 8192, true);
            } else {
                add(2048, 8192);
                add(2048, 4096, true);
            }
            add(4096, 2048);
            add(2048, 512);
            add(2048, 512, true);
            add(512, 2048);
        }
        size_t bytes = 0, acts = 0, shared = 0;
        for (auto &m : matrices) {
            bytes += m->w.size;
            acts += m->k / 32 * 36;
        }
        for (auto &a : inputs)
            shared += a->a.size / 4;
        require(matrices.size() == Calls && end == int(y.size) && inputs.size() == 160 &&
                    bytes == 1492910080 && acts == 599040 && shared == 391680,
                "dense inventory");
        std::printf("shapes %zu %zu %zu %zu %zu %d\n", matrices.size(), inputs.size(), bytes, acts, shared, Out);
        std::fflush(stdout);
    }
    void add(int k, int n, bool same = false) {
        if (!same)
            inputs.emplace_back(std::make_unique<Input>(q, k, inputs.size()));
        require(inputs.back()->k == k, "activation shape");
        x.push_back(inputs.back().get());
        matrices.emplace_back(std::make_unique<Matrix>(q, k, n, end, matrices.size()));
        end += 4 * n + Guard;
    }
};
struct Trial {
    Model &model;
    sycl::queue &q;
    int rows;
    std::vector<int> modes;
    std::vector<Graph> graphs;
    std::vector<U32> truth, result;
    explicit Trial(Model &m, int r) : model(m), q(m.q), rows(r), truth(m.y.size), result(m.y.size) {
        require(rows >= 2 && rows <= 4, "width");
        add<-1>();
    }
    template <int Width, bool Fused>
    void both(const Matrix &m, const Matrix &o, U8 *x) {
        float *y0 = model.y.data + m.offset;
        float *y1 = model.y.data + o.offset;
        if constexpr (Fused) {
            dense::pair<Width>(q, m.w.data, o.w.data, x, y0, y1, m.k, m.n, rows);
        } else {
            dense::project<Width ? 4 : 0, Width>(q, m.w.data, x, y0, m.k, m.n, rows);
            dense::project<Width ? 4 : 0, Width>(q, o.w.data, x, y1, o.k, o.n, rows);
        }
    }
    template <int Mask, bool Fused>
    void enqueue(const Matrix &m, const Matrix &o, U8 *x) {
        if constexpr (!(Mask & 4))
            both<0, Fused>(m, o, x);
        else if (rows == 2)
            both<2, Fused>(m, o, x);
        else if (rows == 3)
            both<3, Fused>(m, o, x);
        else
            both<4, Fused>(m, o, x);
    }
    template <int Mask> void add() {
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        int kv = 0, ff = 0, singles = 0, launches = 0;
        for (int i = 0; i < Calls; ++i) {
            const Matrix &m = *model.matrices[i];
            U8 *x = model.x[i]->a.data;
            if constexpr (Mask >= 0) {
                if (m.n == 512) {
                    require(i + 2 < Calls && model.x[i] == model.x[i + 1], "paired activation");
                    const Matrix &o = *model.matrices[i+1], &next = *model.matrices[i+2];
                    require(m.k == 2048 && o.n == 512 && o.k == 2048, "paired shape");
                    if (next.n == 8192) {
                        require(model.x[i] == model.x[i + 2] && next.k == 2048, "QSA order");
                        enqueue<Mask, (Mask & 1) != 0>(m, o, x);
                        ++kv;
                        launches += (Mask & 1) ? 1 : 2;
                    } else {
                        require(model.x[i] != model.x[i + 2] && next.k == 512 && next.n == 2048, "down order");
                        enqueue<Mask, (Mask & 2) != 0>(m, o, x);
                        ++ff;
                        launches += (Mask & 2) ? 1 : 2;
                    }
                    ++i;
                    continue;
                }
            }
            native::b60_mtp_q8_multi_soa_probe(m.w.data, x, model.y.data + m.offset,
                                               m.k, m.n, rows, &q);
            ++singles;
            ++launches;
        }
        g.end_recording();
        if constexpr (Mask == -1)
            require(singles == Calls && launches == Calls && !kv && !ff, "original graph");
        else
            require(kv == 10 && ff == 40 && singles == 150 &&
                    launches == Calls - ((Mask & 1) ? 10 : 0) - ((Mask & 2) ? 40 : 0),
                    "paired coverage");
        graphs.emplace_back(g.finalize());
        modes.push_back(Mask);
        if constexpr (Mask < 7)
            add<Mask + 1>();
    }
    void contraction() {
        using namespace row_tg::dense;
        const Matrix &m = *model.matrices.front();
        const Input &in = *model.inputs.front();
        require(m.n == 8192 && m.k == 2048 && rows == 2, "diagnostic shape");
        const size_t count = rows * m.n;
        q.memset(model.y.data, 0xff, model.y.size * 4);
        issue<16, 64, 0>(q, m.w.data, in.a.data, model.y.data + m.offset, m.n, rows);
        q.memcpy(result.data(), model.y.data, model.y.size * 4).wait_and_throw();
        int differing = 0, vs_w = 0, vs_x = 0, ambiguous = 0;
        for (int j = 0; j < int(model.y.size); ++j) {
            const int idx = j - m.offset;
            if (idx < 0 || size_t(idx) >= count) {
                require(result[j] == 0xffffffffu, "diagnostic guard");
                continue;
            }
            const int row = idx / m.n, c = idx % m.n;
            const U32 old = std::bit_cast<U32>(m.oracle(row, c, 1, in.seed));
            const U32 mad = std::bit_cast<U32>(m.oracle(row, c, 1, in.seed, 1));
            const U32 wfirst = std::bit_cast<U32>(m.oracle(row, c, 1, in.seed, 2));
            const U32 xfirst = std::bit_cast<U32>(m.oracle(row, c, 1, in.seed, 3));
            if (old != truth[j] || mad != result[j])
                std::fprintf(stderr, "contract mismatch %d %d %08x %08x %08x %08x\n",
                             row, c, truth[j], old, result[j], mad);
            require(old == truth[j] && mad == result[j], "contraction hypothesis");
            differing += old != mad;
            vs_w += mad != wfirst;
            vs_x += mad != xfirst;
            ambiguous += mad == wfirst && mad == xfirst && mad != old;
        }
        require(truth[m.offset + 1] == 0x4210ce53u && result[m.offset + 1] == 0x4210ce52u &&
                    differing && vs_w && vs_x, "contraction evidence");
        std::printf("contract %zu %d %d %d %d\n", count, differing, vs_w, vs_x, ambiguous);
        std::fflush(stdout);
    }
    void validate(int pattern) {
        size_t oracle = 0;
        for (auto &in : model.inputs)
            in->fill(rows, pattern);
        for (size_t arm = 0; arm < graphs.size(); ++arm) {
            const U8 poison = arm ? 0xfe : 0xff;
            q.memset(model.y.data, poison, model.y.size * 4);
            q.ext_oneapi_graph(graphs[arm]);
            q.memcpy(result.data(), model.y.data, model.y.size * 4).wait_and_throw();
            int pos = 0;
            auto gap = [&](int to) {
                while (pos < to)
                    require(result[pos++] == U32(poison) * 0x01010101u, "inactive row or guard");
            };
            for (int i = 0; i < Calls; ++i) {
                const auto &m = *model.matrices[i];
                gap(m.offset);
                for (int t = 0; t < rows; ++t) {
                    if (!arm)
                        for (int c : {0, 1, 7, 15, 16, m.n / 2 - 1, m.n / 2, m.n - 2, m.n - 1}) {
                            float f = m.oracle(t, c, pattern, model.x[i]->seed);
                            if (std::bit_cast<U32>(f) != result[pos + c]) {
                                std::fprintf(stderr, "oracle %d %d %d %d %d %08x %08x\n", rows, pattern, i, t, c,
                                             std::bit_cast<U32>(f), result[pos + c]);
                                throw std::runtime_error("independent sum");
                            }
                            ++oracle;
                        }
                    for (int c = 0; c < m.n; ++c, ++pos) {
                        if (!arm) {
                            require((result[pos] & 0x7f800000u) != 0x7f800000u, "nonfinite");
                            truth[pos] = result[pos];
                        } else if (truth[pos] != result[pos]) {
                            std::fprintf(stderr, "differ %d %d %d %d %d %d %08x %08x\n", rows, modes[arm],
                                         pattern, i, t, c, truth[pos], result[pos]);
                            throw std::runtime_error("dense parity");
                        }
                    }
                }
            }
            gap(model.y.size);
            if (rows == 2 && pattern == 1 && !arm)
                contraction();
        }
        std::printf("equal %d %d %zu %d %zu\n", rows, pattern, graphs.size(), rows * Out, oracle);
        std::fflush(stdout);
    }
    void measure() {
        validate(1);
        validate(0);
        int n = int(graphs.size());
        for (int rep = 0; rep < 2; ++rep)
            for (int rev = 0; rev < 2; ++rev) {
                for (int row = 0; row < n; ++row)
                    for (int col = 0; col < n; ++col) {
                        int j = (row + col) % n;
                        if (rev)
                            j = n - 1 - j;
                        q.ext_oneapi_graph(graphs[j]);
                        q.wait_and_throw();
                        const auto t0 = Stamp::now();
                        for (int b = 0; b < Batch; ++b)
                            q.ext_oneapi_graph(graphs[j]);
                        q.wait_and_throw();
                        const auto t1 = Stamp::now();
                        std::printf("batch %d %d %d %d %d %d %d %ld %ld %ld %ld %ld\n", rows, rep, rev,
                                    row, col, modes[j], Batch, long(t1.ns - t0.ns), long(t1.user - t0.user),
                                    long(t1.sys - t0.sys), long(t1.nv - t0.nv), long(t1.ni - t0.ni));
                    }
                std::fflush(stdout);
            }
        validate(0);
    }
};
static int run() {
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
    require(q.get_device().get_info<sycl::info::device::local_mem_size>() >= 8192 &&
                q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 8,
            "SLM or group budget");
    auto begin = Stamp::now();
    int64_t last = begin.ns;
    for (int i = 0; i < 8192; ++i) {
        auto now = Stamp::now();
        require(now.ns >= last, "nonmonotonic timer");
        last = now.ns;
    }
    std::printf("timer 8192 %ld\n", long(last - begin.ns));
    Model m(q);
    for (int rows : {2, 3, 4})
        Trial(m, rows).measure();
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::dense_fixture

int main() {
    try {
        return row_tg::dense_fixture::run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "projection trial failed: %s\n", error.what());
        return 1;
    }
}
