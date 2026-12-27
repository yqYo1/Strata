// Projection-only timing test for Qwen4 TG. The packers generate exact
// integer subranges of the Q8 reference and independent input rows.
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
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <utility>
#include <vector>

namespace sx = sycl::ext::oneapi::experimental;
namespace strata::kernels {
// Direct reference to the pinned G25 tiled projection only.
// Use the registered layout and leave selection out of all timings.
void b60_mtp_q8_multi_soa_probe(const void *, const void *, float *, int, int, int, void *);
} // namespace strata::kernels
namespace row_tg::head {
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

constexpr int N = 248320, K = 2048, blocks = K / 32, lanes = 16, WG = 8;
constexpr size_t guard = 32, tiles = size_t(N / lanes) * blocks;
constexpr int words(int bits) { return 8 + 16 * bits; }
namespace v = sycl::ext::intel::esimd;
using P = v::xmx::dpas_argument_type;
using I = int32_t;
using Scale = v::simd<float, lanes>;

// Six bits split at 16. Both planes use their native DPAS K stride.
// Each packed dword spans four (Q8), eight (Q4) or sixteen (Q2) keys.
template <int bits, int rows>
ESIMD_INLINE v::simd<I, rows * lanes> integer_tile(const U32 *tile, v::simd<I, rows * 8> a) {
    using Product = v::simd<I, rows * lanes>;
    if constexpr (bits == 8) {
        auto w = v::block_load<U32, 128>(tile);
        return v::xmx::dpas<8, rows, I, I, U32, I, P::s8, P::s8>(Product(0), w, a);
    } else {
        auto low = v::block_load<U32, 64>(tile);
        if constexpr (bits == 4) {
            return v::xmx::dpas<8, rows, I, I, U32, I, P::s4, P::s8>(Product(0), low, a);
        } else {
            static_assert(bits == 6);
            auto high = v::block_load<U32, 32>(tile + 64);
            auto upper = v::xmx::dpas<8, rows, I, I, U32, I, P::s2, P::s8>(Product(0), high, a);
            Product scaled = upper * 16;
            return v::xmx::dpas<8, rows, I, I, U32, I, P::u4, P::s8>(scaled, low, a);
        }
    }
}

template <int bits, int rows, bool round_terms = true>
static void project(sycl::queue &q, const U32 *weights, const U32 *acts, float *dst, U32 columns) {
#pragma clang fp contract(off)
    static_assert((rows >= 2 && rows <= 8) && blocks % WG == 0 && N % lanes == 0);
    constexpr int vector_bytes = lanes * sizeof(float);
    constexpr int slm_bytes = WG * rows * vector_bytes;
    // One independent XOR lane per hardware thread, then one output
    // row per reader. No masked token or final partial channel.
    q.parallel_for(sycl::nd_range<1>(WG * (N / lanes), WG), [=](sycl::nd_item<1> idx) SYCL_ESIMD_KERNEL {
        v::slm_init<slm_bytes>();
        const int group = idx.get_group_linear_id();
        const int t = idx.get_local_linear_id();
        v::simd<U32, lanes> channel(group * lanes, 1);
        const auto valid = channel < columns;
        v::simd<float, lanes * rows> partial(0.f);
#pragma unroll 1
        for (int b = t; b < blocks; b += WG) {
            const U32 *strip = weights + words(bits) * (group * blocks + b);
            auto dw = v::block_load<U32, 8>(strip);
            Scale scale = v::convert<float>(dw.template bit_cast_view<sycl::half>().read());
            v::simd<I, 8 * rows> a;
            v::simd<U32, rows> raw;
#pragma unroll
            for (int m = 0; m < rows; ++m) {
                const auto *block = acts + 9 * (m * blocks + b);
                raw[m] = *block;
                auto a_bytes = v::block_load<U32, 8>(block + 1);
                a.template select<8, 1>(8 * m) = a_bytes.template bit_cast_view<I>().read();
            }
            v::simd<float, rows> dx = v::convert<float>(
                raw.template bit_cast_view<sycl::half>().template select<rows, 2>(0).read());
            auto prod = integer_tile<bits, rows>(strip + 8, a);
#pragma unroll
            for (int m = 0; m < rows; ++m) {
                Scale w = scale * float(dx[m]);
                Scale x = v::convert<float>(prod.template select<lanes, 1>(lanes * m).read());
                auto acc = partial.template select<lanes, 1>(lanes * m);
                if constexpr (round_terms) {
                    // Match the native rounding boundary even on a full tile.
                    Scale term = x * w;
                    term.merge(0.f, !valid);
                    acc += term;
                } else {
                    acc += x * w;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < rows; ++m) {
            v::slm_block_store<float, lanes>((t * rows + m) * vector_bytes,
                                             partial.template select<lanes, 1>(m * lanes).read());
        }
        v::barrier();
        if (t < rows) {
            Scale x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int offset = (j * rows + t) * vector_bytes;
                x[j] = v::slm_block_load<float, lanes>(offset) +
                       v::slm_block_load<float, lanes>(offset + 4 * rows * vector_bytes);
            }
            Scale result = (x[0] + x[2]) + (x[1] + x[3]);
            v::block_store<float, lanes>(dst + t * N + group * lanes, result);
        }
    });
}

static uint16_t scale(U32 x) {
    // Mix signed powers of two with fractional mantissas.
    // Scaling and accumulation are ordered separately on each side.
    return uint16_t((x & 0x8000u) | ((7 + ((x >> 16) & 7)) << 10) | ((x & 0x4000u) ? (x & 1023u) : 0u));
}
static float expand(uint16_t h) { return float(std::bit_cast<sycl::half>(h)); }

struct Fixture {
    sycl::queue &q;
    int bits;
    Array<U32> full, thin, input;
    std::vector<U32> activations;
    Fixture(sycl::queue &stream, int precision)
        : q(stream), bits(precision), full(q, words(8) * tiles), thin(q, words(bits) * tiles),
          input(q, 8 * blocks * 9), activations(input.size) {
        require(bits == 4 || bits == 6, "precision");
        std::vector<U32> ref(full.size), alt(thin.size);
        for (U32 n = 0; n < N; ++n) {
            for (int b = 0; b < blocks; ++b) {
                size_t id = (n / lanes) * blocks + b;
                auto *standard = ref.data() + words(8) * id;
                auto *small = alt.data() + words(bits) * id;
                int i = n % lanes;
                U32 d = weight_scale(n, b);
                for (auto *base : {standard, small})
                    base[i / 2] |= d << (16 * (i % 2));
                for (U32 j = 0; j < 32; ++j) {
                    U32 c = U32(weight(n, b, j));
                    standard[8 + i + 16 * (j / 4)] |= (c & 255) << (8 * (j % 4));
                    small[8 + i + 16 * (j / 8)] |= (c & 15) << (4 * (j % 8));
                    if (bits == 6)
                        small[8 + 64 + i + 16 * (j / 16)] |= ((c >> 4) & 3) << (2 * (j % 16));
                }
            }
        }
        for (int m = 0; m < 8; ++m)
            for (int b = 0; b < blocks; ++b) {
                U32 *a = activations.data() + 9 * (m * blocks + b);
                int total = 0;
                for (int j = 0; j < 32; ++j) {
                    int x = act(m, b, j);
                    total += x;
                    a[1 + j / 4] |= (U32(x) & 255) << (8 * (j % 4));
                }
                const auto d = input_scale(m, b);
                uint16_t sum = std::bit_cast<uint16_t>(sycl::half(total * expand(d)));
                a[0] = U32(d) | (U32(sum) << 16);
            }
        full.upload(ref);
        thin.upload(alt);
        input.upload(activations);
        std::printf("weights %d %zu %zu\n", bits, full.size * 4, thin.size * 4);
    }
    uint16_t weight_scale(U32 n, int b) const {
        return (n % 57 == 0 && b == 0) ? 0 : scale(noise(n * blocks + b));
    }
    int weight(U32 n, int b, U32 j) const {
        int half = 1 << (bits - 1);
        if (n < 2)
            return n == 0 ? -half : half - 1;
        return int(noise(n * K + 32 * b + j) & U32(half * 2 - 1)) - half;
    }
    static uint16_t input_scale(int m, int b) {
        return b == m ? 0 : uint16_t(scale(noise(1109u + m * blocks + b)) & 0x7fff);
    }
    static int act(int m, int b, int j) {
        if (b == m)
            return 0;
        if (m < 2 && b == 3)
            return m ? -127 : 127;
        return code(9 + m, 32 * b + j);
    }
    float cell(U32 n, int m, bool fused = false) const {
#pragma clang fp contract(off)
        float p[8]{};
        for (int b = 0; b < blocks; ++b) {
            int sum = 0;
            for (int j = 0; j < 32; ++j)
                sum += act(m, b, j) * weight(n, b, j);
            float factor = expand(input_scale(m, b)) * expand(weight_scale(n, b));
            if (fused)
                p[b % 8] = std::fma(float(sum), factor, p[b % 8]);
            else
                p[b % 8] += sum * factor;
        }
        for (int span = 4; span; span /= 2)
            for (int j = 0; j < span; ++j)
                p[j] += p[j + span];
        return p[0];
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

template <int rows> static Graph record(Fixture &f, int arm, float *out) {
    auto &q = f.q;
    sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
    graph.begin_recording(q);
    if (arm == 0)
        strata::kernels::b60_mtp_q8_multi_soa_probe(f.full.data, f.input.data, out, K, N, rows, &q);
    else if (arm == 1)
        project<8, rows>(q, f.full.data, f.input.data, out, N);
    else if (f.bits == 6)
        project<6, rows>(q, f.thin.data, f.input.data, out, N);
    else
        project<4, rows>(q, f.thin.data, f.input.data, out, N);
    graph.end_recording();
    return graph.finalize();
}

template <int rows> static void probe(Fixture &f) {
    auto &q = f.q;
    Array<float> storage(q, 2 * guard + N * rows);
    std::vector<Graph> graphs;
    std::vector<U32> oracle;
    auto check_run = [&](int arm, bool initial) {
        std::vector<U32> values(storage.size);
        q.memset(storage.data, 255, storage.size * sizeof(float));
        q.ext_oneapi_graph(graphs[arm]);
        q.memcpy(values.data(), storage.data, values.size() * sizeof(U32)).wait_and_throw();
        for (size_t i = 0; i < values.size(); ++i) {
            if (i < guard || i >= storage.size - guard)
                require(values[i] == ~0u, "guard");
            else
                require(std::isfinite(std::bit_cast<float>(values[i])), "nonfinite or missing output");
            if (!initial && values[i] != oracle[i]) {
                std::fprintf(stderr, "mismatch %d %d %d %zu %08x %08x\n", f.bits, rows, arm, i, oracle[i],
                             values[i]);
                throw std::logic_error("head agreement");
            }
        }
        for (int m = 0; m < rows; ++m)
            for (int offset : {0, N / 2, N - 32})
                for (int n = offset; n < offset + 32; ++n)
                    if (auto ref = std::bit_cast<U32>(f.cell(n, m)); ref != values[guard + m * N + n]) {
                        std::fprintf(stderr, "host %d %d %d %d %d %08x %08x\n", f.bits, rows, arm, m, n,
                                     ref, values[guard + m * N + n]);
                        throw std::logic_error("scalar projection");
                    }
        if (initial)
            oracle = std::move(values);
    };
    for (int a = 0; a < 3; ++a) {
        graphs.emplace_back(record<rows>(f, a, storage.data + guard));
        check_run(a, a == 0);
    }
    // Repeat the unmasked expression in isolation. FMA may occur at
    // device compilation even when host contraction is disabled.
    if constexpr (rows == 2) {
        if (f.bits == 6) {
            q.memset(storage.data, 255, storage.size * sizeof(float));
            project<8, rows, false>(q, f.full.data, f.input.data, storage.data + guard, N);
            std::vector<U32> raw(storage.size);
            q.memcpy(raw.data(), storage.data, raw.size() * sizeof(U32)).wait_and_throw();
            int differences = 0;
            for (int m = 0; m < rows; ++m)
                for (int offset : {0, N / 2, N - 32})
                    for (int n = offset; n < offset + 32; ++n) {
                        const size_t id = guard + m * N + n;
                        const U32 fused = std::bit_cast<U32>(f.cell(n, m, true));
                        require(raw[id] == fused, "contracted diagnostic");
                        differences += oracle[id] != fused;
                    }
            for (size_t i = 0; i < guard; ++i)
                require(raw[i] == ~0u && raw[raw.size() - i - 1] == ~0u, "diagnostic guard");
            std::printf("contracted %d 192 %08x %08x\n", differences, oracle[guard + 3], raw[guard + 3]);
            require(oracle[guard + 3] == 0x43fe7923u && raw[guard + 3] == 0x43fe7921u, "witness");
        }
    }
    std::printf("equal %d %d %d %d\n", f.bits, rows, N * rows, 96 * rows);
    for (int rep = 0; rep < 3; ++rep)
        for (int dir = 0; dir < 2; ++dir) {
            for (int u = 0; u < 3; ++u)
                for (int v = 0; v < 3; ++v) {
                    int row = dir ? 2 - u : u, col = dir ? 2 - v : v, arm = (row + col) % 3;
                    auto &graph = graphs[arm];
                    q.ext_oneapi_graph(graph);
                    q.wait_and_throw();
                    const auto begin = Stamp::now();
                    for (int j = 0; j < 8; ++j)
                        q.ext_oneapi_graph(graph);
                    q.wait_and_throw();
                    const auto end = Stamp::now();
                    std::printf("batch %d %d %d %d %d %d %d %ld %ld %ld %ld %ld\n", f.bits, rows, rep, dir,
                                row, col, arm, long(end.ns - begin.ns), long(end.user - begin.user),
                                long(end.sys - begin.sys), long(end.nv - begin.nv),
                                long(end.ni - begin.ni));
                }
            std::fflush(stdout);
        }
    for (int a = 0; a < 3; ++a)
        check_run(a, false);
    std::printf("final %d %d\n", f.bits, rows);
}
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
    auto begin = Stamp::now();
    int64_t last = begin.ns;
    for (int i = 0; i < 8192; ++i) {
        auto now = Stamp::now();
        require(now.ns >= last, "nonmonotonic timer");
        last = now.ns;
    }
    std::printf("timer 8192 %ld\n", long(last - begin.ns));
    require(q.get_device().get_info<sycl::info::device::local_mem_size>() >= 4096, "local memory");
    for (int bits : {6, 4}) {
        Fixture f(q, bits);
        probe<2>(f);
        probe<3>(f);
        probe<4>(f);
        probe<5>(f);
        probe<6>(f);
        probe<7>(f);
        probe<8>(f);
    }
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::head

int main() {
    try {
        return row_tg::head::run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "projection trial failed: %s\n", error.what());
        return 1;
    }
}
