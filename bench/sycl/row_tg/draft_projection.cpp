// Serial TG component. Inputs are deterministic and disjoint by invocation.
// Compare actual linked DFlash2 projection dispatches on one in-order queue.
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

#include "draft_split.hpp"
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::draft_projection {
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
static float factor(U32 seq, int i) {
    return float(4 + (noise(seq * 8191u + i) & 2047u)) * (1.f / 65536.f);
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

enum class Stage { context, gate, down, other };
static void verify_pack(const std::vector<uint8_t> &raw, const std::vector<uint8_t> &packed, int rows,
                        int cols) {
    if (raw.size() != packed.size())
        throw std::logic_error("payload");
    const size_t blocks = size_t(cols) / 32;
    const size_t planes = raw.size() / 18;
    const uint8_t *scales = packed.data() + planes * 16;
    for (size_t tile = 0; tile < planes / 16; ++tile) {
        for (size_t i = 0; i < 16; ++i) {
            const size_t original = (16 * (tile / blocks) + i) * blocks + tile % blocks;
            if (original >= planes || original / blocks >= size_t(rows))
                throw std::logic_error("inverse bound");
            const uint8_t *source = raw.data() + original * 18;
            if (std::memcmp(source, scales + 2 * (16 * tile + i), 2))
                throw std::logic_error("inverse half");
            for (size_t j = 0; j < 32; ++j) {
                size_t lane = (j / 8) * 16 + i;
                size_t address = tile * 256 + lane * 4 + (j / 2) % 4;
                int coded = (packed[address] >> (4 * (j % 2))) & 15;
                int actual = coded >= 8 ? coded - 16 : coded;
                int expected = ((source[2 + j % 16] >> (4 * (j / 16))) & 15) - 8;
                if (actual != expected)
                    throw std::logic_error("inverse code");
            }
        }
    }
}
struct Matrix {
    int rows;
    Array<U8> tiled;
    std::unique_ptr<Array<U8>> alternative;
    Array<float> out;
    std::vector<U32> target;
    static constexpr int guard = 32;
    // Host interpretation of the original raw GGUF Q4_0 block. Match the
    // production half-block FP32 FMA chains, then the XOR16..XOR1 sum.
    // No reference to tiled device addressing or DP4A packing.
    static float cell(const U8 *row, int k, const int8_t *x, const float *dx) {
        float v[32] = {};
        for (int b = 0; b < k / 32; ++b) {
            const auto *raw = row + 18 * b;
            sycl::half sc = std::bit_cast<sycl::half>(uint16_t(raw[0] + 256 * raw[1]));
            float d = float(sc) * dx[b];
            for (int h = 0; h < 2; ++h) {
                int isum = 0;
                for (int j = 0; j < 16; ++j)
                    isum += ((int(raw[2 + j] >> (4 * h)) & 15) - 8) * x[32 * b + 16 * h + j];
                float &y = v[2 * (b % 16) + h];
                y = std::fma(d, float(isum), y);
            }
        }
        for (int s = 16; s > 0; s >>= 1)
            for (int j = 0; j < s; ++j)
                v[j] += v[j + s];
        return v[0];
    }

    Matrix(sycl::queue &q, U32 seq, int r, int k, int nc, bool heavy, const std::vector<int8_t> &x,
           const std::vector<float> &dx)
        : rows(r), tiled(q, size_t(k) * r / 32 * 18), out(q, size_t(r) * nc + guard * 2) {
        std::vector<U8> raw(tiled.size);
        for (int b = 0; b < r * (k / 32); ++b) {
            U32 s = noise(9731173u * seq + b);
            uint16_t bits = uint16_t((s & 0x8000u) | ((5 + ((s >> 21) % 8)) << 10) | (s & 1023u));
            raw[18 * b] = U8(bits);
            raw[18 * b + 1] = U8(bits >> 8);
            for (int j = 0; j < 16; ++j)
                raw[18 * b + 2 + j] = U8(noise(s + j) >> 17);
        }
        Array<U8> tmp(q, raw.size());
        tmp.upload(raw);
        native::df2_q4_tile(tmp.data, tiled.data, tiled.data + size_t(r) * k / 2, k, int64_t(r) * k / 32,
                            &q);
        q.wait_and_throw();
        if (heavy) {
            alternative = std::make_unique<Array<U8>>(q, raw.size());
            alternative->upload(split_pack(raw, r, k));
            std::vector<U8> back(raw.size());
            q.memcpy(back.data(), alternative->data, raw.size()).wait_and_throw();
            verify_pack(raw, back, r, k);
        }
        // Exact reference for independently selected full rows in each of
        // the first, middle and final eight-row groups. All columns.
        for (int c = 0; c < nc; ++c)
            for (int base : {0, r / 2, r - 8})
                for (int j = 0; j < 8; ++j) {
                    float value = cell(raw.data() + size_t(base + j) * (k / 32) * 18, k, x.data() + c * k,
                                       dx.data() + c * (k / 32));
                    require(std::isfinite(value), "nonfinite reference");
                    observed.push_back(c * r + base + j);
                    expected.push_back(std::bit_cast<U32>(value));
                }
    }
    std::vector<int> observed;
    std::vector<U32> expected;
    void compare(bool baseline) {
        std::vector<U32> values(out.size);
        out.q.memcpy(values.data(), out.data, out.size * sizeof(float)).wait_and_throw();
        for (size_t i = 0; i < out.size; ++i) {
            bool data = i >= guard && i < out.size - guard;
            require(data ? std::isfinite(std::bit_cast<float>(values[i])) : values[i] == 0xffffffffu,
                    "output sentinel or nonfinite");
        }
        for (size_t j = 0; j < observed.size(); ++j)
            require(values[guard + observed[j]] == expected[j], "independent reference mismatch");
        if (baseline)
            target = std::move(values);
        else
            require(values == target, "changed projection bits");
    }
};

struct Call {
    Stage stage;
    int in, n;
    Array<int8_t> input;
    Array<float> scale;
    std::vector<std::unique_ptr<Matrix>> mats;
    Call(sycl::queue &q, int seq, Stage s, int k, int nc, std::initializer_list<int> shapes)
        : stage(s), in(k), n(nc), input(q, k * nc), scale(q, k * nc / 32) {
        // Use the linked quantizer, outside the timed region. One block
        // per row is all zero. Every other block has a signed extremum.
        // The remaining values are exact multiples of a scale with at
        // most twelve significant bits, well within FP32 at 127*d.
        std::vector<int8_t> x(input.size);
        std::vector<float> dx(scale.size), values(input.size);
        for (int i = 0; i < int(dx.size()); ++i) {
            int peak = int(noise(seq * 2137711u + i) % 32u);
            float d = i % (k / 32) == 0 ? 0.f : factor(seq, i);
            for (int j = 0; j < 32; ++j) {
                int a = j == peak ? ((i & 1) ? -127 : 127) : code(seq, 32 * i + j);
                x[32 * i + j] = int8_t(d == 0 ? 0 : a);
                values[32 * i + j] = a * d;
            }
        }
        Array<float> fp(q, values.size());
        fp.upload(values);
        q.memset(input.data, 128, input.size);
        q.memset(scale.data, 255, scale.size * sizeof(float));
        native::df2_quant_rows(fp.data, k, nc, input.data, scale.data, &q);
        std::vector<int8_t> observed(x.size());
        q.memcpy(observed.data(), input.data, input.size);
        q.memcpy(dx.data(), scale.data, scale.size * sizeof(float)).wait_and_throw();
        require(observed == x, "activation codes");
        for (int i = 0; i < int(dx.size()); ++i) {
            float d = i % (k / 32) == 0 ? 0.f : factor(seq, i);
            // Device float division may be approximate. Preserve the
            // actual producer bits in the independent projection oracle.
            int64_t diff = int64_t(std::bit_cast<U32>(dx[i])) - std::bit_cast<U32>(d);
            require(std::isfinite(dx[i]) && std::abs(diff) <= (d == 0 ? 0 : 3), "activation scales");
        }
        for (int r : shapes) {
            require(k % 512 == 0 && r % 16 == 0 && r >= 256 && nc >= 1 && nc <= 8 && mats.size() < 3,
                    "shape");
            mats.push_back(std::make_unique<Matrix>(q, 3 * seq + mats.size(), r, k, nc,
                                                    stage == Stage::gate || stage == Stage::down, x, dx));
        }
    }
    void launch(sycl::queue &q, int gate, int down) const {
        if ((stage == Stage::gate && gate) || (stage == Stage::down && down)) {
            require(n == 8, "eight fixed draft rows");
            Pair pairs[2]{};
            for (size_t i = 0; i < mats.size(); ++i) {
                const auto &m = *mats[i];
                require(i < 2 && m.alternative && mats.front()->rows == m.rows, "split shape");
                pairs[i] = {m.alternative->data, m.out.data + Matrix::guard};
            }
            if (stage == Stage::gate && in == 2048)
                draft_split<2048>(q, pairs[0], pairs[1], mats[0]->rows, int(mats.size()), input.data,
                                  scale.data);
            else if (stage == Stage::down && in == 6144)
                draft_split<6144>(q, pairs[0], pairs[1], mats[0]->rows, int(mats.size()), input.data,
                                  scale.data);
            else
                throw std::logic_error("split stage");
            return;
        }
        native::Df2Mat parts[3]{};
        for (int i = 0; i < int(mats.size()); ++i) {
            const Matrix &m = *mats[i];
            parts[i] = {m.tiled.data, m.out.data + Matrix::guard, m.rows, true};
        }
        native::df2_gemm_variant(stage == Stage::gate ? gate : stage == Stage::down ? down : 0);
        native::df2_gemm(parts, int(mats.size()), input.data, scale.data, in, n, &q);
    }
};

struct Block {
    sycl::queue &q;
    std::vector<std::unique_ptr<Call>> calls;
    void add(Stage s, int k, int n, std::initializer_list<int> shapes) {
        calls.push_back(std::make_unique<Call>(q, int(calls.size() + 1), s, k, n, shapes));
    }
    Block(sycl::queue &queue, int advance) : q(queue) {
        // Prefix activation projections for a single ring advance.
        // Masked draft queries always have eight rows, selector has seven.
        add(Stage::context, 10240, advance, {2048});
        for (int l = 0; l < 5; ++l)
            add(Stage::context, 2048, advance, {256, 256});
        for (int l = 0; l < 5; ++l) {
            add(Stage::other, 2048, 8, {512});
            add(Stage::other, 2048, 8, {2048, 256, 256});
            add(Stage::other, 2048, 8, {2048});
            add(Stage::other, 2048, 8, {512});
            add(Stage::gate, 2048, 8, {6144, 6144});
            add(Stage::down, 6144, 8, {2048});
        }
        add(Stage::other, 2048, 7, {256});
        size_t bytes = 0, heavy = 0, parts = 0, observed = 0, values = 0;
        for (auto &op : calls)
            for (auto &mat : op->mats) {
                ++parts;
                bytes += mat->tiled.size;
                if (op->stage == Stage::gate || op->stage == Stage::down)
                    heavy += mat->tiled.size;
                observed += mat->expected.size();
                values += mat->rows * op->n;
            }
        require(calls.size() == 37 && parts == 57 && bytes == 153649152 && heavy == 106168320,
                "projection coverage");
        std::printf("coverage %d %zu %zu %zu %zu %zu %zu\n", advance, calls.size(), parts, bytes, heavy,
                    observed, values);
    }
};
struct Policy {
    int gate, down;
};
using Graph = sx::command_graph<sx::graph_state::executable>;
static Graph capture(Block &b, Policy policy) {
    sx::command_graph<sx::graph_state::modifiable> g(b.q.get_context(), b.q.get_device());
    g.begin_recording(b.q);
    for (auto &op : b.calls)
        op->launch(b.q, policy.gate, policy.down);
    g.end_recording();
    native::df2_gemm_variant(0);
    return g.finalize();
}
static void check_run(Block &b, Graph &graph, bool reference) {
    for (auto &op : b.calls)
        for (auto &mat : op->mats)
            b.q.memset(mat->out.data, 255, mat->out.size * sizeof(float));
    b.q.ext_oneapi_graph(graph);
    b.q.wait_and_throw();
    for (auto &op : b.calls)
        for (auto &mat : op->mats)
            mat->compare(reference);
}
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

static void probe(sycl::queue &q, int advance) {
    Block b(q, advance);
    std::vector<Policy> cases{{0, 0}};
    for (int v : {1}) {
        cases.push_back({v, 0});
        cases.push_back({0, v});
        cases.push_back({v, v});
    }
    std::vector<Graph> graphs;
    graphs.reserve(cases.size());
    for (const auto cfg : cases) {
        auto &graph = graphs.emplace_back(capture(b, cfg));
        check_run(b, graph, graphs.size() == 1);
    }
    std::printf("equal %d %zu\n", advance, graphs.size());
    const int n = int(graphs.size());
    // Every variant in each position once per direction. Avoid timing the
    // first post-verify USM writes or first graph submission.
    for (int repeat = 0; repeat < 4; ++repeat)
        for (int reverse = 0; reverse < 2; ++reverse) {
            for (int s = 0; s < n; ++s)
                for (int p = 0; p < n; ++p) {
                    const int row = reverse ? n - 1 - s : s;
                    const int col = reverse ? n - 1 - p : p;
                    int j = (row + col) % n;
                    auto &graph = graphs[j];
                    q.ext_oneapi_graph(graph);
                    q.wait_and_throw();
                    auto start = Stamp::now();
                    for (int inner = 0; inner < 16; ++inner)
                        q.ext_oneapi_graph(graph);
                    q.wait_and_throw();
                    auto stop = Stamp::now();
                    std::printf("group %d %d %d %d %d %d %d %ld %ld %ld %ld %ld\n", advance, repeat,
                                reverse, row, col, cases[j].gate, cases[j].down, long(stop.ns - start.ns),
                                long(stop.user - start.user), long(stop.sys - start.sys),
                                long(stop.nv - start.nv), long(stop.ni - start.ni));
                }
            std::fflush(stdout);
        }
    for (auto &graph : graphs)
        check_run(b, graph, false);
    std::printf("recheck %d %zu\n", advance, graphs.size());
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
    for (int advance : {2, 8, 1})
        probe(q, advance);
    q.wait_and_throw();
    return 0;
}
} // namespace row_tg::draft_projection

int main() {
    try {
        return row_tg::draft_projection::run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "projection trial failed: %s\n", error.what());
        return 1;
    }
}
