// SPDX-License-Identifier: MIT
// The included selector is the exact Niko SYCL B translation unit.
#include "qsa_select.dp.cpp"
#include "strata/core/layout.hpp"
#include "q4_prefill_admission.hpp"
#include "index_xmx.hpp"
#include <oneapi/mkl.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

template<class E> std::vector<E> readback(sycl::queue& q, const E* p, size_t n) {
    std::vector<E> result(n);
    q.memcpy(result.data(), p, n * sizeof(E)).wait_and_throw();
    return result;
}

template<class E> class Buffer {
    sycl::queue& q;
    size_t size;
    E* base;
    static constexpr int border = 128;
public:
    Buffer(sycl::queue& queue, size_t n) : q(queue), size(n), base(sycl::malloc_device<E>(n + 2 * border, q)) {
        if (!base) throw std::bad_alloc();
        try {
            q.memset(base, 0xa5, (size + border * 2) * sizeof(E)).wait_and_throw();
        } catch (...) {
            q.wait();
            sycl::free(base, q);
            throw;
        }
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(base, q); }
    E* get() { return base + border; }
    void set(const std::vector<E>& x) {
        check(x.size() == size, "host fixture size");
        q.memcpy(get(), x.data(), size * sizeof(E)).wait_and_throw();
    }
    std::vector<E> read() {
        auto all = readback(q, base, size + 2 * border);
        auto intact = [](const E* start) {
            auto p = reinterpret_cast<const unsigned char*>(start);
            return std::all_of(p, p + border * sizeof(E), [](unsigned char c) { return c == 0xa5; });
        };
        check(intact(all.data()) && intact(all.data() + border + size), "USM guard");
        return {all.begin() + border, all.end() - border};
    }
};

struct ComponentTestQueue {
    std::shared_ptr<std::atomic<bool>> failed = std::make_shared<std::atomic<bool>>(false);
    sycl::queue ordered{dpct::get_in_order_queue().get_context(), dpct::get_in_order_queue().get_device(),
        [flag = failed](sycl::exception_list errors) noexcept {
            if (errors.size()) flag->store(true);
        }, sycl::property::queue::in_order{}};
    sycl::queue* const q = &ordered;

    ComponentTestQueue() = default;
    ComponentTestQueue(const ComponentTestQueue&) = delete;
    void drain() const {
        q->wait_and_throw();
        check(!failed->load(), "asynchronous prefill score failure");
    }
};

void check_component_test_environment(bool trace) {
    auto setting = [](const char* name, const char* value) {
        const char* p = std::getenv(name);
        check(p && !std::strcmp(p, value), name);
    };
    setting("UR_ENABLE_LAYERS", trace ?
            "UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION" : "UR_LAYER_PARAMETER_VALIDATION");
    setting("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu");
    setting("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1");
    setting("NEOReadDebugKeys", "1");
    setting("EnableDirectSubmission", "0");
    setting("STRATA_SYCL_PREFILL_SAME_QUEUE", "1");
    setting("STRATA_SYCL_VERIFY_NATIVE_CAPTURE", "0");
    setting("STRATA_COPY_ENGINE", "0");
    setting("STRATA_ESIMD_LV", "2");
    setting("SYCL_CACHE_PERSISTENT", "0");
    setting("ZES_ENABLE_SYSMAN", "0");
}

#include "reference.inc"

namespace prefill_index_test {
using namespace strata::kernels;
using prefill_score_test::Data;
using prefill_score_test::Shape;
using prefill_score_test::Clock;
// Full 256-query batches only. The final incomplete span, dead-key row
// and all partial query batches remain on the original FP32 route.
constexpr int boundary = 128;
struct IndexPlan {
    int tile;
    bool xmx, correct, fused;
};
constexpr IndexPlan plans[] = {
    {4096, false, false, false},  // split prefix, oneMKL + current reduction
    {4096, true, false, false},   // XMX high terms, same two-stage output
    {4096, true, true, false},    // include cross terms
    {4096, true, false, true},    // fusion only relative to high terms
    {4096, true, true, true},     // both
    {16384, true, true, true},
    {32768, true, true, true},
};

int index_score(sycl::queue& q, IndexPlan p, int active, int min_bid, int stride,
                const int32_t* steps, const float* pooled, const float* queries, const float* dead,
                float* scratch, size_t temp, uint32_t* workspace, size_t words, float* scores) {
    namespace ix = strata::prefill::index_xmx;
    if (min_bid < boundary || active <= min_bid || active - min_bid > 65 ||
        active > 262145 || stride <= active || stride > 262146 ||
        !q.is_in_order() || !scratch || !steps || !pooled || !queries || !dead || !scores ||
        p.tile < boundary || p.tile > ix::max_tile || p.tile % boundary ||
        (p.fused && !p.xmx) || (p.correct && !p.xmx) || temp < 4096u * ix::heads ||
        (!p.fused && temp < size_t(p.tile) * ix::heads) ||
        (p.xmx && (!workspace || words < size_t(ix::packed_query_words + p.tile * ix::dim))))
        throw std::invalid_argument("Qwen4 prefill index screen geometry");
    const int prefix = (min_bid / boundary) * boundary;
    auto gemm = [&](int a, int count) {
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, int64_t(count), int64_t(ix::heads), int64_t(ix::dim),
            1.0f, pooled + size_t(a) * ix::dim, int64_t(ix::dim), queries, int64_t(ix::dim),
            0.0f, scratch, int64_t(count));
    };
    auto reduce = [&](int a, int count) {
        qsa_block_scores_reduce(scratch, count, a, count, dead, queries, steps,
                                ix::queries, stride, scores, &q);
    };
    if (p.xmx) ix::pack(q, queries, workspace, ix::heads);
    int calls = 0;
    for (int a = 0; a < prefix; a += p.tile) {
        const int n = std::min(p.tile, prefix - a);
        if (!p.xmx) {
            gemm(a, n);
        } else {
            uint32_t* kb = workspace + ix::packed_query_words;
            ix::pack(q, pooled + size_t(a) * ix::dim, kb, n);
            if (p.fused) {
                if (p.correct) ix::product<true, true>(q, workspace, kb, n, a, scores, stride);
                else ix::product<false, true>(q, workspace, kb, n, a, scores, stride);
            } else {
                if (p.correct) ix::product<true, false>(q, workspace, kb, n, a, scratch, n);
                else ix::product<false, false>(q, workspace, kb, n, a, scratch, n);
            }
        }
        if (!p.fused) reduce(a, n);
        ++calls;
    }
    gemm(prefix, active - prefix);
    reduce(prefix, active - prefix);
    return calls;
}

void exercise(ComponentTestQueue& worker, Shape s, bool timed, bool reverse) {
    namespace ix = strata::prefill::index_xmx;
    auto& q = *worker.q;
    const int active = s.cells / 4 + 1, stride = s.context / 4 + 2;
    const int min_bid = (s.cells - ix::queries + 1) / 4;
    const auto g = qsa_real_shapes();
    const int cap = int(qsa_selection_width(kTopkMaxCells, g));
    check(g.n_head == 16 && g.head_dim == 256 && g.idx_dim == ix::dim && g.idx_n_head == 4 &&
          s.queries == ix::queries && g.idx_block == 4 && cap == 2051, "index geometry");
    check(s.cells >= 8191 && s.cells <= s.context && s.context <= 1048576 &&
          active < stride && min_bid >= boundary, "invalid index shape");
    // Production scratch geometry, qsa_decode_attn.dp.cpp, cap 2051.
    const size_t temp = size_t(32) * (((cap + 63) / 64) * g.n_head * (g.head_dim + 2) + 64);
    const int baseline = int(temp / ix::heads);
    const size_t words = ix::packed_query_words + ix::max_tile * ix::dim;
    const size_t nk = size_t(active) * ix::dim, nq = ix::packed_query_words;
    const size_t ns = ix::queries * kStepCount, nr = size_t(ix::queries) * stride;
    const size_t ni = size_t(ix::queries) * cap;
    check(baseline == 4259 && words <= 2048u * 4096, "wrong scratch capacity");
    auto bytes = [](size_t n) { return (n + 256) * sizeof(float); };
    static_assert(sizeof(int32_t) == sizeof(float));
    q4_prefill_screen::AllocationPlan admission(q, {bytes(nk), bytes(nq), bytes(ix::dim),
        bytes(ns), bytes(temp), bytes(words), bytes(nr), bytes(ni)}, {});
    Buffer<float> keys(q, nk), queries(q, nq), dead(q, ix::dim);
    Buffer<int32_t> steps(q, ns);
    Buffer<float> scratch(q, temp);
    Buffer<uint32_t> packed(q, words);
    Buffer<float> scores(q, nr);
    Buffer<int32_t> ids(q, ni);
    admission.confirm(8);
    Data data(s, active, stride);
    keys.set(data.keys);
    queries.set(data.queries);
    dead.set(data.dead);
    steps.set(data.steps);
    const auto blank = std::vector<float>(nr, Data::untouched);
    const int passes = timed ? (524288 + active - 1) / active : 1;
    std::vector<int32_t> ref_ids;
    std::vector<float> split[2];
    constexpr int modes = 2 + int(std::size(plans));
    for (int round = timed ? -1 : 0; round < (timed ? modes : 1); ++round) {
        for (int test = 0; test < modes; ++test) {
            const int i = (test + std::max(0, round)) % modes;
            const int mode = reverse ? modes - 1 - i : i;
            const bool original = mode == 0 || mode == modes - 1;
            const auto p = original ? IndexPlan{mode ? 4096 : baseline, false, false, false} : plans[mode - 1];
            scores.set(blank);
            worker.drain();
            if (!timed) std::printf("index begin %d\n", mode);
            int calls = 0;
            const auto begin = Clock::now();
            for (int repeat = 0; repeat < passes; ++repeat) {
                if (original) {
                    prefill_score_test::original(q, p.tile, active, stride, steps.get(), keys.get(),
                        queries.get(), dead.get(), scratch.get(), scores.get());
                } else {
                    calls += index_score(q, p, active, min_bid, stride, steps.get(), keys.get(), queries.get(),
                                         dead.get(), scratch.get(), temp, packed.get(), words, scores.get());
                }
            }
            worker.drain();
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            if (!timed) std::printf("index end %d\n", mode);
            auto got = scores.read();
            const bool high_only = p.xmx && !p.correct;
            double peak = 0.;
            for (size_t pos = 0; pos < nr; ++pos) {
                const double truth = data.reference[pos], result = got[pos];
                if (!std::isfinite(result) || (truth == Data::untouched ? result != truth : result < 0))
                    throw std::runtime_error("index guard or range " + std::to_string(pos));
                peak = std::max(peak, std::abs(result - truth));
            }
            check(peak <= (s.rounded ? (high_only ? .04 : .0001) : 0.), "index accuracy");
            size_t changed = 0;
            if (!timed) {
                if (mode == 2 || mode == 3) split[p.correct] = got;
                if (p.fused) check(got == split[p.correct], "fusion changed a score");
                q.memset(ids.get(), 0xff, ni * sizeof(int32_t));
                qsa_block_topk(scores.get(), steps.get(), ix::queries, stride, cap, g, ids.get(), &q, active);
                worker.drain();
                auto list = ids.read();
                if (!mode) ref_ids = list;
                for (size_t k = 0; k < ni; ++k) {
                    const int cells = s.cells - ix::queries + 1 + int(k / cap);
                    if (list[k] < 0 || list[k] >= cells || (k % cap && list[k] <= list[k - 1]))
                        throw std::runtime_error("index ordered IDs " + std::to_string(k));
                    changed += ref_ids[k] != list[k];
                }
                check(s.rounded || changed == 0, "exact input changed IDs");
                check(keys.read() == data.keys && queries.read() == data.queries && dead.read() == data.dead &&
                      steps.read() == data.steps, "index input changed");
                (void)packed.read();
                (void)scratch.read();
            }
            worker.drain();
            std::printf("index cells=%d active=%d stride=%d ld=%d calls=%d count=%d round=%d mode=%d "
                        "peak=%.9g changed=%zu us=%.3f\n", s.cells, active, stride, p.tile, calls, passes,
                        round, mode, peak, changed, us);
        }
    }
    (void)packed.read();
    (void)scratch.read();
    worker.drain();
}
void run(const std::string& action) {
    const bool timed = action == "index-first" || action == "index-second";
    const bool trace = action == "index-trace";
    check(timed || trace || action == "index-check", "invalid index action");
    check_component_test_environment(trace);
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order() && worker.q->get_device() ==
          dpct::get_in_order_queue().get_device(), "B570 index queue");
    if (timed) {
        auto begin = Clock::now();
        for (int i = 0; i < 10000; ++i) (void)Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - begin).count() / 10000;
        check(ns > 0 && ns < 1000, "index clock overhead");
        std::printf("index timer_ns=%.3f\n", ns);
        for (auto shape : {Shape{32768, 65536, 256}, Shape{131072, 262144, 256},
                           Shape{262144, 262144, 256}, Shape{1048559, 1048576, 256}})
            exercise(worker, shape, true, action == "index-second");
    } else if (trace) {
        exercise(worker, {33343, 65536, 256}, false, false);
    } else {
        for (auto shape : {Shape{8191, 65536, 256}, Shape{16384, 65536, 256},
                           Shape{16639, 65536, 256}, Shape{16640, 65536, 256},
                           Shape{33184, 65536, 256, true}, Shape{262127, 262144, 256, true},
                           Shape{1048576, 1048576, 256}})
            exercise(worker, shape, false, false);
    }
    worker.drain();
    std::printf("prefill index PASS %s\n", action.c_str());
}
}  // namespace prefill_index_test
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected index action");
        auto& queue = dpct::get_in_order_queue();
        const auto gpu = queue.get_device();
        auto name = gpu.get_info<sycl::info::device::name>();
        check(queue.is_in_order() && name.find("B570") != std::string::npos &&
              gpu.has(sycl::aspect::fp16) && gpu.has(sycl::aspect::usm_device_allocations),
              "expected B570 and device USM");
        check(!strata::kernels::topk_active_turing_device() && !strata::kernels::topk_scan_on() &&
              !std::getenv("STRATA_TOPK_OLD") && !std::getenv("STRATA_TOPK_ACTIVE_ANY"),
              "unexpected selector");
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        std::printf("index device %s\n", name.c_str());
        prefill_index_test::run(argv[1]);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill index failed %s\n", ex.what());
        return 1;
    }
}
