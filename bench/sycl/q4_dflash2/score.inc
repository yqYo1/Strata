// SPDX-License-Identifier: MIT
// Included by the private prefill component executable only.
namespace prefill_score_test {
using Clock = std::chrono::steady_clock;
using namespace strata::kernels;

struct Shape {
    int cells, context, queries;
    bool rounded = false;
};

// The last query has 'cells' KV entries, and the first has cells - queries + 1.
// The last (partial or absent) block uses a special key, even on a block boundary.
struct Plan {
    int tile;
    bool output, split;
};

Plan plan(int mode, int base) {
    const int tile[] = {base, (base / 128) * 128, 4096, base, 8192};
    return {tile[mode % 5], mode % 5 >= 3, mode >= 5};
}

// All of these blocks are strictly below the smallest completed-block count.
// Apply the four rectifiers in the same order as qsa_block_scores_reduce.
void reduce_full(sycl::queue& queue, const float* dots, int ld, int first, int blocks,
                 int queries, int stride, float* scores) {
    queue.parallel_for(sycl::range<2>(size_t(queries), size_t(blocks)), [=](sycl::id<2> id) {
        const size_t pos = id[0] * 4 * ld + id[1];
        float sum = 0;
        for (int h = 0; h < 4; ++h) {
            const float v = dots[pos + size_t(h) * ld];
            sum += v > 0.f ? v : 0.f;
        }
        scores[id[0] * stride + first + id[1]] = sum;
    });
}

// Each arm uses the same oneMKL overload, operand order and device allocations.
int score(sycl::queue& q, const Plan p, int active, int min_bid, int nq, int stride,
          const int32_t* steps, const float* pooled, const float* queries, const float* dead,
          float* scratch, float* output, float* scores) {
    float* dots = p.output ? output : scratch;
    int full = 0;
    for (int first = 0; first < active; first += p.tile) {
        const int blocks = std::min(p.tile, active - first);
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, int64_t(blocks), int64_t(nq * 4), int64_t(128),
            1.0f, pooled + size_t(first) * 128, int64_t(128), queries, int64_t(128), 0.0f, dots, int64_t(p.tile));
        if (p.split && first + blocks <= min_bid) {
            reduce_full(q, dots, p.tile, first, blocks, nq, stride, scores);
            ++full;
        } else {
            qsa_block_scores_reduce(dots, p.tile, first, blocks, dead, queries, steps, nq, stride, scores, &q);
        }
    }
    return full;
}

// The dyadic dataset has an exact FP32 dot product regardless of reduction order.
// For the second dataset also compare non-dyadic inputs to the original route.
constexpr int period = 257;
struct Data {
    static constexpr float untouched = -12345.0f;
    std::vector<float> keys, queries, dead, reference;
    std::vector<int32_t> steps;

    Data(Shape s, int active, int stride)
        : keys(size_t(active) * 128), queries(size_t(s.queries) * 512),
          dead(128), reference(size_t(stride) * s.queries, untouched), steps(s.queries * kStepCount) {
        uint32_t rng = 0xcab43107;
        auto fill = [&](std::vector<float>& v) {
            for (auto& a : v) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                a = (int(rng % 31) - 15) / (s.rounded ? 29.0f : 32.0f);
            }
        };
        fill(queries);
        fill(dead);
        std::vector<float> basis(128 * period);
        fill(basis);
        std::fill_n(basis.data(), 128, 0.0f);
        for (int b = 0; b < active; ++b)
            std::copy_n(basis.data() + 128 * (b % period), 128, keys.data() + size_t(b) * 128);
        for (int qi = 0; qi < s.queries; ++qi) {
            const int n = s.cells - s.queries + 1 + qi, bid = n / 4;
            auto* step = steps.data() + qi * kStepCount;
            step[kStepPos] = n - 1;
            step[kStepNKv] = n;
            step[kStepNBid] = bid;
            step[kStepWidth] = std::min(n, 2051);
            auto calc = [&](const float* key) {
                double sum = 0;
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int j = 0; j < 128; ++j)
                        dot += double(key[j]) * queries[qi * 512 + h * 128 + j];
                    sum += std::max(dot, 0.0);
                }
                return float(sum);
            };
            std::array<float, period> table;
            for (int i = 0; i < period; ++i) table[i] = calc(basis.data() + i * 128);
            auto* ref = reference.data() + size_t(qi) * stride;
            for (int b = 0; b < bid; ++b) ref[b] = table[b % period];
            ref[bid] = calc(dead.data()) + (n % 4 ? 1e9f : 0.0f);
        }
    }

    void validate(Shape s, const std::vector<float>& got) const {
        check(got.size() == reference.size(), "score extent");
        const float limit = s.rounded ? 0.0001f : 0.f;
        for (size_t i = 0; i < got.size(); ++i)
            if (!std::isfinite(got[i]) || std::abs(got[i] - reference[i]) > limit)
                throw std::runtime_error("wrong score, tail or untouched position " + std::to_string(i));
    }
};

void exercise(ComponentTestQueue& worker, Shape s, bool timed, bool reverse) {
    auto& q = *worker.q;
    const auto g = qsa_real_shapes();
    const int cap = int(qsa_selection_width(kTopkMaxCells, g));
    check(g.n_head == 16 && g.head_dim == 256 && g.idx_dim == 128 && g.idx_n_head == 4 &&
          g.idx_block == 4 && cap == 2051, "geometry");
    const int active = s.cells / 4 + 1, stride = s.context / 4 + 2, nq = s.queries;
    const int min_bid = (s.cells - nq + 1) / 4;
    check(1 <= nq && nq <= 256 && active >= 2048 && s.cells <= s.context &&
          s.context <= 1048576 && active < stride, "shape");
    const size_t temp = size_t(32) * qsa_decode_attn_scratch_floats(cap, g);
    constexpr size_t out = size_t(2048) * 4096;
    const int base = int(std::min<size_t>(8192, temp / size_t(4 * nq)));
    check(nq != 256 || base == 4259, "production score leading dimension");
    const size_t key_count = size_t(active) * 128, query_count = size_t(nq) * 512;
    const size_t step_count = size_t(nq) * kStepCount, result_count = size_t(nq) * stride;
    auto bytes = [](size_t n) { return (n + 256) * sizeof(float); };
    static_assert(sizeof(int32_t) == sizeof(float));
    q4_prefill_screen::AllocationPlan admission(q, {bytes(key_count), bytes(query_count), bytes(128),
        bytes(step_count), bytes(temp), bytes(out), bytes(result_count)}, {});
    Buffer<float> keys(q, key_count), queries(q, query_count), dead(q, 128);
    Buffer<int32_t> steps(q, step_count);
    Buffer<float> scratch(q, temp), output(q, out), scores(q, result_count);
    admission.confirm(7);
    Data data(s, active, stride);
    keys.set(data.keys);
    queries.set(data.queries);
    dead.set(data.dead);
    steps.set(data.steps);
    const auto blank = std::vector<float>(result_count, Data::untouched);
    std::vector<float> original;
    const int passes = timed ? (524288 + active - 1) / active : 1;
    for (int round = timed ? -1 : 0; round < (timed ? 10 : 1); ++round) {
        for (int i = 0; i < 10; ++i) {
            const int k = (i + std::max(0, round)) % 10;
            const int mode = reverse ? 9 - k : k;
            const Plan p = plan(mode, base);
            check(size_t(p.tile) * 4 * nq <= (p.output ? out : temp), "score capacity");
            scores.set(blank);
            worker.drain();
            if (!timed) std::printf("score begin %d\n", mode);
            int full = 0;
            const auto begin = Clock::now();
            for (int repeat = 0; repeat < passes; ++repeat) {
                full += score(q, p, active, min_bid, nq, stride, steps.get(), keys.get(), queries.get(),
                              dead.get(), scratch.get(), output.get(), scores.get());
            }
            worker.drain();
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            if (!timed) std::printf("score end %d\n", mode);
            auto got = scores.read();
            data.validate(s, got);
            if (s.rounded) {
                if (!mode) original = got;
                check(got == original, "non-dyadic score changed");
            }
            if (!timed) {
                check(keys.read() == data.keys && queries.read() == data.queries && dead.read() == data.dead &&
                      steps.read() == data.steps, "score input changed");
                // Both work areas can be overwritten. Check their red zones.
                (void)scratch.read();
                (void)output.read();
            }
            worker.drain();
            std::printf("score cells=%d queries=%d active=%d stride=%d ld=%d output=%d passes=%d "
                        "full=%d round=%d mode=%d us=%.3f\n",
                        s.cells, nq, active, stride, p.tile, int(p.output), passes, full, round, mode, us);
        }
    }
    (void)scratch.read();
    (void)output.read();
    worker.drain();
}

void run(const std::string& action) {
    const bool timed = action == "score-first" || action == "score-second";
    const bool trace = action == "score-trace";
    check(timed || trace || action == "score-check", "score test mode");
    check_component_test_environment(trace);
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order() && worker.q->get_device() ==
          dpct::get_in_order_queue().get_device(), "B570 prefill queue");
    if (timed) {
        auto begin = Clock::now();
        for (int i = 0; i < 10000; ++i) (void)Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - begin).count() / 10000;
        check(ns > 0 && ns < 1000, "score clock overhead");
        std::printf("score timer_ns=%.3f\n", ns);
        for (auto shape : {Shape{32768, 65536, 256}, Shape{131072, 262144, 256},
                           Shape{262144, 262144, 256}, Shape{1048559, 1048576, 256}})
            exercise(worker, shape, true, action == "score-second");
    } else if (trace) {
        exercise(worker, {33343, 65536, 256}, false, false);
    } else {
        for (auto shape : {Shape{8191, 65536, 1}, Shape{16383, 65536, 255},
                           Shape{16896, 65536, 256}, Shape{17036, 65536, 256},
                           Shape{33184, 65536, 256, true}, Shape{262127, 262144, 256, true},
                           Shape{1048576, 1048576, 256}})
            exercise(worker, shape, false, false);
    }
    worker.drain();
    std::printf("prefill score PASS %s\n", action.c_str());
}
}  // namespace prefill_score_test
