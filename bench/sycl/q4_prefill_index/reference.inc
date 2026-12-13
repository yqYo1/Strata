// SPDX-License-Identifier: MIT
// Component-only reference to the SYCL operation used by layer-major prefill.
namespace prefill_score_test {
using Clock = std::chrono::steady_clock;
using namespace strata::kernels;

struct Shape {
    int cells, context, queries;
    bool rounded = false;
    bool ordinal = false;
};

void original(sycl::queue& q, int tile, int active, int stride,
              const int32_t* steps, const float* pooled, const float* queries, const float* dead,
              float* scratch, float* scores) {
    constexpr int nq = 256;
    for (int first = 0; first < active; first += tile) {
        const int blocks = std::min(tile, active - first);
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, int64_t(blocks), int64_t(nq * 4), int64_t(128),
            1.0f, pooled + size_t(first) * 128, int64_t(128), queries, int64_t(128), 0.0f, scratch,
            int64_t(tile));
        qsa_block_scores_reduce(scratch, tile, first, blocks, dead, queries, steps, nq, stride, scores, &q);
    }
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
        if (s.ordinal) {
            // Reserve the last two coordinates for an exact monotone term.
            // The other three heads still probe dense, signed dot products.
            check(!s.rounded && active <= 262145, "ordinal extent");
            for (int r = 0; r < period; ++r)
                basis[r * 128 + 126] = basis[r * 128 + 127] = 0.f;
            for (int qi = 0; qi < s.queries; ++qi) {
                auto* p = queries.data() + qi * 512;
                std::fill_n(p, qi == 0 ? 512 : 128, 0.f);
                p[126] = p[127] = 1.f;
                for (int h = 1; h < 4; ++h) p[h * 128 + 126] = p[h * 128 + 127] = 0.f;
            }
        }
        for (int b = 0; b < active; ++b) {
            auto* row = keys.data() + size_t(b) * 128;
            std::copy_n(basis.data() + 128 * (b % period), 128, row);
            if (s.ordinal) {
                row[126] = float(b % 1024) / 1024;
                row[127] = float(b / 1024);
            }
        }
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
            for (int b = 0; b < bid; ++b)
                ref[b] = table[b % period] + (s.ordinal ? float(b) / 1024 : 0.f);
            ref[bid] = calc(dead.data()) + (n % 4 ? 1e9f : 0.0f);
        }
    }
};
}  // namespace prefill_score_test
