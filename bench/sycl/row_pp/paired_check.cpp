// A small PP-only replay on the unchanged capacity worker's paired NVFP4 object.
#include "strata/kernels/qsa_prompt_attn_esimd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

namespace row_pp::checked_attention {
using namespace strata::kernels;
constexpr int pages = 513, heads = 16, hd = 256, cap = 2051, rows = pages * 2 * 4;
constexpr std::array<int, 8> lengths = {1, 4, 31, 127, 128, 129, 2048, 2051};
constexpr int n = int(lengths.size()), guard = 32;
static void need(bool value, const char *reason) {
    if (!value)
        throw std::runtime_error(reason);
}

template <class T> struct Buffer {
    sycl::queue &queue;
    T *ptr;
    explicit Buffer(sycl::queue &q, const std::vector<T> &host)
        : queue(q), ptr(sycl::malloc_device<T>(host.size(), q)) {
        if (!ptr)
            throw std::bad_alloc();
        q.memcpy(ptr, host.data(), host.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        queue.wait();
        sycl::free(ptr, queue);
    }
};

static int source_row(int page, int kv, int cell) { return (page * 2 + kv) * 4 + cell; }
static int nibble(int row, int col) {
    // V includes signed zero, both tails and both halves of every byte.
    return (row * 7 + col * 5 + (row >> 3) + (col >> 4)) & 15;
}
static int scale_power(int row, int i) { return (row + i) % 4 - 2; }
static int nearest(int numerator, int denominator) {
    const int q = numerator / denominator, r = numerator % denominator;
    return q + int(2 * r > denominator || (2 * r == denominator && (q & 1)));
}
static int test(bool varying) {
    sycl::queue queue(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (auto &e : errors)
                std::rethrow_exception(e);
        },
        sycl::property::queue::in_order{});
    need(queue.is_in_order() && queue.get_backend() == sycl::backend::ext_oneapi_level_zero &&
             queue.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos &&
             queue.get_device().get_info<sycl::info::device::local_mem_size>() >= 16384,
         "queue");
    auto shape = qsa_real_shapes();
    need(shape.n_head == heads && shape.n_head_kv == 2 && shape.head_dim == hd && shape.page_size == 4 &&
             shape.idx_block == 4 && shape.idx_top_k == 2048,
         "shape");

    std::vector<int32_t> pt(pages), ids(n * cap, -1), steps(n * kStepCount);
    std::vector<uint8_t> ks(rows * 16, 56), vs(rows * 16);
    std::vector<int8_t> k(rows * 128), v(rows * 128);
    std::vector<float> query(n * heads * hd), out(query.size() + 2 * guard, -98765.f);
    for (int page = 0; page < pages; ++page)
        pt[page] = (37 * page + 29) % pages;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 16; ++i)
            vs[r * 16 + i] = uint8_t((7 + (varying ? scale_power(r, i) : 0)) * 8);
        for (int c = 0; c < 256; c += 2)
            v[r * 128 + c / 2] = int8_t(nibble(r, c) | (nibble(r, c + 1) << 4));
    }
    for (int q = 0; q < n; ++q) {
        steps[q * kStepCount + kStepWidth] = lengths[q];
        for (int t = 0; t < lengths[q]; ++t)
            ids[q * cap + t] = q % 2 ? t : (17 * t + 1) % (4 * pages);
    }
    for (size_t i = 0; i < query.size(); ++i)
        query[i] = float(int(i % 33) - 16) * 0.125f;
    std::fill(out.begin() + guard, out.end() - guard, NAN);
    Buffer<int32_t> dt(queue, pt), di(queue, ids), ds(queue, steps);
    Buffer<int8_t> dk(queue, k), dv(queue, v);
    Buffer<uint8_t> dks(queue, ks), dvs(queue, vs);
    Buffer<float> dq(queue, query), result(queue, out);
    QsaAttnPools pools{};
    pools.nvfp4 = true;
    pools.k_q = dk.ptr;
    pools.v_q = dv.ptr;
    pools.k_scale = reinterpret_cast<const uint16_t *>(dks.ptr);
    pools.v_scale = reinterpret_cast<const uint16_t *>(dvs.ptr);
    pools.page_table = dt.ptr;
    need(qsa_prompt_attn_esimd(dq.ptr, pools, di.ptr, ds.ptr, cap, shape, result.ptr + guard, n, &queue, 1),
         "dispatch");
    queue.memcpy(out.data(), result.ptr, out.size() * sizeof(float)).wait_and_throw();
    queue.wait_and_throw();
    for (int i = 0; i < guard; ++i)
        need(out[i] == -98765.f && out[out.size() - 1 - i] == -98765.f, "output guards");
    // K is zero. Every valid probability is exactly equal before normalization.
    constexpr double values[] = {0., 0.5, 1., 1.5, 2., 3., 4., 6.};
    constexpr int levels = 127 * 254;
    double worst = 0., modeled = 0., predicted = 0.;
    int worst_n = 0;
    for (int q = 0; q < n; ++q)
        for (int kv = 0; kv < 2; ++kv)
            for (int c = 0; c < hd; ++c) {
                double sum = 0., approx = 0.;
                for (int first = 0; first < lengths[q]; first += 32) {
                    const int count = std::min(32, lengths[q] - first);
                    int scale[32], peak = 0;
                    double val[32];
                    for (int j = 0; j < count; j++) {
                        int t = first + j;
                        int id = ids[q * cap + t], r = source_row(pt[id / 4], kv, id % 4);
                        int code = nibble(r, c);
                        val[j] = (code & 8 ? -1. : 1.) * values[code & 7];
                        scale[j] = varying ? 1 << (2 + scale_power(r, c / 16)) : 4;
                        peak = std::max(peak, scale[j]);
                        sum += val[j] * scale[j] / 4;
                    }
                    // LV2 nearest-even decomposes the scaled probabilities at
                    // radix 254. An even radix preserves the final tie parity.
                    for (int j = 0; j < count; j++) {
                        int code = nearest(levels * scale[j], peak);
                        approx += val[j] * peak * code;
                    }
                }
                approx /= 4. * levels;
                predicted = std::max(predicted, std::abs(approx - sum) / lengths[q]);
                for (int h = 0; h < 8; ++h) {
                    double got = out[guard + (q * heads + kv * 8 + h) * hd + c];
                    need(std::isfinite(got), "nonfinite output");
                    const double err = std::abs(got - sum / lengths[q]);
                    if (err > worst) {
                        worst = err;
                        worst_n = lengths[q];
                    }
                    modeled = std::max(modeled, std::abs(got - approx / lengths[q]));
                }
            }
    std::printf("legacy paired %zu guards %d varying %d mean %.9g at %d predicted %.9g LV2 %.9g\n",
                query.size(), 2 * guard, int(varying), worst, worst_n, predicted, modeled);
    need(modeled <= 2.e-6, "integer LV2 oracle");
    if (!varying)
        need(predicted == 0. && worst <= 2.e-5, "FP64 uniform mean");
    else
        need(worst_n == 4 && worst > 2.e-5 && std::abs(predicted - 1.5 / levels) < 1.e-12,
             "mixed scale contrast");
    return 0;
}
} // namespace row_pp::checked_attention
int main() try {
    row_pp::checked_attention::test(false);
    return row_pp::checked_attention::test(true);
} catch (const std::exception &e) {
    std::fprintf(stderr, "fixture: %s\n", e.what());
    return 1;
}
