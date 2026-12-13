// Standalone Qwen4 prefill selection comparison against the pinned B SYCL dispatcher.
#include "qsa_select.dp.cpp"
#include "strata/core/layout.hpp"
#include "select.hpp"
#include "q4_prefill_admission.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace k = strata::kernels;
namespace {
using Clock = std::chrono::steady_clock;

constexpr int capacity = 2051, guard = 96, arms = 5;
constexpr int32_t poison = -72439;
constexpr int million = 1048576;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_score = std::numeric_limits<float>::quiet_NaN();
constexpr int top_blocks = 514;  // partial high-scoring last block and up to 513 full blocks
const auto shapes = strata::core::qsa_shapes(strata::core::kCompiledGeometry);

void require(bool flag, const char* msg) {
    if (!flag) throw std::runtime_error(msg);
}

template<class T> struct Buffer {
    sycl::queue& q;
    std::vector<T> host;
    T* gpu;
    Buffer(sycl::queue& q, size_t n, T value)
        : q(q), host(n, value), gpu(sycl::malloc_device<T>(n, q)) {
        require(gpu != nullptr, "device allocation");
    }
    Buffer(const Buffer&) = delete;
    void send() { q.memcpy(gpu, host.data(), host.size() * sizeof(T)).wait_and_throw(); }
    void get() { q.memcpy(host.data(), gpu, host.size() * sizeof(T)).wait_and_throw(); }
    ~Buffer() {
        q.wait();
        sycl::free(gpu, q);
    }
};

struct Shape {
    int context, extent, queries, repeats;
};

// Fixed-depth bounded tests first. Sweep all width and partial-block cases,
// two capacity regimes, and large strides at both short and long reach.
constexpr std::array checks = {
    Shape{8192, 64, 64, 1}, Shape{8192, 2112, 128, 1}, Shape{32768, 32768, 256, 1},
    Shape{million, 2056, 23, 1}, Shape{million, 18436, 32, 1},
    Shape{million, 262146, 64, 1}, Shape{million, million, 80, 1},
};
constexpr std::array timings = {
    Shape{32768, 32768, 256, 96}, Shape{131072, 131072, 256, 24},
    Shape{262144, 262144, 256, 12}, Shape{million, million, 256, 3},
};

uint32_t sample(uint32_t row, uint32_t b) {
    uint32_t x = 31284917u * (row + 1u) + 987071u * b;
    x ^= x >> 15;
    x *= 98225617u;
    x ^= x >> 13;
    x *= 347873729u;
    return x ^ (x >> 16);
}

float score(int row, int b, int blocks, bool adversarial) {
    const uint32_t x = sample(row, b);
    const int four = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const float regular = float(four) / 16 + float(x >> 16) / 1048576;
    if (!adversarial) {
        // Two synthetic positive distributions with different upper tails.
        return row % 2 == 0 ? regular : (b % 293 == row % 293 ? 256 + regular : regular);
    }
    switch (row % 16) {
        case 0: return nan_score;
        case 1: return 32;
        case 2: return b % 2 ? -0.f : 0.f;
        case 3: return b == blocks - 1 ? inf : (b % 5 ? -inf : nan_score);
        case 4: return -regular;
        case 5: return float(int(b % 21) - 7);
        case 6: return std::bit_cast<float>(0x43100100u | (x & 255));
        case 7: return std::bit_cast<float>(0x44f80000u | (x & 0x7ffff));
        case 8: return regular * 0x1p-14f;
        case 9: return b == blocks - 1 ? inf : float(b);
        case 10: return b < 1536 ? 128 : 1;
        case 11: return b < 1537 ? 128 : 1;
        case 12: return b % 2 ? -inf : inf;
        case 13: return std::bit_cast<float>(0x3f800000u | (x & 0x7fffff));
        case 14: return b == blocks - 1 ? inf : (b < 514 ? 257 : 1);
        default: return regular;
    }
}

// Independent comparator. Compare numeric scores and put NaNs last,
// resolving every tie in increasing block ID, then restore cell order.
void oracle(int n, int width, const float* src, int32_t* dst) {
    if (n == width) {
        std::iota(dst, dst + width, 0);
        return;
    }
    std::vector<int> blocks((n + 3) / 4);
    std::iota(blocks.begin(), blocks.end(), 0);
    auto better = [&](int i, int j) {
        const float a = src[i], b = src[j];
        const bool bad_a = std::isnan(a), bad_b = std::isnan(b);
        if (bad_a != bad_b) return !bad_a;
        if (!bad_a && a != b) return a > b;
        return i < j;
    };
    if (blocks.size() > top_blocks) {
        std::nth_element(blocks.begin(), blocks.begin() + top_blocks, blocks.end(), better);
        blocks.resize(top_blocks);
    }
    std::sort(blocks.begin(), blocks.end(), better);
    int out = 0;
    for (int b : blocks) {
        for (int j = 4 * b; j < std::min(n, 4 * b + 4) && out < width; ++j) dst[out++] = j;
    }
    require(out == width, "oracle candidate bound");
    std::sort(dst, dst + width);
}

void exercise(sycl::queue& q, Shape shape, bool check, bool reverse) {
    const auto [ctx, extent, count, repeat] = shape;
    const int stride = (ctx + 3) / 4 + 2;
    const int active = extent / 4 + 1;
    require(count >= 17 && count <= 256 && count <= extent && extent <= ctx && ctx <= million,
            "shape");
    const size_t ns = size_t(stride) * count + guard, nt = k::kStepCount * count;
    const size_t ni = count * capacity + 2 * guard, np = repeat * count + 2 * guard;
    const q4_prefill_screen::AllocationPlan plan(q, {
        ns * sizeof(float), nt * sizeof(int32_t),
        ni * sizeof(int32_t), np * sizeof(int32_t)}, {16, 32});
    Buffer scores(q, ns, inf);
    Buffer<int32_t> steps(q, nt, 0), ids(q, ni, poison), packed(q, np, poison);
    plan.confirm(4);
    auto expected = ids.host;
    for (int row = 0; row < count; ++row) {
        const int n = extent - count + row + 1;
        const int width = int(k::qsa_selection_width(n, shapes));
        const int blocks = (n + 3) / 4;
        auto* step = steps.host.data() + k::kStepCount * row;
        step[k::kStepPos] = n - 1;
        step[k::kStepNKv] = n;
        step[k::kStepNBid] = n / 4;
        step[k::kStepWidth] = width;
        require(blocks <= active && active <= stride && width == std::min(n, capacity), "row");
        float* src = scores.host.data() + size_t(row) * stride;
        for (int b = 0; b < blocks; ++b) src[b] = score(row, b, blocks, check);
        oracle(n, width, src, expected.data() + guard + row * capacity);
    }
    scores.send();
    steps.send();
    auto submit = [&](int arm, int iteration) {
        auto* out = ids.gpu + guard;
        auto* status = packed.gpu + guard + count * iteration;
        switch (arm) {
            case 0:
                k::qsa_block_topk(scores.gpu, steps.gpu, count, stride, capacity, shapes,
                                  out, &q, active);
                break;
            case 1: k::prefill_select::submit<1>(q, scores.gpu, steps.gpu, count, stride, capacity, out, status); break;
            case 2: k::prefill_select::submit<2>(q, scores.gpu, steps.gpu, count, stride, capacity, out, status); break;
            case 3: k::prefill_select::submit<3>(q, scores.gpu, steps.gpu, count, stride, capacity, out, status); break;
            case 4: k::prefill_select::submit<4>(q, scores.gpu, steps.gpu, count, stride, capacity, out, status); break;
            default: throw std::runtime_error("bad variant");
        }
    };
    auto batch = [&](int arm, int runs) {
        std::fill(ids.host.begin(), ids.host.end(), poison);
        std::fill(packed.host.begin(), packed.host.end(), poison);
        ids.send();
        packed.send();
        const auto start = Clock::now();
        for (int i = 0; i < runs; ++i) submit(arm, i);
        q.wait_and_throw();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        ids.get();
        packed.get();
        if (ids.host != expected) {
            size_t at = std::mismatch(ids.host.begin(), ids.host.end(), expected.begin()).first - ids.host.begin();
            std::fprintf(stderr, "mismatch extent=%d arm=%d index=%zu got=%d expected=%d\n",
                         extent, arm, at, ids.host[at], expected[at]);
            throw std::runtime_error("selected IDs or guard");
        }
        int kept = 0, direct = 0, full = 0;
        for (int i = 0; i < int(packed.host.size()); ++i) {
            const int index = i - guard;
            const int row = index >= 0 && index < count * runs ? index % count : -1;
            const int v = packed.host[i];
            const int n = extent - count + row + 1;
            if (index >= count && row >= 0) require(v == packed.host[guard + row], "unstable dispatch");
            if (row < 0 || row >= count || arm == 0) require(v == poison, "dispatch guard");
            else if (n <= capacity) {
                require(v == -1, "direct");
                ++direct;
            } else if (v) {
                require((arm == 2 || arm == 3) && v >= 513 && v <= k::prefill_select::limit,
                        "short list length");
                ++kept;
            } else ++full;
            if (check && (arm == 2 || arm == 3) && row >= 0 && row < count && n > 6148) {
                if (row % 16 == 10) require(v == 1536, "exact list cap");
                if (row % 16 == 11) require(v == 0, "overflow");
            }
        }
        if (check && extent >= 32768 && (arm == 2 || arm == 3))
            require(kept && full, "both pack paths required");
        return std::tuple{ms, kept, direct, full};
    };
    for (int arm = 0; arm < arms; ++arm) {
        auto [ms, kept, direct, full] = batch(arm, 1);
        std::printf("parity extent=%d arm=%d rows=%d packed=%d direct=%d full=%d\n",
                    extent, arm, count, kept, direct, full);
    }
    if (check) return;
    for (int round = 0; round < 10; ++round) {
        for (int slot = 0; slot < arms; ++slot) {
            const int j = reverse != (round >= 5) ? arms - slot - 1 : slot;
            const int arm = (round + j) % arms;
            auto [ms, kept, direct, full] = batch(arm, repeat);
            std::printf("sample extent=%d arm=%d round=%d runs=%d packed=%d full=%d ms=%.6f\n",
                        extent, arm, round, repeat, kept, full, ms);
            require(ms >= 2., "batch below two ms");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "action");
        const bool check = !std::strcmp(argv[1], "check");
        const bool reverse = !std::strcmp(argv[1], "second");
        require(check || reverse || !std::strcmp(argv[1], "first"), "action");
        auto& q = dpct::get_in_order_queue();
        const auto gpu = q.get_device();
        require(!k::topk_active_turing_device() && !k::topk_scan_on() &&
                !std::getenv("STRATA_TOPK_OLD") && !std::getenv("STRATA_TOPK_ACTIVE_ANY"),
                "unexpected baseline selection policy");
        const auto name = gpu.get_info<sycl::info::device::name>();
        require(q.is_in_order() && name.find("B570") != std::string::npos, "queue and device");
        require(gpu.get_info<sycl::info::device::max_work_group_size>() >= 1024 &&
                gpu.get_info<sycl::info::device::local_mem_size>() >= 33000, "device limits");
        const auto start = Clock::now();
        auto end = start;
        for (int i = 0; i < 10000; ++i) end = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(end - start).count() / 10000.;
        std::printf("device=%s timer_ns=%.3f\n", name.c_str(), ns);
        require(ns > 0. && ns < 1000., "timer overhead");
        if (check) {
            for (Shape shape : checks) exercise(q, shape, true, false);
        } else {
            for (Shape shape : timings) exercise(q, shape, false, reverse);
        }
        std::puts("prefill selection PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "selection rejected %s\n", e.what());
        return 1;
    }
}
