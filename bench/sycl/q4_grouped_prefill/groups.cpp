// This bounded plain-launch prefill fixture links the same static libraries as
// q4_dflash2_parity. Queue, guards and weights use its fixture contract.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_dequant_expert.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "../q4_prefill_admission.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <oneapi/mkl.hpp>
#include "strata/prefill/qwen4_prefill_expert.hpp"
#include <mkl_version.h>

// Niko SYCL's existing flat reference without a root-group property.
namespace strata::kernels {
void iq_dequant_f16_plain_launch(int, const void*, int64_t, uint16_t*, void*);
}

#if defined(STRATA_SYCL_NO_ONEMKL) || INTEL_MKL_VERSION != 20260200 || __INTEL_MKL_BUILD_DATE != 20260915
#error Wrong oneMKL configuration for this trial
#endif

namespace strata::prefill::qwen4 {
class BoundedPrefillActivation;

void swiglu_prefill_plain(sycl::queue& q, const float* pair, uint16_t* out, int n) {
    // The same scalar math and half saturation as swiglu_interleaved.
    // No barrier or root-group launch property. All 512 columns are live.
    q.parallel_for<BoundedPrefillActivation>(
        sycl::nd_range<1>(sycl::range<1>(size_t(n) * 512), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            const float g = pair[i * 2], u = pair[i * 2 + 1];
            const float y = g / (1.0f + sycl::native::exp(-g)) * u;
            const float z = sycl::isnan(y) ? y : sycl::clamp(y, -65504.f, 65504.f);
            const auto h = sycl::vec<float, 1>(z).convert<sycl::half, sycl::rounding_mode::rte>();
            out[i] = sycl::bit_cast<uint16_t>(sycl::half(h[0]));
        });
}

void prefill_projection(sycl::queue& q, Gemm& wrapper, bool direct,
                        const uint16_t* x, const uint16_t* w, float* y, int t, int n, int k) {
    if (!direct) {
        wrapper.f16(x, w, y, t, n, k);
        return;
    }
    oneapi::mkl::blas::column_major::gemm(
        q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
        int64_t(n), int64_t(t), int64_t(k), 1.f, reinterpret_cast<const sycl::half*>(w), int64_t(k),
        reinterpret_cast<const sycl::half*>(x), int64_t(k), 0.f, y, int64_t(n),
        oneapi::mkl::blas::compute_mode::unset);
}
}  // namespace strata::prefill::qwen4

namespace {
using namespace strata;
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
        q.memset(base, 0xa5, (size + border * 2) * sizeof(E)).wait_and_throw();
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
    sycl::queue* q = dpct::get_current_device().create_in_order_queue_with_handler(
        [flag = failed](sycl::exception_list list) noexcept { if (list.size()) flag->store(true); });

    ComponentTestQueue() = default;
    ComponentTestQueue(const ComponentTestQueue&) = delete;
    ~ComponentTestQueue() {
        if (q) dpct::get_current_device().destroy_queue(q);
    }
    void drain() const {
        q->wait_and_throw();
        check(!failed->load(), "asynchronous component probe failure");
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

std::vector<float> values(size_t n, uint32_t seed) {
    std::vector<float> x(n);
    for (float& v : x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        v = (static_cast<int>(seed & 1023) - 512) / 512.f;
    }
    return x;
}

using Clock = std::chrono::steady_clock;
constexpr size_t matrix = 512 * 2048, packed = (matrix / 256) * 144;
constexpr int experts = 16;
constexpr int rows_cap = 8192;
using Heights = std::array<int, 16>;

// Stress groups from the old 8192-row trace. The weight sample is
// independent of the input routing. All experts are from layer 10.
constexpr Heights shapes[] = {
    {23,1,234,3,1,1,1,43,1,39,21,69,1,104,34,2},
    {200,382,661,441,107,159,58,1073,32,1,31,425,2,14,145,561},
    {192,1,267,2,6590,1,1,1,1,2,1,1,11,1008,52,1},
    {8192},
};

std::vector<uint8_t> weights(const char* path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "expert trunk");
    std::vector<uint8_t> result(experts * 3 * packed);
    constexpr int64_t offset[] = {9354222848ll, 9508437248ll, 9202113792ll};
    for (int i = 0; i < experts; ++i) {
        for (int part = 0; part < 3; ++part) {
            file.seekg(offset[part] + int64_t(i * packed));
            file.read(reinterpret_cast<char*>(result.data() + (3 * i + part) * packed), packed);
            check(bool(file), "expert plane");
        }
    }

    return result;
}

// Two unpack bits, then independent direct GU and down bits.
constexpr int modes = 16;

float fp32(float x) { return x; }
float fp32(uint16_t x) { return float(sycl::bit_cast<sycl::half>(x)); }

template<class E>
void verify_stage(const char* label, int mode, int shape, const std::vector<E>& v,
                  const std::vector<E>& ref, int n, int width) {
    const auto used = size_t(n) * width;
    check(v.size() == size_t(rows_cap) * width && used <= v.size() && v.size() == ref.size(), label);
    const auto* tail = reinterpret_cast<const uint8_t*>(v.data() + used);
    const auto* end = reinterpret_cast<const uint8_t*>(v.data() + v.size());
    check(std::all_of(tail, end, [](uint8_t x) { return x == 255; }), "wrote past live rows");
    double worst_l2 = 0, worst_max = 0;
    for (int i = 0; i < n; ++i) {
        double norm = 0, diff = 0, peak = 0, delta = 0;
        for (int j = 0; j < width; ++j) {
            const int idx = i * width + j;
            const double x = fp32(v[idx]), r = fp32(ref[idx]);
            if (!std::isfinite(x) || !std::isfinite(r)) throw std::runtime_error(label);
            norm += r * r;
            diff += (r - x) * (r - x);
            peak = std::max(peak, std::abs(r));
            delta = std::max(delta, std::abs(r - x));
        }
        check(peak > 0, "empty reference row");
        worst_l2 = std::max(worst_l2, std::sqrt(diff / norm));
        worst_max = std::max(worst_max, delta / peak);
    }
    const bool same = !std::memcmp(v.data(), ref.data(), used * sizeof(E));
    std::printf("stage %d %d %s %d %.12g %.12g\n", shape, mode, label, int(same), worst_l2, worst_max);
    check(same && worst_l2 == 0 && worst_max == 0, label);
}

void run_groups(const std::string& action, const char* trunk) {
    const bool trace = action == "trace";
    const bool timing = action == "first" || action == "second";
    check(trace || timing || action == "check", "action");
    check_component_test_environment(trace);
    check(std::getenv("STRATA_PREFILL_MMQ") && !std::strcmp(std::getenv("STRATA_PREFILL_MMQ"), "0"),
          "prompt setting");
    for (const char* name : {"STRATA_PF_XMX", "STRATA_DENSE_XMX", "STRATA_SYCL_GEMM_STAGE",
                              "STRATA_SYCL_GEMM_NO_STAGE", "STRATA_KPROF", "STRATA_TRACE"})
        check(!std::getenv(name), name);
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order(), "bounded prefill queue");
    auto& q = *worker.q;
    const auto device = q.get_device().get_info<sycl::info::device::name>();
    check(device.find("B570") != std::string::npos, "unexpected device");
    std::printf("device %s\n", device.c_str());
    static_assert(experts == kernels::kXmxGroupMax);
    const auto host = weights(trunk);
    constexpr size_t rows = rows_cap;
    constexpr auto bytes = [](size_t n, size_t k) { return (n + 256) * k; };
    q4_prefill_screen::AllocationPlan plan(q, {
        bytes(host.size(), 1), bytes(4 * matrix, 2), bytes(2 * matrix, 2),
        bytes(rows * 2048, 2), bytes(rows * 1024, 4), bytes(rows * 512, 2),
        bytes(rows * 2048, 4)}, {16, 32});
    Buffer<uint8_t> src(q, host.size());
    Buffer<uint16_t> gu16(q, 4 * matrix), dn16(q, 2 * matrix), x(q, rows * 2048);
    Buffer<float> gu(q, rows * 1024);
    Buffer<uint16_t> act(q, rows * 512);
    Buffer<float> down(q, rows * 2048);
    plan.confirm(7);
    src.set(host);
    std::vector<uint16_t> input(rows * 2048);
    {
        const auto raw = values(input.size(), 903);
        for (size_t i = 0; i < raw.size(); ++i)
            input[i] = sycl::bit_cast<uint16_t>(sycl::half(raw[i]));
    }
    x.set(input);
    std::array<const uint8_t*, experts> gate{}, up{}, d{};
    for (int e = 0; e < experts; ++e) {
        gate[e] = src.get() + e * 3 * packed;
        up[e] = gate[e] + packed;
        d[e] = gate[e] + 2 * packed;
    }
    prefill::Gemm gemm;
    std::string err;
    check(gemm.init_external(&q, nullptr, 0, nullptr, 0, err), "bounded prefill GEMM");
    auto gu_w = [&](int e) { return gu16.get() + (e & 1) * 2 * matrix; };
    auto dn_w = [&](int e) { return dn16.get() + (e & 1) * matrix; };
    auto expand = [&](int mode, int e) {
        prefill::qwen4::expand_prefill_expert(1 + (mode & 3), q, gate[e], up[e], d[e], gu_w(e), dn_w(e));
    };
    // Use the other slot for a flat reference. Compare every half bit,
    // including the interleave, before running the first GEMM.
    auto check_expansion = [&](int e) {
        auto flat = [&](const uint8_t* src, uint16_t* dst) {
            kernels::iq_dequant_f16_plain_launch(12, src, matrix, dst, &q);
        };
        flat(gate[e], gu_w(e ^ 1));
        flat(up[e], gu_w(e ^ 1) + matrix);
        flat(d[e], dn_w(e ^ 1));
        worker.drain();
        for (int mode = 0; mode < 4; ++mode) {
            q.memset(gu_w(e), 255, 2 * matrix * 2);
            q.memset(dn_w(e), 255, matrix * 2);
            expand(mode, e);
            worker.drain();
            auto a = gu16.read();
            auto b = dn16.read();
            const int s = e & 1;
            for (size_t r = 0; r < 1024; ++r) {
                const auto* want = a.data() + (1 - s) * 2 * matrix + (r % 2) * matrix + (r / 2) * 2048;
                const auto* got = a.data() + s * 2 * matrix + r * 2048;
                check(!std::memcmp(got, want, 2048 * 2), "GU plane or interleave");
            }
            check(!std::memcmp(b.data(), b.data() + matrix, matrix * 2), "down plane");
            if (mode == 0) {
                const auto finite = [](uint16_t v) { return (v & 0x7c00) != 0x7c00; };
                check(std::all_of(a.begin(), a.end(), finite) && std::all_of(b.begin(), b.end(), finite),
                      "nonfinite unpack");
            }
        }
        std::printf("expanded e=%d planes=3 modes=4\n", e);
        std::fflush(stdout);
    };
    for (int e = 0; e < experts; ++e) {
        if (trace && e != 0) continue;
        if (timing && e != 0 && e != 15) continue;
        check_expansion(e);
    }
    auto chain = [&](int mode, int shape) {
        const auto& h = shapes[shape];
        int start = 0;
        for (int e = 0; e < experts && h[e]; ++e) {
            expand(mode, e);
            prefill::qwen4::prefill_projection(q, gemm, (mode & 4) != 0, x.get() + start * 2048,
                gu_w(e), gu.get() + start * 1024, h[e], 1024, 2048);
            prefill::qwen4::swiglu_prefill_plain(q, gu.get() + start * 1024, act.get() + start * 512, h[e]);
            prefill::qwen4::prefill_projection(q, gemm, (mode & 8) != 0, act.get() + start * 512,
                dn_w(e), down.get() + start * 2048, h[e], 2048, 512);
            start += h[e];
        }
        worker.drain();
    };

    auto verify_inputs = [&] {
        worker.drain();
        check(src.read() == host && x.read() == input, "changed inputs");
        (void) gu16.read();
        (void) dn16.read();
        worker.drain();
        check(!dpct::strata_common_async_failed.load(), "common queue");
    };
    const int order[modes] = {0,1,15,2,14,3,13,4,12,5,11,6,10,7,9,8};
    for (int shape = 0; shape < 4; ++shape) {
        if (trace && shape != 0 && shape != 3) continue;
        const auto& h = shapes[shape];
        const int n = std::accumulate(h.begin(), h.end(), 0);
        const auto stop = std::find(h.begin(), h.end(), 0);
        check(std::all_of(h.begin(), stop, [](int k) { return k > 0; }) &&
              std::all_of(stop, h.end(), [](int k) { return k == 0; }) &&
              n > 0 && n <= rows_cap, "group capacity");
        std::vector<float> ref_gu, ref_d;
        std::vector<uint16_t> ref_act;
        for (int mode = 0; mode < modes; ++mode) {
            if (trace && mode != 0 && mode != 5 && mode != 10 && mode != 15) continue;
            q.memset(gu16.get(), 255, 4 * matrix * 2);
            q.memset(dn16.get(), 255, 2 * matrix * 2);
            q.memset(gu.get(), 255, rows * 1024 * 4);
            q.memset(act.get(), 255, rows * 512 * 2);
            q.memset(down.get(), 255, rows * 2048 * 4);
            worker.drain();
            std::printf("chain %d %d begin\n", shape, mode);
            std::fflush(stdout);
            chain(mode, shape);
            std::printf("chain %d %d end\n", shape, mode);
            std::fflush(stdout);
            const auto a = gu.read();
            const auto b = act.read();
            const auto c = down.read();
            if (!mode) {
                ref_gu = a;
                ref_act = b;
                ref_d = c;
                // Independently probe both endpoints and every 257th activation.
                for (size_t i = 0, count = size_t(n) * 512;; i = std::min(i + 257, count - 1)) {
                    const double g = a[2*i], u = a[2*i + 1];
                    const double y = std::clamp(g / (1. + std::exp(-g)) * u, -65504., 65504.);
                    check(std::abs(fp32(b[i]) - y) <= 6.e-8 + 0.001 * std::abs(y), "activation probe");
                    if (i == count - 1) break;
                }
            }
            verify_stage("gu", mode, shape, a, ref_gu, n, 1024);
            verify_stage("act", mode, shape, b, ref_act, n, 512);
            verify_stage("down", mode, shape, c, ref_d, n, 2048);
            (void) gu16.read();
            (void) dn16.read();
        }
        verify_inputs();
    }
    if (timing) {
        const auto t0 = Clock::now();
        for (int i = 0; i < 10000; ++i) (void) Clock::now();
        const double overhead = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / 10000;
        std::printf("clock %.6f\n", overhead);
        std::fflush(stdout);
        check(overhead > 0 && overhead < 1000, "clock budget");
        for (int shape = -1; shape < 4; ++shape) {
            const bool unpack = shape < 0;
            const int width = unpack ? 4 : modes;
            const int reps = unpack ? 512 : 16;
            const int dq_order[] = {0,1,3,2};
            auto repeat = [&](int mode, int n) {
                if (unpack) {
                    for (int j = 0; j < n; ++j) {
                        expand(mode, j % experts);
                        if ((j + 1) % experts == 0) worker.drain();
                    }
                } else {
                    for (int j = 0; j < n; ++j) chain(mode, shape);
                }
            };
            for (int mode = 0; mode < width; ++mode) repeat(mode, unpack ? experts : 1);
            for (int round = 0; round < modes; ++round) {
                const int r = action == "second" ? modes - 1 - round : round;
                for (int i = 0; i < width; ++i) {
                    const int mode = ((unpack ? dq_order[i] : order[i]) + r) % width;
                    std::printf("begin %d %d %d\n", shape, round, mode);
                    std::fflush(stdout);
                    const auto start = Clock::now();
                    repeat(mode, reps);
                    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
                    std::printf("batch %d %d %d %d %lld\n", shape, round, mode, reps, (long long)ns.count());
                    std::fflush(stdout);
                    check(ns.count() >= 5000000, "short batch");
                }
            }
        }
        verify_inputs();
    }
    std::printf("groups PASS %s\n", action.c_str());
}
}  // namespace

int main(int argc, char** argv) try {
    std::puts("plain prefill start");
    std::fflush(stdout);
    check(argc == 3, "expected action and Unbound trunk");
    run_groups(argv[1], argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "prefill groups failed: %s\n", e.what());
    return 1;
}
