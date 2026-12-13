// This temporary prefill fixture links the same static libraries as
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

// 0 is the two-slot production reference. 1 splits GU and D expansion.
// 2 moves D expansion to the down product. 3..10 complete each phase
// across the group and vary batch activation, fused GU and fused D.
constexpr int modes = 11;

float fp32(float x) { return x; }
float fp32(uint16_t x) { return float(sycl::bit_cast<sycl::half>(x)); }

template<class E>
void verify_stage(const char* label, int mode, int shape, const std::vector<E>& v,
                  const std::vector<E>& ref, int n, int width, bool exact) {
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
    check((!exact || same) && worst_l2 <= 2.e-3 && worst_max <= 2.e-3, label);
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
    check(worker.q && worker.q->is_in_order(), "grouped prefill queue");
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
    check(gemm.init_external(&q, nullptr, 0, nullptr, 0, err), "grouped prefill GEMM");
    auto gu_w = [&](int e) { return gu16.get() + (e & 1) * 2 * matrix; };
    auto dn_w = [&](int e) { return dn16.get() + (e & 1) * matrix; };
    auto dq_down = [&](int e) {
        kernels::iq_dequant_f16(12, d[e], matrix, dn_w(e), &q);
    };
    auto chain = [&](int mode, int shape, int n) {
        const int flags = mode < 3 ? 0 : mode - 3;
        const auto& h = shapes[shape];
        auto log = [&](const char* boundary) {
            if (trace) {
                worker.drain();
                std::printf("group %s %d %d\n", boundary, shape, mode);
                std::fflush(stdout);
            }
        };
        auto swiglu = [&](int start, int count) {
            prefill::swiglu_interleaved(gu.get() + start * 1024, act.get() + start * 512, count, &q);
        };
        auto project_down = [&](int e, int start) {
            if (mode >= 2) dq_down(e);
            gemm.f16(act.get() + start * 512, dn_w(e), down.get() + start * 2048, h[e], 2048, 512);
        };
        if (flags & 2) {
            log("gu");
            kernels::iq_xmx_grouped(12, gate.data(), up.data(), h.data(), experts,
                                    x.get(), gu.get(), 1024, 2048, &q);
            log("end");
        } else {
            int start = 0;
            for (int e = 0; e < experts; ++e) {
                if (mode == 0) {
                    kernels::iq_dequant_expert_f16(12, 12, gate[e], up[e], d[e], 512,
                                                   2048, gu_w(e), dn_w(e), &q);
                } else {
                    kernels::iq_dequant_gu_f16(12, gate[e], up[e], 512, 2048, gu_w(e), &q);
                    if (mode == 1) dq_down(e);
                }
                gemm.f16(x.get() + start * 2048, gu_w(e), gu.get() + start * 1024, h[e], 1024, 2048);
                if (mode < 3) {
                    swiglu(start, h[e]);
                    project_down(e, start);
                }
                start += h[e];
            }
        }
        if (mode < 3) return;
        log("act");
        if (flags & 1) swiglu(0, n);
        else {
            int start = 0;
            for (int e = 0; e < experts; ++e) {
                swiglu(start, h[e]);
                start += h[e];
            }
        }
        log("end");
        if (flags & 4) {
            log("down");
            kernels::iq_xmx_grouped(12, d.data(), nullptr, h.data(), experts,
                                    act.get(), down.get(), 2048, 512, &q);
            log("end");
        } else {
            int start = 0;
            for (int e = 0; e < experts; ++e) {
                project_down(e, start);
                start += h[e];
            }
        }
    };

    auto verify_inputs = [&] {
        worker.drain();
        check(src.read() == host && x.read() == input, "changed inputs");
        (void) gu16.read();
        (void) dn16.read();
        worker.drain();
        check(!dpct::strata_common_async_failed.load(), "common queue");
    };
    std::array<int, 3> counts{};
    for (int shape = 0; shape < 3; ++shape) {
        if (trace && shape == 2) break;
        const auto& h = shapes[shape];
        const int n = std::accumulate(h.begin(), h.end(), 0);
        counts[shape] = n;
        check(*std::min_element(h.begin(), h.end()) > 0 && n <= rows_cap, "group capacity");
        std::vector<float> ref_gu, ref_d;
        std::vector<uint16_t> ref_act;
        for (int mode = 0; mode < modes; ++mode) {
            if (trace && mode != 0 && mode != 3 && mode != 5 && mode != 7 && mode != 10) continue;
            q.memset(gu16.get(), 255, 4 * matrix * 2);
            q.memset(dn16.get(), 255, 2 * matrix * 2);
            q.memset(gu.get(), 255, rows * 1024 * 4);
            q.memset(act.get(), 255, rows * 512 * 2);
            q.memset(down.get(), 255, rows * 2048 * 4);
            chain(mode, shape, n);
            worker.drain();
            const auto a = gu.read();
            const auto b = act.read();
            const auto c = down.read();
            if (!mode) {
                ref_gu = a;
                ref_act = b;
                ref_d = c;
            }
            const bool exact_gu = mode < 3 || !((mode - 3) & 2);
            verify_stage("gu", mode, shape, a, ref_gu, n, 1024, exact_gu);
            verify_stage("act", mode, shape, b, ref_act, n, 512, exact_gu);
            verify_stage("down", mode, shape, c, ref_d, n, 2048, mode <= 4);
            (void) gu16.read();
            (void) dn16.read();
        }
    }
    verify_inputs();
    if (timing) {
        const auto t0 = Clock::now();
        for (int i = 0; i < 10000; ++i) (void) Clock::now();
        const double overhead = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / 10000;
        std::printf("clock %.6f\n", overhead);
        check(overhead > 0 && overhead < 1000, "clock budget");
        constexpr std::array<int, modes> order = {0,1,10,2,9,3,8,4,7,5,6};
        constexpr int chains[] = {160, 24, 16};
        for (int shape = 0; shape < 3; ++shape) {
            const int reps = chains[shape];
            for (int mode = 0; mode < modes; ++mode) {
                chain(mode, shape, counts[shape]);
                worker.drain();
            }
            for (int round = 0; round < 2 * modes; ++round) {
                const bool reverse = (action == "second") != bool(round % 2);
                const int shift = action == "first" ? round / 2 : modes - 1 - round / 2;
                for (int i = 0; i < modes; ++i) {
                    const int mode = (order[reverse ? modes - 1 - i : i] + shift) % modes;
                    const auto start = Clock::now();
                    for (int j = 0; j < reps; ++j) chain(mode, shape, counts[shape]);
                    worker.drain();
                    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
                    std::printf("batch %d %d %d %d %lld\n", shape, round, mode, reps, (long long)ns.count());
                    check(ns.count() >= 5000000, "short batch");
                }
            }
            std::fflush(stdout);
        }
        verify_inputs();
    }
    std::printf("groups PASS %s\n", action.c_str());
}
}  // namespace

int main(int argc, char** argv) try {
    check(argc == 3, "expected action and Unbound trunk");
    run_groups(argv[1], argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "prefill groups failed: %s\n", e.what());
    return 1;
}
