#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int HD = 256, G = 8, NTH = 4, SS = 128, RT_TILES = 1;
constexpr int kStepCount = 4, kStepWidth = 3;
#include "rows.inc"

template<class T>
T* upload(sycl::queue& q, const std::vector<T>& host) {
    auto p = sycl::malloc_device<T>(host.size(), q);
    if (!p) throw std::bad_alloc();
    q.memcpy(p, host.data(), sizeof(T) * host.size());
    return p;
}
}

int main(int argc, char** argv) {
    const bool timed = argc == 2 && !std::strcmp(argv[1], "timing");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero ||
        q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos) return 2;
    constexpr int cap = 2051, pages = 12288, pool = pages * 8, rows = 512;
    std::vector<int> ids(rows * cap, -1), table(pages), steps(rows * 4);
    std::vector<int8_t> k(pool * 128), v(pool * 128);
    std::vector<uint16_t> scale(pool * 8, 0x3838);
    std::vector<float> query(rows * 4096), expected(query.size()), sentinel(query.size(), NAN);
    std::vector<float> result[4];
    for (int p = 0; p < pages; ++p) table[p] = pages - p - 1;
    for (int i = 0; i < pool; ++i) {
        for (int j = 0; j < 128; ++j) {
            k[i * 128 + j] = int8_t(i % 2 ? -103 : 0x11);
            v[i * 128 + j] = int8_t(0x11 * (1 + (i + j) % 4));
        }
    }
    for (int r = 0; r < rows; ++r) {
        int n = steps[4 * r + kStepWidth] = 2048 + r % 4;
        for (int i = 0; i < n; ++i) ids[r * cap + i] = i < 2048
            ? 4 * (23 * (i / 4) + (r + i / 4) % 23) + i % 4 : 4 * (pages - 1) + i - 2048;
        for (int j = 0; j < 4096; ++j) {
            query[r * 4096 + j] = (j / 256 % 2 ? -1.f : 1.f) / 16;
            // V repeats every 8 dimensions and the sign repeats every two heads.
            if (j >= 512 || j % 256 >= 8) {
                expected[r * 4096 + j] = expected[r * 4096 + (j / 256 % 2) * 256 + j % 8];
                continue;
            }
            // Q = +/-1/16 and K = +/-1/2 give logits +/-1/2 after scaling.
            const double positive = std::exp(j / 256 % 2 ? -0.5 : 0.5);
            double sum = 0, denominator = 0;
            for (int i = 0; i < n; ++i) {
                const int cell = ids[r * cap + i];
                const int slot = table[cell / 4] * 8 + (j / 2048) * 4 + cell % 4;
                const double w = slot % 2 ? 1 / positive : positive;
                denominator += w;
                sum += w * (1 + (slot + j % 256 / 2) % 4);
            }
            expected[r * 4096 + j] = float(sum / (2 * denominator));
        }
    }
    auto scales = upload(q, scale);
    Args a{upload(q, query), upload(q, k), scales, upload(q, v), scales, upload(q, table),
           upload(q, ids), upload(q, steps), upload(q, sentinel), 2, cap, 2, 3, 1.4426950408889634f / 16, 0};
    auto check = [&]<unsigned variant>() {
        std::fprintf(stderr, "start attention %u\n", variant);
        q.memcpy(a.attn, sentinel.data(), sentinel.size() * sizeof(float));
        launch<2, 2, true, variant>(q, a, rows);
        q.wait_and_throw();
        auto& out = result[variant];
        out.resize(expected.size());
        q.memcpy(out.data(), a.attn, out.size() * sizeof(float)).wait_and_throw();
        float peak = 0;
        double error = 0, norm = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (!std::isfinite(out[i])) return false;
            const double delta = double(out[i]) - expected[i];
            error += delta * delta;
            norm += double(expected[i]) * expected[i];
            peak = std::max(peak, std::abs(out[i] - expected[i]));
        }
        std::fprintf(stderr, "done attention %u peak %.9g rel %.9g\n", variant, peak, std::sqrt(error / norm));
        if constexpr (variant & 1)
            if (std::memcmp(out.data(), result[variant-1].data(), out.size() * sizeof(float))) return false;
        return peak <= 0.001f && std::sqrt(error / norm) <= 0.0005;
    };
    if (!check.template operator()<0>() || !check.template operator()<1>() ||
        !check.template operator()<2>() || !check.template operator()<3>()) return 1;
    if (timed) {
        using Clock = std::chrono::steady_clock;
        auto now = [] { return Clock::now(); };
        auto ns = [](auto a, auto b) { return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count(); };
        decltype(ns(now(), now())) overhead = 0;
        for (int i = 0; i < 1000; ++i) {
            const auto start = now();
            overhead = std::max(overhead, ns(start, now()));
        }
        std::printf("clock_max_ns %lld\n", (long long)overhead);
        std::vector<float> observed(query.size());
        auto batch = [&]<unsigned variant>() {
            q.memcpy(a.attn, sentinel.data(), sentinel.size() * sizeof(float)).wait_and_throw();
            const auto start = now();
            for (int repeat = 0; repeat < 8; ++repeat)
                launch<2, 2, true, variant>(q, a, rows);
            q.wait_and_throw();
            const auto elapsed = ns(start, now());
            q.memcpy(observed.data(), a.attn, observed.size() * sizeof(float)).wait_and_throw();
            std::printf("batch %u %lld\n", variant, (long long)elapsed);
            return elapsed >= 1000000 && elapsed > 1000 * overhead &&
                   !std::memcmp(observed.data(), result[variant].data(), observed.size() * sizeof(float));
        };
        for (char v : std::string("0123321013022031")) {
            bool ok = v == '0' ? batch.template operator()<0>() : v == '1' ? batch.template operator()<1>() :
                      v == '2' ? batch.template operator()<2>() : batch.template operator()<3>();
            if (!ok) return 4;
        }
    }
    for (const void* p : std::vector<const void*>{a.q, a.kq, a.ks, a.vq, a.pt, a.ids, a.steps, a.attn})
        sycl::free(const_cast<void*>(p), q);
    std::puts("attention PASS");
}
