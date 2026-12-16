#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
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

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero ||
        q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos) return 2;
    constexpr int cap = 2051, pages = 513, pool = pages * 8;
    constexpr int widths[] = {1, 3, 4, 31, 32, 33, 127, 128, 129, 2047, 2048, 2049, 2050, 2051};
    constexpr int count = std::size(widths), rows = 2 * count;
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
        int n = steps[4 * r + kStepWidth] = widths[r % count];
        for (int i = 0; i < n; ++i) ids[r * cap + i] = r < count ? i : (i * 53 + 17) % cap;
        for (int j = 0; j < 4096; ++j) {
            query[r * 4096 + j] = (j / 256 % 2 ? -1.f : 1.f) / 16;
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
    for (const void* p : std::vector<const void*>{a.q, a.kq, a.ks, a.vq, a.pt, a.ids, a.steps, a.attn})
        sycl::free(const_cast<void*>(p), q);
    std::puts("attention PASS");
}
