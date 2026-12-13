// Component only. The generator appends this driver after six Qwen4
// production-dispatch specializations, with no decode implementation.
#include "q4_prefill_admission.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace k = strata::kernels;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int cells = 32768, heads = 16, dim = 256, kv_heads = 2, page_size = 4;
constexpr int rows = cells * kv_heads, cap = 2051, guard = 128;
constexpr std::array variants = {
    k::reference::qsa_prompt_attn_esimd, k::paired::qsa_prompt_attn_esimd,
    k::half_q::qsa_prompt_attn_esimd, k::half_v::qsa_prompt_attn_esimd,
    k::half_qv::qsa_prompt_attn_esimd, k::paired_half_v::qsa_prompt_attn_esimd,
};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Block {
    std::vector<int8_t> codes = std::vector<int8_t>(rows * dim / 2);
    std::vector<uint16_t> scale = std::vector<uint16_t>(rows * dim / 32);

    void fill(std::mt19937& rng, bool full) {
        for (auto& v : codes) v = int8_t(rng());
        for (auto& v : scale) v = full ? uint16_t(rng()) : uint16_t(0x1010 + (rng() & 0x1f1f));
    }

    // Read E2M1 and E4M3 directly. No dependency on the device unpacker.
    double value(int row, int d) const {
        const int i = row * dim + d;
        const auto byte = uint8_t(codes[i / 2]);
        const int nib = (byte >> (4 * (i % 2))) & 15;
        const int s = (scale[i / 32] >> (8 * ((i / 16) % 2))) & 255;
        if (s >= 127 || !s) return 0.;
        const double mult = (s < 8) ? s / 512. : std::ldexp(1. + (s & 7) / 8., (s >> 3) - 7);
        constexpr double table[] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
        return ((nib & 8) ? -mult : mult) * table[nib & 7];
    }
};

std::vector<double> reference(int width, const std::vector<float>& q, const std::vector<int>& pages,
                              const std::vector<int>& ids, const Block& key, const Block& value) {
    std::vector<double> out(q.size()), scores(width);
    for (int i = 0; i < int(q.size()) / dim; ++i) {
        auto row = [&](int j) {
            const int id = ids[(i / heads) * cap + j];
            return (pages[id / page_size] * kv_heads + (i % heads) / 8) * page_size + id % page_size;
        };
        for (int j = 0; j < width; ++j) {
            const int r = row(j);
            double dot = 0.;
            for (int d = 0; d < dim; ++d) dot += q[dim * i + d] * key.value(r, d);
            scores[j] = dot / 16.;
        }
        const double peak = *std::max_element(scores.begin(), scores.end());
        double sum = 0.;
        for (int j = 0; j < width; ++j) {
            const int r = row(j);
            const double p = std::exp(scores[j] - peak);
            sum += p;
            for (int d = 0; d < dim; ++d) out[dim * i + d] += p * value.value(r, d);
        }
        for (int d = 0; d < dim; ++d) out[dim * i + d] /= sum;
    }
    return out;
}

struct DeviceBuffers {
    sycl::queue& queue;
    std::vector<void*> allocations;
    template<class T> T* upload(const std::vector<T>& data) {
        T* p = sycl::malloc_device<T>(data.size(), queue);
        if (!p) throw std::bad_alloc();
        allocations.push_back(p);
        queue.memcpy(p, data.data(), data.size() * sizeof(T)).wait_and_throw();
        return p;
    }
    ~DeviceBuffers() {
        queue.wait();
        for (auto p : allocations) sycl::free(p, queue);
    }
};

void parity(const std::vector<float>& result, const std::vector<double>& target, int width, int arm) {
    double ss = 0., diff = 0., peak = 0., error = 0.;
    for (size_t i = 0; i < target.size(); ++i) {
        const double v = target[i], e = std::abs(v - result[guard + i]);
        ss += v * v;
        diff += e * e;
        peak = std::max(peak, std::abs(v));
        error = std::max(error, e);
    }
    const double rel = std::sqrt(diff / std::max(1.e-30, ss));
    const double norm = error / std::max(1.e-15, peak);
    std::printf("parity width=%d arm=%d rel=%.9g peak=%.9g max_abs=%.9g\n", width, arm, rel, norm, error);
    std::fflush(stdout);
    require(rel <= .003 && norm <= .006, "prefill error bound");
}

enum class Probe { regular, rounding, key_layout, value_layout };

// Check the actual kernel at the final physical row too. Even queries use
// contiguous groups, odd queries take the same cells in a scattered order.
// A unique physical row per query, KV head and column lets V select one
// probability at a time, without an extra store in the measured kernel.
void coordinates(Probe probe, int queries, std::vector<float>& q, std::vector<int>& pages,
                 std::vector<int>& ids, Block& value) {
    for (int i = 0; i < int(pages.size()); ++i) pages[i] = int(pages.size()) - 1 - i;
    std::fill(q.begin(), q.end(), 0.f);
    std::fill(value.codes.begin(), value.codes.end(), int8_t(0));
    bool last = false;
    for (int i = 0; i < queries; ++i) {
        if (probe == Probe::key_layout) {
            for (int h = 0; h < heads; ++h) {
                const int d = (17 * (8 * i + h % 8)) % dim;
                q[(i * heads + h) * dim + d] = (i + h) % 2 ? -4.f : 4.f;
            }
        }
        for (int j = 0; j < 32; ++j) {
            const int id = i * 32 + ((i & 1) ? (j * 13) % 32 : j);
            ids[i * cap + j] = id;
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int row = (pages[id / page_size] * kv_heads + kh) * page_size + id % page_size;
                last |= row == rows - 1;
                if (probe == Probe::key_layout) {
                    // Exactly 1 at d=j and 0 at all other dimensions.
                    std::fill_n(value.scale.begin() + row * (dim / 32), dim / 32, uint16_t(0x3838));
                    value.codes[(row * dim + j) / 2] = int8_t(2 << (4 * (j % 2)));
                } else {
                    // One contribution per output coordinate. With Q=0 the
                    // correct result is an exact binary fraction V[j,d]/32.
                    for (int g = 0; g < dim / 32; ++g) {
                        const int d = 32 * g + j;
                        const int nib = (j + 5 * g + i + kh) % 16;
                        value.codes[(row * dim + d) / 2] = int8_t(nib << (4 * (d % 2)));
                        const int s = (i * 32 + j + 37 * g + 13 * kh) % 256;
                        value.scale[row * (dim / 32) + g] = uint16_t(s << (8 * ((j / 16) % 2)));
                    }
                }
            }
        }
    }
    require(last, "missing last KV row");
}

void check_layout(Probe probe, const std::vector<float>& result, const std::vector<double>& target) {
    if (probe == Probe::value_layout) {
        for (size_t i = 0; i < target.size(); ++i)
            require(result[guard + i] == target[i], "PV nibble, scale or lane");
        std::puts("PV layout exact");
    }
    if (probe == Probe::key_layout) {
        // A log ratio cancels the online denominator. Both numerator
        // probabilities may round to nearest half at the PV input.
        double worst = 0.;
        for (size_t i = 0; i < target.size(); i += dim) {
            for (int j = 0; j < 32; ++j) {
                const double x = result[guard + i + j], z = result[guard + i];
                require(x > 0. && z > 0., "missing QK score");
                const double gap = std::log(x / z) - std::log(target[i + j] / target[i]);
                worst = std::max(worst, std::abs(gap));
            }
        }
        std::printf("QK layout max_log_ratio_error=%.9g\n", worst);
        require(worst <= .0012, "QK score or scale permutation");
    }
}

void exercise(sycl::queue& queue, int width, bool check, bool reverse, Probe probe = Probe::regular) {
    const bool layout = probe == Probe::key_layout || probe == Probe::value_layout;
    const int queries = layout ? 32 : (check ? 8 : 2048);
    const auto shapes = k::qsa_real_shapes();
    require(shapes.n_head == heads && shapes.n_head_kv == kv_heads && shapes.head_dim == dim &&
            shapes.page_size == page_size && k::qsa_selection_width(cells, shapes) == cap, "geometry");
    DeviceBuffers dev{queue, {}};
    const bool full = check && (width == 2050 || width == 1);
    std::mt19937 rng(771 + width);
    std::vector<float> q(queries * heads * dim);
    for (auto& x : q) x = float(int(rng() % 2049) - 1024) / (full ? 1048576.f : 2048.f);
    if (probe == Probe::rounding) {
        // A wider FP32 input with points between consecutive FP16 values.
        size_t changed = 0;
        for (auto& x : q) {
            x = float(int(rng() % 262145) - 131072) / 65536.f;
            changed += float(sycl::half(x)) != x;
        }
        require(changed > q.size() * 9 / 10, "missing Q rounding stress");
        std::printf("off-grid Q width=%d rounded=%zu\n", width, changed);
    }
    if (check) std::fill_n(q.begin(), dim, 0.f);
    Block key, value;
    key.fill(rng, full);
    value.fill(rng, full);
    std::vector<int> pages(cells / page_size);
    for (int i = 0; i < int(pages.size()); ++i) pages[i] = (i * 509) % int(pages.size());
    // Masked lanes in the last 128-cell step may form a pointer beyond cap.
    // Allocate that address range, and poison every unused ID.
    std::vector<int> ids(queries * cap + 128, -1), steps(queries * k::kStepCount);
    for (int i = 0; i < queries; ++i) {
        steps[i * k::kStepCount + k::kStepWidth] = width;
        for (int j = 0; j < width; ++j) {
            int pos = ((i / 4 + j / 4 * 13) % (cells / page_size)) * page_size + j % page_size;
            if (check && ((i & 1) || width == 127)) pos = (i * 127 + j * 513) % cells;
            ids[i * cap + j] = pos;
        }
    }
    if (layout) {
        require(check && width == 32, "layout shape");
        coordinates(probe, queries, q, pages, ids, value);
    }
    const auto oracle = check ? reference(width, q, pages, ids, key, value) : std::vector<double>();
    const q4_prefill_screen::AllocationPlan plan(queue, {
        pages.size() * sizeof(int), key.codes.size(), value.codes.size(),
        key.scale.size() * sizeof(uint16_t), value.scale.size() * sizeof(uint16_t),
        q.size() * sizeof(float), ids.size() * sizeof(int), steps.size() * sizeof(int),
        (q.size() + 2 * guard) * sizeof(float)}, {16});
    dev.allocations.reserve(plan.buffers);
    k::QsaAttnPools pools{};
    pools.nvfp4 = true;
    pools.page_table = dev.upload(pages);
    pools.k_q = dev.upload(key.codes);
    pools.v_q = dev.upload(value.codes);
    pools.k_scale = dev.upload(key.scale);
    pools.v_scale = dev.upload(value.scale);
    const auto* query = dev.upload(q);
    const auto* selected = dev.upload(ids);
    const auto* counts = dev.upload(steps);
    std::vector<float> result(q.size() + 2 * guard, -6754.25f), original;
    float* out = dev.upload(result);
    plan.confirm(dev.allocations.size());
    auto run = [&](int arm) {
        const auto start = Clock::now();
        const bool dispatched = variants[arm](query, pools, selected, counts, cap, shapes, out + guard, queries, &queue);
        queue.wait_and_throw();
        const auto end = Clock::now();
        require(dispatched, "missing ESIMD dispatch");
        return std::chrono::duration<double, std::milli>(end - start).count();
    };
    for (int arm = 0; arm < 6; ++arm) {
        if (probe == Probe::value_layout && arm < 3) continue;
        if (probe == Probe::key_layout && arm != 4) continue;
        queue.memset(out + guard, 0xff, q.size() * sizeof(float)).wait_and_throw();
        run(arm);
        queue.memcpy(result.data(), out, sizeof(float) * result.size()).wait_and_throw();
        for (int i = 0; i < guard; ++i)
            require(result[i] == -6754.25f && result[guard + q.size() + i] == -6754.25f, "output guard");
        for (float x : result) require(std::isfinite(x), "nonfinite prefill");
        if (arm == 0) original = result;
        if (arm == 1 || arm == 5)
            require(!std::memcmp(result.data(), original.data(), sizeof(float) * result.size()), "paired changed QK");
        if (arm == 3) original = result;
        if (layout) check_layout(probe, result, oracle);
        if (check) parity(result, oracle, width, arm);
    }
    if (check) return;
    double shortest = 1.e9;
    for (int round = 0; round < 12; ++round) {
        for (int slot = 0; slot < 6; ++slot) {
            // Latin square, then its reverse. Swap halves in the second process.
            const int j = (reverse != (round >= 6)) ? 5 - slot : slot;
            const int arm = (round + j) % 6;
            const double ms = run(arm);
            shortest = std::min(shortest, ms);
            std::printf("sample width=%d round=%d arm=%d ms=%.6f\n", width, round, arm, ms);
        }
    }
    require(shortest >= 5., "batch below five ms");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "action");
        const bool check = !std::strcmp(argv[1], "check");
        const bool reverse = !std::strcmp(argv[1], "second");
        require(check || reverse || !std::strcmp(argv[1], "first"), "action");
        auto& queue = dpct::get_in_order_queue();
        const auto name = queue.get_device().get_info<sycl::info::device::name>();
        require(queue.is_in_order() && name.find("B570") != std::string::npos, "unexpected queue or GPU");
        const auto start = Clock::now();
        auto end = start;
        for (int i = 0; i < 10000; ++i) end = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(end - start).count() / 10000.;
        std::printf("device=%s timer_ns=%.3f\n", name.c_str(), ns);
        require(ns > 0. && ns < 1000., "timer overhead");
        for (int width : {1, 127, 2048, 2049, 2050, 2051})
            if (check || width == 2048 || width == 2051) exercise(queue, width, check, reverse);
        if (check) {
            for (int width : {129, 2051}) exercise(queue, width, true, false, Probe::rounding);
            exercise(queue, 32, true, false, Probe::key_layout);
            exercise(queue, 32, true, false, Probe::value_layout);
        }
        std::puts("prefill screen PASS");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "prefill screen failed: %s\n", error.what());
        return 1;
    }
}
