// Main-authored production-dispatch bounds controls; repository LICENSE.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;
namespace {
void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct NativeLayout {
    std::filesystem::path path;
    NativeLayout() {
        cpu::NativeFmt format;
        std::string error;
        need(cpu::native_fmt(18, 20, cpu::H, cpu::FF, format, error), "target native format");
        path = std::filesystem::temp_directory_path() / ("strata-native-dispatch-bounds-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        need(std::filesystem::create_directory(path), "private native metadata directory");
        std::ofstream metadata(path / "native_experts.txt");
        metadata << "0 18 20 0 " << format.bytes << '\n';
        metadata.close();
        need(bool(metadata) && cpu::expert_layout_load(path.string(), 1, 10, error),
            "load native IQ3_XXS/IQ4_NL geometry");
    }
    ~NativeLayout() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
};
struct Source final : core::ExpertSource {
    std::vector<uint8_t> raw = std::vector<uint8_t>(cpu::expert_layout().blob_bytes(0), 0);
    int calls = 0;
    uint32_t requested = 0;
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        need(layer == 0 && expert >= 0 && expert < 10, "source coordinates");
        requested |= uint32_t(1) << expert;
        ++calls;
        return raw.data();
    }
};
void check(cpu::NativeGuPhase phase, int k, bool overflow) {
    Source source;
    cpu::ExpertPool pool(1, false, true);
    core::ExpertDispatch d;
    d.pool = &pool;
    d.src = &source;
    d.n_expert = 1;
    d.native_gu_phase = phase;
    // Exercise the native path without initializing a GPU owner.
    std::array<float, cpu::H> x{};
    std::vector<int32_t> ids(size_t(k), 0);
    constexpr float guard = 12345.25f;
    std::vector<float> output(size_t(k) * cpu::H + 2, guard);
    core::expert_pool_dispatch_multi(d, x.data(), ids.data(), 1, k, output.data() + 1);
    need(output.front() == guard && output.back() == guard, "output guard");
    need(source.calls == 1, "one distinct expert source read");
    if (overflow) {
        need(d.failed && d.fail && std::strstr(d.fail, "native job token capacity") &&
            d.fail_expert == 0 && d.layers == 0, "duplicate expert overflow refusal");
        need(d.jobs_multi[0].nt == cpu::MAXT && d.multi_entries == cpu::MAXT,
            "refuse before writing the next fixed-array entry");
        need(std::all_of(output.begin(), output.end(), [](float v) { return v == guard; }),
            "overflow must not publish CPU output");
    } else {
        need(!d.failed && d.layers == 1 && d.multi_entries == k && d.multi_misses == 1,
            "legal final native job slot");
        for (size_t i = 1; i + 1 < output.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &output[i], sizeof bits);
            need((bits & 0x7fffffffu) == 0, "actual native zero-weight result");
        }
    }
}

enum class WeightCase { ranked, valid, wrong_view, invalid_weight };

void check_decode_cpu_top5(bool enabled, cpu::NativeGuPhase phase, int pcie_share,
                           WeightCase input = WeightCase::ranked, double budget = 0.0625) {
    Source source;
    cpu::ExpertPool pool(1, false, true);
    constexpr size_t ranks = 10, rows = 2, entries = ranks * rows;
    constexpr float guard = 12345.25f;
    const std::array<int32_t, entries> ids{{0,1,2,3,4,5,6,7,8,9, 0,1,2,3,5,4,6,7,8,9}};
    std::array<float, entries> weights{{8,8,8,8,8,4,3,2,1,1, 8,8,8,8,8,4,3,2,1,2}};
    if (input == WeightCase::invalid_weight) weights.back() = std::numeric_limits<float>::quiet_NaN();
    std::array<int32_t, ranks> residency{{-1,-1,0,-1,-1,-1,-1,-1,0,-1}};
    std::array<int32_t, 4> counts{};
    std::array<int32_t, entries + 1> start{}, start2{};
    std::array<int32_t, entries> dst{}, tok{};
    std::array<unsigned long long, entries> ptr{}, ptr2{};
    core::GpuPlanSink plan;
    plan.cap = entries;
    plan.counts = counts.data();
    plan.start = start.data();
    plan.start2 = start2.data();
    plan.dst = dst.data();
    plan.tok = tok.data();
    plan.ptr = ptr.data();
    plan.ptr2 = ptr2.data();
    plan.decode_route_ids = input == WeightCase::wrong_view ? ids.data() + ranks : ids.data();
    plan.decode_route_weights = weights.data();
    core::ExpertDispatch dispatch;
    dispatch.pool = &pool;
    dispatch.src = &source;
    dispatch.n_expert = ranks;
    dispatch.native_gu_phase = phase;
    if (input != WeightCase::ranked) dispatch.decode_cpu_tail_mass = budget;
    dispatch.host_res = residency.data();
    dispatch.cache_base = source.raw.data();
    dispatch.plan = &plan;
    dispatch.pcie_num = pcie_share;
    const std::array<float, rows * cpu::H> activation{};
    std::vector<float> output(entries * cpu::H + 2, guard);
    int64_t omitted = 0;
    core::expert_pool_dispatch_multi(dispatch, activation.data(), ids.data(), rows, ranks,
        output.data() + 1, nullptr, enabled ? &omitted : nullptr);
    if (enabled && (phase != cpu::NativeGuPhase::Decode || pcie_share ||
                    input == WeightCase::wrong_view || input == WeightCase::invalid_weight)) {
        need(dispatch.failed && source.calls == 0 && omitted == 0 && counts[0] == 0,
             "unsupported decode top-5 policy must fail before dispatch");
        need(std::all_of(output.begin(), output.end(), [](float v) { return v == guard; }),
             "unsupported policy must preserve all output rows");
        return;
    }
    const bool ranked = enabled && (input == WeightCase::ranked || budget == 1.0);
    const bool weighted = enabled && input == WeightCase::valid && budget == 0.0625;
    const int expected_jobs = ranked ? 5 : weighted ? 7 : 8;
    const int expected_omitted = ranked ? 8 : weighted ? 3 : 0;
    const unsigned expected_experts = ranked ? 0x3b : weighted ? 0xfb : 0x2fb;
    need(!dispatch.failed && dispatch.layers == 1 && dispatch.multi_misses == expected_jobs &&
         dispatch.multi_entries == 16 - expected_omitted && omitted == expected_omitted,
         "CPU top-5 gathers only the unmasked rows across shared experts");
    need(source.calls == expected_jobs && source.requested == expected_experts,
         "omit CPU-only tail source loads");
    if (weighted) {
        std::array<bool, entries> computed{};
        const auto base = reinterpret_cast<uintptr_t>(output.data() + 1);
        constexpr size_t stride = cpu::H * sizeof(float);
        for (int job = 0; job < expected_jobs; ++job) {
            const auto& current = dispatch.jobs_multi[job];
            for (int t = 0; t < current.nt; ++t) {
                const auto address = reinterpret_cast<uintptr_t>(current.out[t]);
                need(address >= base && (address - base) % stride == 0 &&
                     (address - base) / stride < entries, "exact output row");
                computed[(address - base) / stride] = true;
            }
        }
        for (size_t i = 0; i < entries; ++i) {
            const bool omitted_rank = i == 7 || i == 9 || i == 19;
            need(computed[i] == (residency[ids[i]] < 0 && !omitted_rank), "weighted CPU row membership");
        }
    }
    need(counts[0] == 2 && counts[1] == 4 && counts[2] == 0 &&
         dst[0] == 2 && dst[1] == 12 && dst[2] == 8 && dst[3] == 18,
         "preserve the same resident plan, including ranks beyond five");
    need(output.front() == guard && output.back() == guard &&
         std::all_of(output.begin() + 1, output.end() - 1, [](float v) { return v == 0.0f; }),
         "publish finite zeroed rows and preserve surrounding guards");
}
}
int main() try {
    NativeLayout layout;
    need(cpu::expert_layout().native && cpu::expert_layout().fmt[0].gu_type == 18 &&
        cpu::expert_layout().fmt[0].d_type == 20, "target native AVX2 path");
    static_assert(cpu::MAXT + 2 <= 128);
    for (auto phase : {cpu::NativeGuPhase::Prefill, cpu::NativeGuPhase::Decode}) {
        check(phase, cpu::MAXT, false);
        check(phase, cpu::MAXT + 1, true);
        check(phase, cpu::MAXT + 2, true);
    }
    check_decode_cpu_top5(false, cpu::NativeGuPhase::Decode, 0);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Prefill, 0);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 1);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0, WeightCase::valid);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0, WeightCase::valid, 0.0);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0, WeightCase::valid, 1.0);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0, WeightCase::wrong_view);
    check_decode_cpu_top5(true, cpu::NativeGuPhase::Decode, 0, WeightCase::invalid_weight);
    std::puts("expert-dispatch-bounds: passed cases=10 phase=2 GPU_executed=0");
    std::puts("expert-dispatch-bounds: passed weighted CPU tail cases=5");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "expert-dispatch-bounds: %s\n", e.what());
    return 1;
}
