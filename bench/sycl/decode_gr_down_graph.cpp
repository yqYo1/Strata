// Compare the two width-four GR reads using the production SYCL graph adapter.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/sycl/runtime.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace strata::kernels;
namespace sycl_backend = strata::sycl_backend;
namespace compat = sycl_backend::compat;
using Clock = std::chrono::steady_clock;
constexpr int rows = 4, embed = 2560, channels = 4, rank = 320;
constexpr int dim = embed * channels, guard = 16, layers = 12;
constexpr int batches = 5, sweeps = 64, profile_sweeps = 5;
constexpr float canary = -1743.25f;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void retire(cudaError_t code) noexcept { if (code != cudaSuccess) std::abort(); }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Graphs {
    cudaStream_t stream_ = nullptr;
    cudaEvent_t completed_ = nullptr;
    cudaGraph_t recording_ = nullptr;
    std::array<cudaGraphExec_t, 2 * layers> exec_{};
    bool capturing_ = false;
public:
    void open() {
        check(cudaStreamCreate(&stream_));
        check(cudaEventCreateWithFlags(&completed_, cudaEventDisableTiming));
    }
    ~Graphs() {
        if (capturing_) retire(cudaStreamEndCapture(stream_, &recording_));
        if (stream_) retire(cudaStreamSynchronize(stream_));
        for (auto e : exec_) if (e) retire(cudaGraphExecDestroy(e));
        if (recording_) retire(cudaGraphDestroy(recording_));
        if (completed_) retire(cudaEventDestroy(completed_));
        if (stream_) retire(cudaStreamDestroy(stream_));
    }
    void record(int layer, int arm, const FusedGrArgs* args, float* scratch, bool profile) {
        check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        capturing_ = true;
        if (arm) fused_gr_read_decode4_down(args, scratch, stream_);
        else fused_gr_read_multi(args, rows, scratch, stream_);
        check(cudaStreamEndCapture(stream_, &recording_));
        capturing_ = false;
        size_t nodes = 0;
        check(cudaGraphGetNodes(recording_, nullptr, &nodes));
        require(nodes == (arm ? 9u : 12u), "unexpected GR graph size");
        auto* exec = &exec_[2 * layer + arm];
        check(profile ? compat::graph_instantiate_profiled(exec, recording_)
                      : cudaGraphInstantiate(exec, recording_, 0ull));
        check(cudaGraphDestroy(recording_));
        recording_ = nullptr;
    }
    void replay(int layer, int arm) {
        check(compat::graph_launch_with_completion(exec_[2 * layer + arm], stream_, completed_));
        check(cudaEventSynchronize(completed_));
    }
    uint64_t interval(uint64_t& preceding_end, uint64_t& tick) const {
        compat::GraphEnvelopeTimestamps stamp{};
        check(compat::graph_completion_timestamps(completed_, &stamp));
        require((stamp.available_fields & 6) == 6 && stamp.timer_resolution > 0 &&
                stamp.start >= preceding_end && stamp.end > stamp.start &&
                stamp.end - stamp.start >= stamp.timer_resolution, "invalid GR graph timestamps");
        require(!tick || stamp.timer_resolution == tick, "changed GR device timer resolution");
        tick = stamp.timer_resolution;
        preceding_end = stamp.end;
        return stamp.end - stamp.start;
    }
};

enum Field { residual, low, scales, injection, mixed, normalized };
constexpr std::array sizes = {rows * dim, rows * rank, rows * channels,
                              rows * channels, rows * embed, rows * dim};
constexpr int state_count = rows * (2 * dim + rank + 2 * channels + embed) + guard * (sizes.size() + 1);
constexpr size_t down_count = size_t(rank + channels) * dim, up_count = size_t(dim) * rank;

int offset(Field field) {
    int start = guard;
    for (int i = 0; i < field; ++i) start += sizes[i] + guard;
    return start;
}

template<class T> void upload(sycl_backend::Allocation& dst, const std::vector<T>& src) {
    require(src.size() * sizeof(T) == dst.size(), "GR fixture upload extent");
    check(cudaMemcpy(dst.as<T>(), src.data(), dst.size(), cudaMemcpyHostToDevice));
}

void compare(sycl_backend::Allocation& stock, sycl_backend::Allocation& candidate) {
    std::vector<float> a(state_count), b(state_count);
    check(cudaMemcpy(a.data(), stock.as<float>(), stock.size(), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), candidate.as<float>(), candidate.size(), cudaMemcpyDeviceToHost));
    require(std::memcmp(a.data(), b.data(), stock.size()) == 0, "GR replay output differs");
    for (int i = 0, start = 0; i < int(sizes.size()); ++i) {
        for (int g = start; g < start + guard; ++g) require(a[g] == canary, "GR replay guard changed");
        for (int j = start + guard; j < start + guard + sizes[i]; ++j)
            require(std::isfinite(a[j]) && a[j] != canary, "GR replay field was not written");
        start += sizes[i] + guard;
    }
    for (int g = state_count - guard; g < state_count; ++g) require(a[g] == canary, "GR replay tail guard changed");
}

float next_value(uint32_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return float(int(seed & 1023u) - 512) / 512.f;
}

void run(std::string_view mode) {
    const bool profile = mode == "profile";
    const int layer_count = mode == "smoke" ? 1 : layers;
    const int reverse = mode == "reverse";
    auto rt = sycl_backend::runtime_for();
    using sycl_backend::Allocation;
    using sycl_backend::MemoryKind;
    Allocation stock(rt, state_count * sizeof(float), MemoryKind::Device);
    Allocation candidate(rt, state_count * sizeof(float), MemoryKind::Device);
    Allocation weights(rt, layer_count * (down_count + up_count) * sizeof(uint16_t), MemoryKind::Device);
    Allocation norm(rt, dim * sizeof(float), MemoryKind::Device);
    Allocation previous(rt, rows * (embed + channels) * sizeof(float), MemoryKind::Device);
    Graphs graphs; // Release graphs and waits before releasing their USM allocations.
    graphs.open();

    uint32_t seed = 0x75f3bc19u;
    std::vector<float> initial(state_count, canary), gamma(dim), prev(rows * (embed + channels));
    for (int i = 0; i < rows * dim; ++i) initial[offset(residual) + i] = next_value(seed);
    for (auto& v : gamma) v = 1.f + next_value(seed) / 8;
    for (int i = 0; i < rows * embed; ++i) prev[i] = next_value(seed) / 65536;
    for (int i = rows * embed; i < int(prev.size()); ++i) prev[i] = next_value(seed);
    std::vector<uint16_t> packed(layer_count * (down_count + up_count));
    for (auto& w : packed) w = bf16_from_f32(next_value(seed) / 128);
    upload(weights, packed); upload(norm, gamma); upload(previous, prev);
    upload(stock, initial); upload(candidate, initial);

    std::array<double, 2> setup{};
    const auto sweep = [&](int arm) {
        for (int l = 0; l < layer_count; ++l) graphs.replay(l, arm);
    };
    for (int order = 0; order < 2; ++order) {
        const int arm = order ^ reverse;
        auto* state = (arm ? candidate : stock).as<float>();
        const auto start = Clock::now();
        for (int l = 0; l < layer_count; ++l) {
            const auto* down = weights.as<uint16_t>() + l * (down_count + up_count);
            FusedGrArgs args[rows];
            for (int t = 0; t < rows; ++t) {
                auto& a = args[t];
                a.R = a.R_out = state + offset(residual) + t * dim;
                a.apply = true;
                a.bo_prev = previous.as<float>() + t * embed;
                a.inj_prev = previous.as<float>() + rows * embed + t * channels;
                a.w_norm = norm.as<float>(); a.w_down = down;
                a.w_inject = down + rank * dim; a.w_up = down + down_count;
                a.lo = state + offset(low) + t * rank;
                a.rs = state + offset(scales) + t * channels;
                a.inject_out = state + offset(injection) + t * channels;
                a.mixed = state + offset(mixed) + t * embed;
            }
            graphs.record(l, arm, args, state + offset(normalized), profile);
        }
        setup[arm] = elapsed(start);
    }
    for (int order = 0; order < 2; ++order) {
        const int arm = order ^ reverse;
        const auto start = Clock::now();
        sweep(arm);
        const double first = elapsed(start);
        std::cout << "first " << arm << ' ' << setup[arm] << ' ' << first << '\n';
    }
    compare(stock, candidate);
    for (int l = 0; l < layer_count; ++l) {
        upload(stock, initial); upload(candidate, initial);
        graphs.replay(l, 0); graphs.replay(l, 1);
        compare(stock, candidate);
    }
    std::cout << "checked " << layer_count << " exact guarded GR layers\n";
    if (mode == "smoke") return;

    sweep(0); sweep(1);
    if (profile) {
        uint64_t end = 0;
        uint64_t tick = 0;
        for (int batch = 0; batch < profile_sweeps; ++batch)
            for (int order = 0; order < 2; ++order) {
                const int arm = (batch + order) % 2;
                uint64_t ns = 0;
                const auto start = Clock::now();
                for (int l = 0; l < layer_count; ++l) {
                    graphs.replay(l, arm);
                    ns += graphs.interval(end, tick);
                }
                const double ms = elapsed(start);
                std::cout << "device " << batch << ' ' << arm << ' ' << ns << ' ' << tick << ' ' << ms << '\n';
            }
    } else {
        double clock_ms = 0;
        for (int i = 0; i < 128; ++i) clock_ms = std::max(clock_ms, elapsed(Clock::now()));
        std::cout << "clock " << clock_ms << '\n';
        for (int batch = 0; batch < batches; ++batch)
            for (int order = 0; order < 2; ++order) {
                const int arm = (batch + order + reverse) % 2;
                const auto start = Clock::now();
                for (int n = 0; n < sweeps; ++n) sweep(arm);
                const double ms = elapsed(start);
                std::cout << "sample " << batch << ' ' << arm << ' ' << ms << '\n';
            }
    }
    compare(stock, candidate);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc == 2 ? argv[1] : "";
        require(mode == "smoke" || mode == "forward" || mode == "reverse" || mode == "profile", "unknown GR fixture mode");
        std::cout << std::fixed << std::setprecision(9);
        run(mode);
        std::cout << "decode GR graph completed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
