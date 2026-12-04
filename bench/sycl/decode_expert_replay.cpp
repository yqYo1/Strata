// Replay the routed portion of one captured DFlash2 verifier layer.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/sycl/runtime.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace core = strata::core;
namespace cpu = strata::kernels::cpu;
namespace gpu = strata::kernels;
namespace sycl_backend = strata::sycl_backend;
namespace compat = sycl_backend::compat;
using sycl_backend::Allocation;
using sycl_backend::MemoryKind;
using Clock = std::chrono::steady_clock;

constexpr int layer = 18, layers = 48, tokens = 4, top_k = 10, experts = 512;
constexpr int rows = tokens * top_k, columns = cpu::H, output_size = tokens * columns;
constexpr int ptr_offset = (4 + 3 * rows + 2) & ~1;
constexpr int plan_words = ptr_offset + 5 * rows + 2;
constexpr int guard = 16, batches = 4, repetitions = 32;
constexpr float canary = -4241.25f;
using Mask = std::array<uint8_t, experts>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void retire(cudaError_t code) noexcept {
    if (code != cudaSuccess) std::abort();
}
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

template<class T, size_t N> void read_exact(std::ifstream& input, std::array<T, N>& data) {
    require(bool(input.read(reinterpret_cast<char*>(data.data()), sizeof(T) * N)), "short replay input");
}

struct Capture {
    std::array<float, output_size> activation;
    std::array<int32_t, rows> ids;
    std::array<float, rows> weights;

    explicit Capture(const char* path) {
        static_assert(std::endian::native == std::endian::little);
        std::ifstream input(path, std::ios::binary);
        std::array<char, 8> tag;
        std::array<uint64_t, 8> header;
        std::array<int32_t, 2 * tokens> ids_at_window;
        read_exact(input, tag);
        read_exact(input, header);
        require(std::string_view(tag.data(), tag.size()) == "STRATAR1" &&
                header == std::array<uint64_t, 8>{5, 96249, 9, layer, tokens, columns, top_k, experts},
                "unexpected capture geometry");
        read_exact(input, ids_at_window);
        read_exact(input, activation);
        read_exact(input, ids);
        read_exact(input, weights);
        require(input.peek() == std::char_traits<char>::eof() &&
                std::ranges::all_of(activation, [](float x) { return std::isfinite(x); }) &&
                std::ranges::all_of(weights, [](float x) { return std::isfinite(x); }), "invalid capture");
        for (int t = 0; t < tokens; ++t) {
            std::array<bool, experts> seen{};
            for (int k = 0; k < top_k; ++k) {
                const int e = ids[t * top_k + k];
                require(e >= 0 && e < experts && !seen[e], "invalid routed expert");
                seen[e] = true;
            }
        }
    }
};

class WeightSource final : public core::ExpertSource {
    std::vector<uint8_t> data_;
    std::array<int32_t, experts> slots_;
    Mask touched_{};
    size_t stride_;
public:
    WeightSource(const Capture& capture, const char* shard, const cpu::NativeFmt& fmt,
                 const std::array<uint64_t, 3>& offsets) : stride_(fmt.bytes) {
        slots_.fill(-1);
        std::ifstream input(shard, std::ios::binary);
        require(bool(input), "cannot open captured weight shard");
        input.seekg(0, std::ios::end);
        const auto extent = input.tellg();
        require(extent >= 0, "invalid weight shard extent");
        const std::array<size_t, 3> lengths{fmt.up_off, fmt.up_off, fmt.bytes - fmt.down_off};
        data_.reserve(rows * stride_);
        for (const int e : capture.ids) {
            if (slots_[e] >= 0) continue;
            const size_t blob = data_.size();
            slots_[e] = static_cast<int32_t>(blob / stride_);
            data_.resize(blob + stride_);
            size_t destination = blob;
            for (size_t role = 0; role < offsets.size(); ++role) {
                const uint64_t start = offsets[role] + size_t(e) * lengths[role];
                require(start <= static_cast<uint64_t>(extent) &&
                        lengths[role] <= static_cast<uint64_t>(extent) - start, "weight slice out of bounds");
                input.seekg(static_cast<std::streamoff>(start));
                require(bool(input.read(reinterpret_cast<char*>(data_.data() + destination), lengths[role])),
                        "short expert weight read");
                destination += lengths[role];
            }
        }
        require(data_.size() == 37 * stride_, "unexpected distinct captured experts");
    }

    const uint8_t* blob(int64_t l, int64_t e) override {
        if (l != layer || e < 0 || e >= experts || slots_[e] < 0) return nullptr;
        touched_[e] = 1;
        return data_.data() + size_t(slots_[e]) * stride_;
    }

    const auto& bytes() const { return data_; }
    const auto& slots() const { return slots_; }
    void reset_touched() { touched_.fill(0); }
    const Mask& touched() const { return touched_; }
};

class Graphs {
    cudaGraph_t recording_ = nullptr;
    bool capturing_ = false;
    std::array<cudaGraphExec_t, 2> graph_{};
public:
    cudaStream_t stream = nullptr;
    std::array<cudaEvent_t, 2> completion{};
    void open() {
        check(cudaStreamCreate(&stream));
        for (auto& event : completion) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    ~Graphs() {
        if (capturing_) retire(cudaStreamEndCapture(stream, &recording_));
        if (stream) retire(cudaStreamSynchronize(stream));
        if (recording_) retire(cudaGraphDestroy(recording_));
        for (auto graph : graph_) if (graph) retire(cudaGraphExecDestroy(graph));
        for (auto event : completion) if (event) retire(cudaEventDestroy(event));
        if (stream) retire(cudaStreamDestroy(stream));
    }
    template<class Record> void record(int i, bool profile, Record body) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capturing_ = true;
        body();
        check(cudaStreamEndCapture(stream, &recording_));
        capturing_ = false;
        check(profile ? compat::graph_instantiate_profiled(&graph_[i], recording_)
                      : cudaGraphInstantiate(&graph_[i], recording_, 0ull));
        check(cudaGraphDestroy(recording_));
        recording_ = nullptr;
    }
    cudaError_t launch(int i) { return compat::graph_launch_with_completion(graph_[i], stream, completion[i]); }
    compat::GraphEnvelopeTimestamps timestamps(int i) const {
        compat::GraphEnvelopeTimestamps t{};
        check(compat::graph_completion_timestamps(completion[i], &t));
        require((t.available_fields & 6) == 6 && t.timer_resolution &&
                t.end > t.start && t.end - t.start >= t.timer_resolution, "invalid event envelope");
        return t;
    }
};

template<class T> T* alias(const Allocation& buffer) {
    void* device = nullptr;
    check(cudaHostGetDevicePointer(&device, buffer.as<T>(), 0));
    return static_cast<T*>(device);
}

struct Timing {
    double total = 0, pool = 0, cpu = 0, after_pool = 0;
    double resident = 0, combine = 0, gap = 0;
    unsigned ready = 0;
    void add(const Timing& other) {
        total += other.total;
        pool += other.pool;
        cpu += other.cpu;
        after_pool += other.after_pool;
        resident += other.resident;
        combine += other.combine;
        gap += other.gap;
        ready += other.ready;
    }
};

class Replay {
    const Capture& capture_;
    WeightSource& source_;
    std::vector<int32_t> residency_ = std::vector<int32_t>(layers * experts, -1);
    core::ExpertDispatch dispatch_{};
    core::GpuPlanSink sink_{};
    cpu::ExpertPool pool_{5};
    cudaError_t submitted_ = cudaSuccess;
    int publishes_ = 0;

    Allocation host_plan_, device_plan_, gpu_blobs_, host_parts_, gpu_parts_;
    Allocation activation_, quantized_, router_weights_, shared_, scratch_, output_;
    Graphs graphs_;

    void check_plan(const Mask& mask) const {
        int groups = 0, entries = 0;
        std::array<bool, rows> emitted{};
        for (int j = 0; j < rows; ++j) {
            const int e = capture_.ids[j];
            if (!mask[e] || emitted[j]) continue;
            require(sink_.start[groups] == entries &&
                    sink_.ptr[groups] == reinterpret_cast<uintptr_t>(
                        gpu_blobs_.as<uint8_t>() + size_t(source_.slots()[e]) * dispatch_.cache_blob),
                    "resident group address or order");
            for (int i = j; i < rows; ++i) {
                if (capture_.ids[i] != e) continue;
                require(sink_.dst[entries] == i && sink_.tok[entries] == i / top_k, "resident destination");
                emitted[i] = true;
                ++entries;
            }
            ++groups;
        }
        require(sink_.counts[0] == groups && sink_.counts[1] == entries &&
                sink_.counts[2] == 0 && sink_.start[groups] == entries, "unexpected resident plan");
        for (int e = 0; e < experts; ++e) {
            const bool expected = source_.slots()[e] >= 0 && !mask[e];
            require(bool(source_.touched()[e]) == expected, "CPU expert source assignment");
        }
    }

public:
    Replay(const Capture& capture, WeightSource& source, const cpu::NativeFmt& fmt, bool profile)
        : capture_(capture), source_(source) {
        auto runtime = sycl_backend::runtime_for();
        host_plan_ = Allocation(runtime, sizeof(int32_t) * plan_words, MemoryKind::Host);
        device_plan_ = Allocation(runtime, host_plan_.size(), MemoryKind::Device);
        gpu_blobs_ = Allocation(runtime, source.bytes().size(), MemoryKind::Device);
        host_parts_ = Allocation(runtime, sizeof(float) * rows * columns, MemoryKind::Host);
        gpu_parts_ = Allocation(runtime, host_parts_.size(), MemoryKind::Device);
        activation_ = Allocation(runtime, sizeof(capture.activation), MemoryKind::Device);
        quantized_ = Allocation(runtime, tokens * (columns / 32) * 36, MemoryKind::Device);
        router_weights_ = Allocation(runtime, sizeof(capture.weights), MemoryKind::Device);
        shared_ = Allocation(runtime, sizeof(float) * output_size, MemoryKind::Device);
        scratch_ = Allocation(runtime, gpu::native_expert_scratch_bytes(rows, fmt.n_ff), MemoryKind::Device);
        output_ = Allocation(runtime, sizeof(float) * (output_size + 2 * guard), MemoryKind::Device);
        graphs_.open();

        const auto start = Clock::now();
        check(cudaMemcpy(gpu_blobs_.as<uint8_t>(), source.bytes().data(), gpu_blobs_.size(), cudaMemcpyHostToDevice));
        const double upload_ms = ms(start, Clock::now());
        check(cudaMemcpy(activation_.as<float>(), capture.activation.data(), activation_.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(router_weights_.as<float>(), capture.weights.data(), router_weights_.size(), cudaMemcpyHostToDevice));
        check(cudaMemset(shared_.as<float>(), 0, shared_.size()));
        check(cudaMemset(gpu_parts_.as<float>(), 0, gpu_parts_.size()));
        std::array<float, output_size + 2 * guard> initial{};
        initial.fill(canary);
        check(cudaMemcpy(output_.as<float>(), initial.data(), output_.size(), cudaMemcpyHostToDevice));
        gpu::quantize_q8_1_rows(activation_.as<float>(), tokens, columns, quantized_.as<uint8_t>(), graphs_.stream);
        check(cudaStreamSynchronize(graphs_.stream));

        auto* host = host_plan_.as<int32_t>();
        std::fill_n(host, plan_words, 0);
        sink_.counts = host;
        sink_.start = host + 4;
        sink_.dst = sink_.start + rows + 1;
        sink_.tok = sink_.dst + rows;
        sink_.ptr = reinterpret_cast<unsigned long long*>(host + ptr_offset);
        sink_.ptr2 = sink_.ptr + rows;
        sink_.start2 = host + ptr_offset + 4 * rows;
        sink_.cap = rows;
        sink_.ctx = this;
        sink_.publish = [](void* opaque) {
            auto& self = *static_cast<Replay*>(opaque);
            ++self.publishes_;
            self.submitted_ = self.graphs_.launch(0);
        };
        dispatch_.pool = &pool_;
        dispatch_.src = &source_;
        dispatch_.plan = &sink_;
        dispatch_.host_res = residency_.data();
        dispatch_.n_expert = experts;
        dispatch_.cache_base = gpu_blobs_.as<uint8_t>();
        dispatch_.cache_blob = fmt.bytes;
        dispatch_.native_gu_phase = cpu::NativeGuPhase::Decode;

        const auto layout = gpu::native_expert_layout(fmt.gu_type, fmt.d_type, columns, fmt.n_ff);
        require(layout.bytes == fmt.bytes && layout.up_off == fmt.up_off && layout.down_off == fmt.down_off,
                "CPU and GPU weight layouts differ");
        auto* plan = device_plan_.as<int32_t>();
        auto* destinations = plan + 4 + rows + 1;
        const auto* mapped_plan = alias<int32_t>(host_plan_);
        const auto* mapped_parts = alias<float>(host_parts_);
        graphs_.record(0, profile, [&] {
            gpu::copy_i32_from_mapped(plan, mapped_plan, plan_words, graphs_.stream);
            gpu::native_expert_grouped(layout, reinterpret_cast<unsigned long long*>(plan + ptr_offset),
                plan + 4, plan, destinations, destinations + rows, rows, rows, quantized_.as<uint8_t>(),
                scratch_.as<uint8_t>(), gpu_parts_.as<float>(), graphs_.stream);
        });
        graphs_.record(1, profile, [&] {
            gpu::decode_moe_combine_mapped_rows(mapped_parts, gpu_parts_.as<float>(), destinations,
                plan + 1, router_weights_.as<float>(), shared_.as<float>(), output_.as<float>() + guard, graphs_.stream);
        });
        std::cout << "setup bytes=" << gpu_blobs_.size() << " upload_ms=" << upload_ms
                  << " workers=" << pool_.workers() << '\n';
    }

    void select(const Mask& mask) {
        for (int e = 0; e < experts; ++e) {
            residency_[layer * experts + e] = mask[e] ? source_.slots()[e] : -1;
        }
    }

    Timing run(bool profile = false) {
        dispatch_.layers = layer;
        publishes_ = 0;
        submitted_ = cudaErrorUnknown;
        const auto start = Clock::now();
        const double cpu_start = dispatch_.ms_run;
        core::expert_pool_dispatch_multi(dispatch_, capture_.activation.data(), capture_.ids.data(),
                                         tokens, top_k, host_parts_.as<float>());
        const auto pool_end = Clock::now();
        require(!dispatch_.failed && publishes_ == 1, "CPU dispatch or resident publication failed");
        check(submitted_);
        const auto ready = cudaEventQuery(graphs_.completion[0]);
        if (ready != cudaErrorNotReady) check(ready);
        check(graphs_.launch(1));
        check(cudaEventSynchronize(graphs_.completion[1]));
        const auto end = Clock::now();
        Timing timing{ms(start, end), ms(start, pool_end), dispatch_.ms_run - cpu_start, ms(pool_end, end)};
        timing.ready = ready == cudaSuccess;
        if (profile) {
            const auto resident = graphs_.timestamps(0), combine = graphs_.timestamps(1);
            require(resident.end <= combine.start && resident.timer_resolution == combine.timer_resolution,
                    "overlapping or incomparable device envelopes");
            timing.resident = (resident.end - resident.start) * 1e-6;
            timing.combine = (combine.end - combine.start) * 1e-6;
            timing.gap = (combine.start - resident.end) * 1e-6;
        }
        return timing;
    }

    std::vector<float> validate(const Mask& mask, const std::vector<float>* cpu_ref, const std::vector<float>* gpu_ref) {
        source_.reset_touched();
        select(mask);
        run();
        check_plan(mask);
        std::vector<float> resident(rows * columns), parts(rows * columns);
        std::array<float, output_size + 2 * guard> output{};
        check(cudaMemcpy(resident.data(), gpu_parts_.as<float>(), gpu_parts_.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(output.data(), output_.as<float>(), output_.size(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < guard; ++i) {
            require(output[i] == canary && output[guard + output_size + i] == canary, "output guard");
        }
        for (int r = 0; r < rows; ++r) {
            const bool gpu_row = mask[capture_.ids[r]];
            const auto* reference = gpu_row ? gpu_ref : cpu_ref;
            for (int c = 0; c < columns; ++c) {
                const int i = r * columns + c;
                require(!gpu_row || host_parts_.as<float>()[i] == 0, "CPU wrote resident output");
                parts[i] = gpu_row ? (0.0f + resident[i]) : host_parts_.as<float>()[i];
                require(std::isfinite(parts[i]) && (!reference || (*reference)[i] == parts[i]),
                        "wrong replay expert output");
            }
        }
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < columns; ++c) {
                const int first = t * top_k;
                float expected = parts[first * columns + c] * capture_.weights[first];
                for (int j = 1; j < top_k; ++j) {
                    expected = std::fma(parts[(first + j) * columns + c], capture_.weights[first + j], expected);
                }
                const float actual = output[guard + t * columns + c];
                require(std::isfinite(actual) && std::abs(actual - expected) <= 1e-7f + 2e-6f * std::abs(expected),
                        "ordered weighted replay sum differs");
            }
        }
        return parts;
    }
};

void execute(int argc, char** argv) {
    require(argc == 9, "usage: MODE SNAPSHOT MASKS PACK SHARD GATE UP DOWN");
    const std::string_view mode = argv[1];
    const bool profile = mode == "profile";
    require(mode == "validate" || mode == "forward" || mode == "reverse" || profile, "invalid replay mode");
    const Capture capture(argv[2]);
    std::ifstream mask_file(argv[3], std::ios::binary);
    std::array<Mask, 2> masks{};
    read_exact(mask_file, masks);
    require(mask_file.peek() == std::char_traits<char>::eof(), "unexpected placement extent");
    for (const auto& mask : masks) {
        require(std::ranges::count(mask, 1) == 26 && std::ranges::all_of(mask, [](uint8_t v) { return v <= 1; }),
                "invalid resident membership");
    }

    std::string error;
    require(cpu::expert_layout_load(argv[4], layers, experts, error), "native pack layout is unavailable");
    const auto& layout = cpu::expert_layout();
    require(layout.native && layout.fmt.size() == layers, "native pack geometry differs");
    const auto& fmt = layout.fmt[layer];
    require(fmt.gu_type == 18 && fmt.d_type == 20 && fmt.n_embd == columns && fmt.n_ff == cpu::FF &&
            fmt.bytes == 2176000, "wrong layer format");
    const std::array<uint64_t, 3> offsets{std::stoull(argv[6]), std::stoull(argv[7]), std::stoull(argv[8])};
    require(offsets == std::array<uint64_t, 3>{20460359936, 20785239296, 19987579136}, "wrong layer shard offsets");
    WeightSource source(capture, argv[5], fmt, offsets);
    Replay replay(capture, source, fmt, profile);
    if (mode == "validate") {
        const Mask all_cpu{};
        Mask all_gpu;
        all_gpu.fill(1);
        const auto cpu_rows = replay.validate(all_cpu, nullptr, nullptr);
        const auto gpu_rows = replay.validate(all_gpu, nullptr, nullptr);
        for (const auto& mask : masks) replay.validate(mask, &cpu_rows, &gpu_rows);
        std::cout << "verified routes=40 experts=37 placements=2 guards=1 combine=1\n";
        return;
    }
    for (int i = 0; i < 2; ++i) {
        const int arm = i ^ (mode == "reverse");
        replay.select(masks[arm]);
        std::cout << "first arm=" << arm << " total_ms=" << replay.run(profile).total << '\n';
        for (int warm = 0; warm < 3; ++warm) replay.run(profile);
    }
    double timer_ms = 0;
    for (int i = 0; i < 128; ++i) {
        const auto start = Clock::now();
        timer_ms = std::max(timer_ms, ms(start, Clock::now()));
    }
    std::cout << "timer_ms=" << timer_ms << '\n';
    for (int batch = 0; batch < batches; ++batch) {
        const int first = (batch % 2) ^ (mode == "reverse");
        for (const int arm : {first, 1 - first}) {
            replay.select(masks[arm]);
            Timing sum;
            for (int i = 0; i < repetitions; ++i) sum.add(replay.run(profile));
            std::cout << "batch=" << batch << " arm=" << arm << " repetitions=" << repetitions
                      << " total_ms=" << sum.total << " pool_ms=" << sum.pool << " cpu_ms=" << sum.cpu
                      << " tail_ms=" << sum.after_pool << " ready=" << sum.ready
                      << " resident_ms=" << sum.resident << " combine_ms=" << sum.combine << " gap_ms=" << sum.gap << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed << std::setprecision(6);
        execute(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "decode expert replay: " << error.what() << '\n';
        return 1;
    }
}
