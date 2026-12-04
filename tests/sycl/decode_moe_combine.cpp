// Main-authored for Strata. Repository LICENSE applies.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/sycl/runtime.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace {
using strata::sycl_backend::Allocation;
using strata::sycl_backend::MemoryKind;
using strata::sycl_backend::runtime_for;
using namespace strata::kernels;
namespace compat = strata::sycl_backend::compat;

constexpr int tokens = 4, experts = 10, columns = 2560;
constexpr int rows = tokens * experts, parts = rows * columns, outputs = tokens * columns;
constexpr int half_tokens = tokens / 2, half_rows = half_tokens * experts;
constexpr int first_half_meta = rows + 1, second_half_meta = first_half_meta + half_rows + 1;
constexpr int split_metadata_entries = second_half_meta + half_rows + 1;
constexpr int guard = 16, batches = 4, replays = 512;
constexpr float sentinel = -7103.0f;
using Clock = std::chrono::steady_clock;
enum class Comparison { stock_to_mapped, mapped_to_copy, all_three, publication, shared_plan, host_reduction };
constexpr int empty_hit_counts[] = {0};
constexpr int stock_hit_counts[] = {0, 1, 2, 3, 4, 5, 10, 39, rows};
constexpr int legacy_hit_counts[] = {0, 4, 10, 20, 39, rows};
constexpr std::array<std::array<int, 3>, 6> three_arm_orders{{
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
}};

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
void check(cudaError_t code, const char* action) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(action) + " " + cudaGetErrorString(code));
}
void retire(cudaError_t code) noexcept {
    if (code != cudaSuccess) std::abort();
}

class Graphs {
    cudaGraph_t recording_ = nullptr;
    bool capturing_ = false;
    std::array<cudaGraphExec_t, 3> executable_{};
    cudaEvent_t completion_ = nullptr;
public:
    cudaStream_t stream = nullptr;
    void open() {
        check(cudaStreamCreate(&stream), "stream");
        check(cudaEventCreateWithFlags(&completion_, cudaEventDisableTiming), "completion");
    }
    ~Graphs() {
        if (capturing_) retire(cudaStreamEndCapture(stream, &recording_));
        if (stream) retire(cudaStreamSynchronize(stream));
        for (auto graph : executable_)
            if (graph) retire(cudaGraphExecDestroy(graph));
        if (recording_) retire(cudaGraphDestroy(recording_));
        if (completion_) retire(cudaEventDestroy(completion_));
        if (stream) retire(cudaStreamDestroy(stream));
    }
    template<class Record> void capture(int arm, size_t expected_nodes, Record record) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        capturing_ = true;
        record(stream);
        check(cudaStreamEndCapture(stream, &recording_), "end capture");
        capturing_ = false;
        size_t actual = 0;
        check(cudaGraphGetNodes(recording_, nullptr, &actual), "graph nodes");
        require(actual == expected_nodes, "ordinary graph topology changed");
        check(cudaGraphInstantiate(&executable_[arm], recording_, 0ull), "instantiate graph");
        check(cudaGraphDestroy(recording_), "retire source graph");
        recording_ = nullptr;
    }
    void replay(int arm) {
        check(compat::graph_launch_with_completion(executable_[arm], stream, completion_), "launch");
        check(cudaEventSynchronize(completion_), "replay completion");
    }
    void enqueue(int arm) {
        check(cudaGraphLaunch(executable_[arm], stream), "enqueue without host wait");
    }
};

float part_value(size_t index, int seed) {
    if ((index + seed) % 31 == 0) return -0.0f;
    return float(int((index * 37 + seed * 17) % 379) - 189) / 43.0f;
}
float weight_value(int row) {
    return float(row % 9 - 4) / 23.0f;
}

using HostReduction = void(*)(const float*, const float*, float*);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
void reduce_cpu_experts(const float* parts, const float* weights, float* sums) {
    constexpr int lanes = 8, vectors = 4, tile = lanes * vectors;
    static_assert(columns % tile == 0);
    for (int token = 0; token < tokens; ++token) {
        const float* token_parts = parts + token * experts * columns;
        const float* token_weights = weights + token * experts;
        __m256 w[experts];
        for (int expert = 0; expert < experts; ++expert) w[expert] = _mm256_set1_ps(token_weights[expert]);
        for (int column = 0; column < columns; column += tile) {
            // Parallel output columns keep the original expert order for each lane.
            __m256 accumulators[vectors];
            for (int v = 0; v < vectors; ++v)
                accumulators[v] = _mm256_mul_ps(_mm256_loadu_ps(token_parts + column + v * lanes), w[0]);
            for (int expert = 1; expert < experts; ++expert) {
                const float* input = token_parts + expert * columns + column;
                for (int v = 0; v < vectors; ++v)
                    accumulators[v] = _mm256_fmadd_ps(_mm256_loadu_ps(input + v * lanes), w[expert], accumulators[v]);
            }
            for (int v = 0; v < vectors; ++v)
                _mm256_storeu_ps(sums + token * columns + column + v * lanes, accumulators[v]);
        }
    }
    _mm256_zeroupper();
}
#endif

HostReduction host_reduction() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return reduce_cpu_experts;
#endif
    throw std::runtime_error("host reduction fixture requires x86 AVX2 and FMA");
}

void run(std::string_view mode, Comparison comparison) {
    const bool host_reduce = comparison == Comparison::host_reduction;
    const bool all_three = comparison == Comparison::all_three || host_reduce;
    const auto reduce = host_reduce ? host_reduction() : nullptr;
    const bool mapped_to_copy = comparison == Comparison::mapped_to_copy;
    const bool shared_plan = comparison == Comparison::shared_plan;
    const bool publication = comparison == Comparison::publication || shared_plan;
    const int arm_count = all_three ? 3 : 2;
    const int copy_arm = all_three && !host_reduce ? 2 : 1;
    const int replay_count = host_reduce ? 2048 : replays;
    const bool include_copy = all_three || mapped_to_copy;
    auto runtime = runtime_for();
    Allocation host(runtime, parts * sizeof(float), MemoryKind::Host);
    Allocation host_sums;
    float* sums = nullptr;
    if (host_reduce) {
        host_sums = Allocation(runtime, (outputs + 2 * guard) * sizeof(float), MemoryKind::Host);
        sums = host_sums.as<float>() + guard;
        std::fill_n(sums - guard, outputs + 2 * guard, sentinel);
    }
    std::array<Allocation, 2> host_halves;
    if (publication)
        for (auto& half : host_halves)
            half = Allocation(runtime, half_rows * columns * sizeof(float), MemoryKind::Host);
    Allocation gpu(runtime, parts * sizeof(float), MemoryKind::Device);
    Allocation assembled(runtime, parts * sizeof(float), MemoryKind::Device);
    const int metadata_entries = publication && !shared_plan ? split_metadata_entries : rows + 1;
    Allocation meta(runtime, metadata_entries * sizeof(int32_t), MemoryKind::Device);
    Allocation weights(runtime, rows * sizeof(float), MemoryKind::Device);
    Allocation shared(runtime, outputs * sizeof(float), MemoryKind::Device);
    Allocation result(runtime, (outputs + 2 * guard) * sizeof(float), MemoryKind::Device);
    Graphs graphs; // Retire all graph/stream owners before freeing any pointer.
    graphs.open();
    float* cpu = host.as<float>();
    float* device = gpu.as<float>();
    float* stage = assembled.as<float>();
    int32_t* hits = meta.as<int32_t>();
    float* out = result.as<float>() + guard;
    auto capture_fused = [&](int arm, const float* cpu_input) {
        graphs.capture(arm, 1, [&](void* stream) {
            decode_moe_combine_mapped_rows(cpu_input, device, hits + 1, hits,
                                           weights.as<float>(), shared.as<float>(), out, stream);
        });
    };
    auto capture_stock = [&](int arm, const float* cpu_input, int first_token, int token_count, int meta_offset) {
        const int first_row = first_token * experts;
        const int span_rows = token_count * experts;
        const int part_offset = first_row * columns;
        const int output_offset = first_token * columns;
        graphs.capture(arm, 3, [&](void* stream) {
            copy_rows_from_mapped(stage + part_offset, cpu_input, span_rows, columns,
                                  hits + meta_offset + 1, hits + meta_offset, stream);
            moe_hit_add(stage + part_offset, device + part_offset, hits + meta_offset + 1,
                         hits + meta_offset, span_rows, columns, stream);
            native_moe_combine_multi(stage + part_offset, weights.as<float>() + first_row,
                                     shared.as<float>() + output_offset, out + output_offset,
                                     columns, experts, token_count, stream);
        });
    };
    if (mapped_to_copy) {
        capture_fused(0, cpu);
    } else {
        capture_stock(0, cpu, 0, tokens, 0);
    }
    if (shared_plan) {
        for (int half = 0; half < 2; ++half) {
            const int first = half * half_tokens;
            graphs.capture(half + 1, 1, [&](void* stream) {
                decode_moe_combine_mapped_half(first, host_halves[half].as<float>(), device,
                    hits + 1, hits, weights.as<float>() + first * experts,
                    shared.as<float>() + first * columns, out + first * columns, stream);
            });
        }
    } else if (publication) {
        capture_stock(1, host_halves[0].as<float>(), 0, half_tokens, first_half_meta);
        capture_stock(2, host_halves[1].as<float>(), half_tokens, half_tokens, second_half_meta);
    } else {
        capture_fused(1, mapped_to_copy || host_reduce ? stage : cpu);
        if (host_reduce) {
            graphs.capture(2, 1, [&](void* stream) {
                add_inplace(out, shared.as<float>(), outputs, stream);
            });
        } else if (all_three) capture_fused(2, stage);
    }

    std::vector<float> gpu_input(parts), shared_input(outputs), output(outputs + 2 * guard, sentinel);
    std::array<std::vector<float>, 2> cpu_inputs{std::vector<float>(parts), std::vector<float>(parts)};
    std::array<int32_t, split_metadata_entries> metadata{};
    std::array<float, rows> weight_input{};
    for (int row = 0; row < rows; ++row) weight_input[row] = weight_value(row);
    for (int i = 0; i < outputs; ++i) shared_input[i] = part_value(i, 17);
    auto upload = [&](void* dst, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, graphs.stream), "fixture upload");
    };
    auto replay = [&](int arm) {
        // The copy and graph share the ordered stream. Replay waits before
        // the caller overwrites the host publication for the next iteration.
        if (host_reduce && arm == 2) {
            reduce(cpu, weight_input.data(), sums);
            upload(out, sums, outputs * sizeof(float));
        } else if (include_copy && arm == copy_arm) upload(stage, cpu, host.size());
        graphs.replay(arm);
    };
    upload(weights.data(), weight_input.data(), weights.size());
    upload(shared.data(), shared_input.data(), shared.size());
    auto hit_counts = std::span<const int>(legacy_hit_counts);
    if (all_three || publication) hit_counts = stock_hit_counts;
    if (host_reduce) hit_counts = empty_hit_counts;
    for (int count : hit_counts) {
        if (mode != "validate" && ((!all_three && count == 0) || count > 20)) continue;
        metadata.fill(-1);
        metadata[0] = count;
        std::array<bool, rows> resident{};
        for (int hit = 0; hit < count; ++hit) {
            const int row = (hit * 7 + count) % rows;
            resident[row] = true;
            metadata[hit + 1] = row;
        }
        if (publication && !shared_plan) {
            for (int first : {0, half_rows}) {
                const int offset = first == 0 ? first_half_meta : second_half_meta;
                int cut_hits = 0;
                for (int row = 0; row < half_rows; ++row)
                    if (resident[first + row]) metadata[offset + 1 + cut_hits++] = row;
                metadata[offset] = cut_hits;
            }
        }
        for (size_t i = 0; i < parts; ++i) {
            const float value = part_value(i, count);
            const float poison = std::numeric_limits<float>::quiet_NaN();
            cpu[i] = resident[i / columns] ? poison : value;
            gpu_input[i] = resident[i / columns] ? value : poison;
            cpu_inputs[0][i] = value;
            cpu_inputs[1][i] = part_value(i, count + 71);
        }
        upload(meta.data(), metadata.data(), meta.size());
        upload(gpu.data(), gpu_input.data(), gpu.size());
        check(cudaStreamSynchronize(graphs.stream), "publish case");

        auto publish_cpu_rows = [&](float* destination, int version, int begin, int end) {
            for (int row = begin; row < end; ++row)
                if (!resident[row])
                    std::memcpy(destination + (row - begin) * columns, cpu_inputs[version].data() + row * columns,
                                columns * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
        };
        auto reset_output = [&] {
            std::fill(output.begin(), output.end(), sentinel);
            upload(result.data(), output.data(), result.size());
        };
        auto verify_output = [&](int version, int complete_tokens) {
            check(cudaMemcpyAsync(output.data(), result.data(), result.size(),
                                  cudaMemcpyDeviceToHost, graphs.stream), "readback");
            check(cudaStreamSynchronize(graphs.stream), "readback completion");
            for (int i = 0; i < guard; ++i)
                require(output[i] == sentinel && output[guard + outputs + i] == sentinel, "output guard moved");
            for (int i = 0; i < outputs; ++i) {
                if (i >= complete_tokens * columns) {
                    require(output[guard + i] == sentinel, "unpublished output modified");
                    continue;
                }
                const int first = i / columns * experts;
                const int column = i % columns;
                auto part = [&](int row) {
                    const int seed = count + (resident[row] ? 0 : 71 * version);
                    const float value = part_value(row * columns + column, seed);
                    return resident[row] ? 0.0f + value : value;
                };
                float sum = part(first) * weight_value(first);
                for (int row = first + 1; row < first + experts; ++row)
                    sum = std::fma(part(row), weight_value(row), sum);
                const float expected = sum + shared_input[i];
                require(std::bit_cast<uint32_t>(expected) == std::bit_cast<uint32_t>(output[guard + i]),
                        "ordered FP32 combine or row source differs");
            }
        };
        if (publication) {
            const float poison = std::numeric_limits<float>::quiet_NaN();
            float* first = host_halves[0].as<float>();
            float* second = host_halves[1].as<float>();
            auto publish_first = [&](int version) {
                std::fill_n(first, half_rows * columns, poison);
                std::fill_n(second, half_rows * columns, poison);
                reset_output();
                publish_cpu_rows(first, version, 0, half_rows);
            };
            for (int version : {0, 1}) {
                publish_cpu_rows(cpu, version, 0, rows);
                reset_output();
                replay(0);
                verify_output(version, tokens);

                publish_first(version);
                graphs.replay(1);
                verify_output(version, half_tokens);
                publish_cpu_rows(second, version, half_rows, rows);
                graphs.replay(2);
                verify_output(version, tokens);

                publish_first(version);
                graphs.enqueue(1);
                // The GPU reads a different Host-USM allocation. The ordered
                // queue retires both before either allocation is reused.
                publish_cpu_rows(second, version, half_rows, rows);
                graphs.replay(2);
                verify_output(version, tokens);
            }
            continue;
        }
        for (int arm = 0; arm < arm_count; ++arm)
            for (int version : {0, 1}) {
                publish_cpu_rows(cpu, version, 0, rows);
                reset_output();
                replay(arm);
                verify_output(version, tokens);
            }

        if (mode == "validate") continue;
        const int start = mode == "time-reverse" ? 1 : 0;
        const int order_start = mode == "time-rotated" ? 2 : 3 * start;
        const int batch_count = all_three ? static_cast<int>(three_arm_orders.size()) : batches;
        for (int batch = 0; batch < batch_count; ++batch) {
            const int first = start ^ (batch % 2);
            const std::array<int, 3> pair_order{first, 1 - first, 2};
            const auto& order = all_three ? three_arm_orders[(order_start + batch) % batch_count] : pair_order;
            for (int index = 0; index < arm_count; ++index) {
                const int arm = order[index];
                Clock::duration elapsed{}, full{}, empty{};
                for (int i = 0; i < replay_count; ++i) {
                    const auto publish_begin = Clock::now();
                    publish_cpu_rows(cpu, i % 2, 0, rows);
                    const auto begin = Clock::now();
                    replay(arm);
                    const auto end = Clock::now();
                    elapsed += end - begin;
                    full += end - publish_begin;
                    const auto empty_begin = Clock::now();
                    empty += Clock::now() - empty_begin;
                }
                const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
                const double full_ms = std::chrono::duration<double, std::milli>(full).count();
                const double empty_ms = std::chrono::duration<double, std::milli>(empty).count();
                require(ms >= 10.0 && empty_ms <= ms * 0.01, "ineligible timing batch or timer overhead");
                std::cout << "decode MoE combine hits=" << count << " batch=" << batch
                          << " arm=" << arm << " replays=" << replay_count << " ms="
                          << std::fixed << std::setprecision(6) << ms << " full_ms=" << full_ms
                          << " empty_ms=" << empty_ms;
                if (include_copy) {
                    size_t copy_bytes = arm == copy_arm ? host.size() : 0;
                    if (host_reduce && arm == 2) copy_bytes = outputs * sizeof(float);
                    std::cout << " cpu_copy_bytes_per_replay=" << copy_bytes;
                }
                std::cout << '\n';
            }
        }
    }
    if (host_reduce)
        for (int i = 0; i < guard; ++i)
            require(sums[i - guard] == sentinel && sums[outputs + i] == sentinel, "host reduction guard moved");
    if (mode == "validate" && !publication && !host_reduce) {
        // The regular dispatcher publishes each output slot once. Exercise
        // a malformed list separately, where the old scatter has no contract.
        metadata[0] = 2;
        metadata[1] = metadata[2] = 0;
        std::fill_n(cpu, parts, 1.0f);
        upload(meta.data(), metadata.data(), meta.size());
        for (int arm = 1; arm < arm_count; ++arm) {
            replay(arm);
            check(cudaMemcpyAsync(output.data(), result.data(), result.size(),
                                  cudaMemcpyDeviceToHost, graphs.stream), "malformed list readback");
            check(cudaStreamSynchronize(graphs.stream), "malformed list completion");
            for (int i = 0; i < outputs; ++i)
                require(i < columns ? std::isnan(output[guard + i]) : std::isfinite(output[guard + i]),
                        "duplicate destination was not rejected for its token");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool compare_copy = argc == 3 && std::string_view(argv[2]) == "--compare-copy";
        const bool compare_stock = argc == 3 && std::string_view(argv[2]) == "--compare-stock";
        const bool publication = argc == 3 && std::string_view(argv[2]) == "--check-publication";
        const bool shared_plan = argc == 3 && std::string_view(argv[2]) == "--check-shared-plan";
        const bool host_reduce = argc == 3 && std::string_view(argv[2]) == "--compare-host-reduction";
        const std::string_view mode = (argc == 2 || compare_copy || compare_stock || publication || shared_plan || host_reduce)
                                    ? argv[1] : "";
        require(!(publication || shared_plan) || mode == "validate", "publication fixture only supports validate");
        require(mode == "validate" || mode == "time-forward" || mode == "time-reverse"
                || ((compare_stock || host_reduce) && mode == "time-rotated"), "select a valid combine comparison and mode");
        Comparison comparison = Comparison::stock_to_mapped;
        if (compare_copy) comparison = Comparison::mapped_to_copy;
        if (compare_stock) comparison = Comparison::all_three;
        if (publication) comparison = Comparison::publication;
        if (shared_plan) comparison = Comparison::shared_plan;
        if (host_reduce) comparison = Comparison::host_reduction;
        run(mode, comparison);
        std::cout << "decode MoE combine numerical=PASS guards=PASS nodes="
                  << (publication ? "3/3/3" : (compare_stock || shared_plan || host_reduce) ? "3/1/1" : compare_copy ? "1/1" : "3/1")
                  << " completed=1\n";
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
