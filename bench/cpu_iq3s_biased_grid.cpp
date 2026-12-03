// CPU-only experiment for the existing packed IQ3_S gate/up rows.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kBlocks = 10;
constexpr int kRows = 640;
constexpr int kGroups = QK_K / 32;
constexpr int kExpertCount = 32;
constexpr int kBias = 16;
constexpr double kMinimumBatchSeconds = 0.100;
constexpr size_t kGateBlocks = kRows * kBlocks;
constexpr size_t kGateBytes = kGateBlocks * sizeof(block_iq3_s);
static_assert(QK_K == 256 && sizeof(block_iq3_s) == 110);
static_assert(std::endian::native == std::endian::little);

using Activation = std::array<block_q8_K, kBlocks>;
using Expert = std::array<block_iq3_s, 2 * kGateBlocks>;
using Output = std::array<float, kRows>;

struct alignas(32) PreparedRow {
    __m256i correction[kBlocks][kGroups];
    bool has_minimum;
};

using GridTable = std::array<int32_t, 512 * 16>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

GridTable make_biased_grid() {
    GridTable table{};
    for (unsigned grid = 0; grid < 512; ++grid) {
        for (unsigned signs = 0; signs < 16; ++signs) {
            uint32_t biased_word = 0;
            for (unsigned lane = 0; lane < 4; ++lane) {
                const int magnitude = int((iq3s_grid[grid] >> (8 * lane)) & 255);
                require(magnitude > 0 && magnitude < kBias, "unexpected IQ3_S grid magnitude");
                const int weight = (signs & (1u << lane)) ? -magnitude : magnitude;
                biased_word |= uint32_t(kBias + weight) << (8 * lane);
            }
            table[16 * grid + signs] = std::bit_cast<int32_t>(biased_word);
        }
    }
    return table;
}

void prepare(const Activation& input, PreparedRow& prepared) {
    const __m256i bias = _mm256_set1_epi8(kBias);
    const __m256i minimum = _mm256_set1_epi8(std::numeric_limits<int8_t>::min());
    unsigned minimum_mask = 0;
    for (int block = 0; block < kBlocks; ++block) {
        for (int group = 0; group < kGroups; ++group) {
            const __m256i a = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(input[block].qs + 32 * group));
            prepared.correction[block][group] = _mm256_maddubs_epi16(bias, a);
            minimum_mask |= uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, minimum)));
        }
    }
    // The stock sign operation wraps -128 instead of producing +128.
    prepared.has_minimum = minimum_mask != 0;
}

__m256i biased_products(const GridTable& table, const block_iq3_s& weights, int group,
                        __m256i activation, __m256i correction) {
    const auto* codes = weights.qs + 8 * group;
    const unsigned high = weights.qh[group];
    uint32_t signs;
    std::memcpy(&signs, weights.signs + 4 * group, sizeof(signs));
    const auto entry = [&](int i) {
        const unsigned grid = codes[i] | (((high >> i) & 1u) << 8);
        return table[16 * grid + ((signs >> (4 * i)) & 15u)];
    };
    const __m256i biased = _mm256_setr_epi32(entry(0), entry(1), entry(2), entry(3),
                                           entry(4), entry(5), entry(6), entry(7));
    // A biased weight is at most 31. Even at |activation| = 127 the two-product sum fits int16.
    const __m256i pair = _mm256_sub_epi16(_mm256_maddubs_epi16(biased, activation), correction);
    const unsigned scale = (weights.scales[group / 2] >> (4 * (group & 1))) & 15;
    return _mm256_madd_epi16(pair, _mm256_set1_epi16(2 * scale + 1));
}

float scale(ggml_half h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
}

float lane_sum(__m256 lanes) {
    // Match the float reduction and block FMA order of the real CPU pair.
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(lanes, 1), _mm256_castps256_ps128(lanes));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
}

void reference(const Expert& expert, const Activation& input, Output& output) {
    using strata::kernels::cpu::NativeFmt;
    NativeFmt layout;
    layout.gu_type = 21;
    layout.gu_act = 15;
    layout.n_embd = kBlocks * QK_K;
    layout.n_ff = kRows;
    layout.gu_row = kBlocks * sizeof(block_iq3_s);
    layout.up_off = kGateBytes;
    layout.down_off = layout.bytes = 2 * kGateBytes;
    layout.act_bytes = sizeof(input);
    require(strata::kernels::cpu::iq3s_pair_gu_rows(layout, reinterpret_cast<const uint8_t*>(expert.data()),
                input.data(), output.data(), 0, kRows), "stock IQ3_S pair refused the fixture");
}

[[gnu::noinline]] void biased_gate_up(const GridTable& table, const Expert& weights,
                                    const Activation& input, const PreparedRow& prepared, Output& output) {
    if (prepared.has_minimum) {
        _mm256_zeroupper();
        reference(weights, input, output);
        return;
    }
    for (int row = 0; row < kRows; ++row) {
        const block_iq3_s* gate = weights.data() + row * kBlocks;
        const block_iq3_s* up = gate + kGateBlocks;
        __m256 gate_sum = _mm256_setzero_ps(), up_sum = _mm256_setzero_ps();
        for (int block = 0; block < kBlocks; ++block) {
            __m256i gate_int = _mm256_setzero_si256(), up_int = _mm256_setzero_si256();
            for (int group = 0; group < kGroups; ++group) {
                const __m256i a = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(input[block].qs + 32 * group));
                const auto correction = prepared.correction[block][group];
                gate_int = _mm256_add_epi32(gate_int, biased_products(table, gate[block], group, a, correction));
                up_int = _mm256_add_epi32(up_int, biased_products(table, up[block], group, a, correction));
            }
            const float input_scale = input[block].d;
            gate_sum = _mm256_fmadd_ps(_mm256_set1_ps(scale(gate[block].d) * input_scale),
                                      _mm256_cvtepi32_ps(gate_int), gate_sum);
            up_sum = _mm256_fmadd_ps(_mm256_set1_ps(scale(up[block].d) * input_scale),
                                    _mm256_cvtepi32_ps(up_int), up_sum);
        }
        const float g = lane_sum(gate_sum), u = lane_sum(up_sum);
        output[row] = (g / (1.f + std::exp(-g))) * u;
    }
    _mm256_zeroupper();
}

std::vector<Expert> read_experts(const char* shard, uint64_t gate, uint64_t up) {
    std::ifstream in(shard, std::ios::binary | std::ios::ate);
    require(bool(in), "cannot open the model shard");
    const auto bytes = in.tellg();
    require(bytes > 0 && gate <= uint64_t(bytes) && up <= uint64_t(bytes)
            && kExpertCount * kGateBytes <= uint64_t(bytes) - gate
            && kExpertCount * kGateBytes <= uint64_t(bytes) - up
            && (gate < up ? up - gate : gate - up) >= kExpertCount * kGateBytes,
            "gate or up projection extends outside the shard");
    std::vector<Expert> experts(kExpertCount);
    for (int i = 0; i < kExpertCount; ++i) {
        in.seekg(std::streamoff(gate + i * kGateBytes));
        in.read(reinterpret_cast<char*>(experts[i].data()), kGateBytes);
        in.seekg(std::streamoff(up + i * kGateBytes));
        in.read(reinterpret_cast<char*>(experts[i].data() + kGateBlocks), kGateBytes);
        require(bool(in), "short expert projection read");
    }
    return experts;
}

std::array<Activation, 4> make_activations() {
    std::array<Activation, 4> inputs{};
    uint32_t state = 731;
    for (auto& input : inputs) {
        for (auto& block : input) {
            block.d = 0.000244140625f;
            for (auto& v : block.qs) {
                state = state * 1664525u + 1013904223u;
                v = int((state >> 16) % 255) - 127;
            }
        }
    }
    return inputs;
}

void validate(const GridTable& table, const std::vector<Expert>& experts, const Activation& input, bool fallback) {
    PreparedRow prepared;
    prepare(input, prepared);
    require(prepared.has_minimum == fallback, "unexpected minimum-activation fallback");
    Output stock, candidate;
    for (const auto& expert : experts) {
        reference(expert, input, stock);
        biased_gate_up(table, expert, input, prepared, candidate);
        for (int row = 0; row < kRows; ++row) {
            require(std::isfinite(stock[row]) && std::bit_cast<uint32_t>(stock[row]) == std::bit_cast<uint32_t>(candidate[row]),
                    "gate/up float bits changed");
        }
    }
}

void verify_timer() {
    using Clock = std::chrono::steady_clock;
    constexpr int reads = 10000;
    auto last = Clock::now();
    const auto begin = last;
    for (int i = 0; i < reads; ++i) {
        const auto now = Clock::now();
        require(now >= last, "nonmonotonic batch timer");
        last = now;
    }
    const double seconds = std::chrono::duration<double>(last - begin).count() / reads;
    require(seconds > 0 && 2 * seconds < kMinimumBatchSeconds * .001, "batch timer overhead exceeds 0.1 percent");
    std::printf("timer_seconds=%.12f\n", seconds);
}

void time_case(const GridTable& table, const std::vector<Expert>& weights, const std::array<Activation, 4>& inputs,
               bool candidate, int expert_count, int passes) {
    Output out;
    PreparedRow prepared;
    double checksum = 0;
    for (int sample = -1; sample < 5; ++sample) {
        const auto begin = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass) {
            const auto& input = inputs[pass % inputs.size()];
            if (candidate) prepare(input, prepared);
            for (int e = 0; e < expert_count; ++e) {
                if (candidate) biased_gate_up(table, weights[e], input, prepared, out);
                else reference(weights[e], input, out);
                checksum += out[(pass + e) % kRows];
            }
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (sample >= 0) {
            require(elapsed >= kMinimumBatchSeconds && std::isfinite(checksum), "short or invalid timing batch");
            std::printf("experts=%d sample=%d seconds=%.9f ns_per_expert=%.3f checksum=%.17g\n",
                        expert_count, sample, elapsed, elapsed * 1e9 / (expert_count * passes), checksum);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 5, "use: cpu_iq3s_biased_grid 0|1 shard gate_offset up_offset");
        const std::string_view arm(argv[1]);
        require(arm == "0" || arm == "1", "select reference or biased grid");
        const auto weights = read_experts(argv[2], std::stoull(argv[3]), std::stoull(argv[4]));
        const auto table = make_biased_grid();
        const auto inputs = make_activations();
        for (const auto& input : inputs) validate(table, weights, input, false);
        auto minimum = inputs.front();
        minimum.front().qs[7] = std::numeric_limits<int8_t>::min();
        validate(table, weights, minimum, true);
        std::puts("32 experts, four activation rows and the -128 fallback matched bitwise");
        verify_timer();
        time_case(table, weights, inputs, arm == "1", 6, 128);
        time_case(table, weights, inputs, arm == "1", kExpertCount, 24);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return EXIT_FAILURE;
    }
}
