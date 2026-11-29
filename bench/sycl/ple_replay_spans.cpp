#include "strata/kernels/ngram.hpp"
#include "strata/ngram/prefill_record_plan.hpp"

#include <charconv>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
bool parse_u64(const char* arg, uint64_t& value) {
    const std::string_view text(arg);
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}
}  // namespace

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using namespace strata::ngram;
    uint64_t table_offset = 0, file_bytes = 0, token_count = 0, chunk_tokens = 0;
    if (argc != 5 || !parse_u64(argv[1], table_offset) || !parse_u64(argv[2], file_bytes) ||
        !parse_u64(argv[3], token_count) || !parse_u64(argv[4], chunk_tokens) ||
        token_count < 1 || token_count >= 262144 || chunk_tokens != 8192) {
        std::cerr << "usage: ple_replay_spans TABLE_OFFSET FILE_BYTES BATCHED_TOKENS CHUNK_TOKENS\n";
        return 2;
    }
    std::vector<uint32_t> rows(token_count * PLE_N_HEADS);
    const auto constants = ple_artifact_consts();
    int32_t prev[2] = {TOKEN_NULL, TOKEN_NULL};
    for (size_t i = 0; i < token_count; ++i) {
        int32_t token = 0;
        if (!(std::cin >> token) || token < 0) {
            std::cerr << "incomplete or invalid token input\n";
            return 2;
        }
        ngram_rows(&token, prev, 1, constants, rows.data() + i * PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = token;
    }
    std::cin >> std::ws;
    if (!std::cin.eof()) return 2;

    const auto chunk_rows = static_cast<uint32_t>(chunk_tokens * PLE_N_HEADS);
    const auto plan = prefill_ple_record_plan(rows, {}, table_offset, PLE_TABLE_ROWS, file_bytes,
                                             PLE_ROW_BYTES, chunk_rows,
                                             prefill_ple_record_plan_budget(rows.size(), chunk_rows));
    if (!plan || plan->reads.empty()) {
        std::cerr << "empty-cache PLE plan exceeded its bounds\n";
        return 2;
    }
    constexpr size_t samples_per_chunk = 16;
    for (size_t start = 0; start < plan->reads.size();) {
        const auto chunk = plan->reads[start].first_chunk;
        uint64_t bytes = 0;
        size_t end = start;
        while (end < plan->reads.size() && plan->reads[end].first_chunk == chunk)
            bytes += plan->reads[end++].length;
        const size_t count = end - start;
        std::cout << "chunk " << chunk << ' ' << count << ' ' << bytes << '\n';
        const size_t samples = std::min(samples_per_chunk, count);
        for (size_t i = 0; i < samples; ++i) {
            const size_t index = start + (2 * i + 1) * count / (2 * samples);
            const auto& read = plan->reads[index];
            std::cout << "span " << chunk << ' ' << read.offset << ' ' << read.length
                      << ' ' << read.required_bytes << '\n';
        }
        start = end;
    }
    return std::cout ? 0 : 1;
}
