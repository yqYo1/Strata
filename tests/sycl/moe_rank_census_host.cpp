// Main-authored; repository LICENSE applies. Reads host route metadata only.
#include "strata/prefill/moe_upload_census.hpp"

#include <array>
#include <string>

int main() {
    using strata::prefill::detail::MoeWindowRoutes;
    using strata::prefill::detail::emit_moe_rank_counts_after_checked_drain;
    constexpr int32_t ids[] = {
        10,2,3,4,5,6,7,8,9,511,
        10,2,3,4,5,6,7,8,9,0,
        10,2,3,4,5,6,7,8,9,1,
    };
    const auto routes = MoeWindowRoutes::build_accum(3, ids, std::size(ids));
    struct Case {
        int64_t start;
        int tail_rows;
        const char* tail_prefix;
        const char* tail_suffix;
    };
    // Keep the same route owner while moving the absolute window across
    // the 253952 cutoff. The last case occupies the final context slot.
    constexpr Case cases[] = {
        {0, 0, "\"tail_counts\":[0,0,0,0,", ",0]}\n"},
        {253951, 2, "\"tail_counts\":[1,1,2,2,", ",0]}\n"},
        {262141, 3, "\"tail_counts\":[1,1,3,3,", ",1]}\n"},
    };
    for (const auto& [start, tail_rows, prefix, suffix] : cases) {
        FILE* file = std::tmpfile();
        if (!file) return 1;
        const bool emitted = emit_moe_rank_counts_after_checked_drain(file, 47, start, 262144, *routes);
        const bool invalid = emit_moe_rank_counts_after_checked_drain(file, 47, 262142, 262144, *routes) ||
            emit_moe_rank_counts_after_checked_drain(file, 48, 0, 262144, *routes);
        std::rewind(file);
        std::array<char, 8192> data{};
        const size_t size = std::fread(data.data(), 1, data.size(), file);
        std::fclose(file);
        const std::string report(data.data(), size);
        if (!emitted || invalid || !report.starts_with("strata MoE rank census: ") ||
            report.find("\"first_row\":" + std::to_string(start) + ",\"rows\":3") == std::string::npos ||
            report.find("\"tail_rows\":" + std::to_string(tail_rows) + ',') == std::string::npos ||
            report.find("\"counts\":[1,1,3,3,3,3,3,3,3,3,3,0,") == std::string::npos ||
            report.find(prefix) == std::string::npos || !report.ends_with(suffix)) return 2;
    }
    std::puts("MoE rank census host controls passed: before, across and after the tail cutoff; invalid geometry.");
    return 0;
}
