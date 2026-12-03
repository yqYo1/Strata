// Main-authored; repository LICENSE applies. CPU metadata contract only.
#include "strata/prefill/moe_upload_census.hpp"
#include <string>
#include <utility>

int main() {
    using strata::prefill::detail::MoeUploadCensus;
    using strata::prefill::detail::MoeRollingUploadCensus;
    using strata::prefill::detail::MoeWindowRoutes;
    MoeUploadCensus census;
    census.record(640, true);
    census.record(1280, false);
    census.record(8192, true);
    for (int rows : {-1, 0, 8193}) {
        bool refused = false;
        try { census.record(rows, true); }
        catch (const std::invalid_argument&) { refused = true; }
        if (!refused) return 1;
    }
    if (census.upload_count != 2 || census.hit_count != 1) return 2;
    FILE* file = std::tmpfile();
    if (!file) return 3;
    if (!census.emit_after_checked_drain(file, 7, 0, 32768, 22, 20, 1971200)) return 4;
    std::rewind(file);
    char data[4096]{};
    const auto bytes = std::fread(data, 1, sizeof(data) - 1, file);
    std::fclose(file);
    const std::string text(data, bytes);
    for (const char* expected : {"\"accepted_uploads\":2", "\"cache_hits\":1",
            "\"requested_upload_bytes\":3942400", "\"accepted_upload_rows_histogram\":[[640,1],[8192,1]]",
            "\"cache_hit_rows_histogram\":[[1280,1]]", "\"gu_type\":22,\"down_type\":20"})
        if (text.find(expected) == std::string::npos) return 5;
    MoeUploadCensus empty;
    if (empty.emit_after_checked_drain(stdout, 0, 0, 32768, 22, 20, 1971200)) return 6;
    for (int i = 0; i < 512; ++i) empty.record(1, i % 2 == 0);
    bool refused = false;
    try { empty.record(1, true); }
    catch (const std::invalid_argument&) { refused = true; }
    if (!refused) return 7;

    const int32_t ids[] = {10,2,3,4,5,6,7,8,9,511, 10,2,3,4,5,6,7,8,9,0, 10,2,3,4,5,6,7,8,9,1};
    const auto routes = MoeWindowRoutes::build_accum(3, ids, std::size(ids));
    MoeUploadCensus demand;
    for (int32_t count : routes->counts()) if (count) demand.record(count, true);
    file = std::tmpfile();
    if (!file) return 8;
    const bool valid = demand.emit_first_routes_after_checked_drain(file, 47, 262141, *routes);
    const bool invalid = demand.emit_first_routes_after_checked_drain(file, 47, 262142, *routes) ||
        census.emit_first_routes_after_checked_drain(file, 47, 0, *routes);
    std::rewind(file);
    const auto first_bytes = std::fread(data, 1, sizeof(data) - 1, file);
    std::fclose(file);
    const std::string first_routes(data, first_bytes);
    if (!valid || invalid || first_routes !=
            "strata MoE first-route census: {\"version\":1,\"layer\":47,\"first_row\":262141,\"rows\":3,\"experts\":"
            "[[0,1],[1,2],[2,0],[3,0],[4,0],[5,0],[6,0],[7,0],[8,0],[9,0],[10,0],[511,0]]}\n") return 9;

    MoeRollingUploadCensus rolling;
    rolling.record_ticket(true, true);
    rolling.record_job(6640, true, true);
    rolling.record_ticket(true, false);
    rolling.record_job(8192, true, true);
    rolling.record_job(211, true, false);
    rolling.record_ticket(true, false);
    rolling.record_job(4000, true, true);
    rolling.record_ticket(false, true);
    if (rolling.permanent_uploads != 1 || rolling.rotating_uploads != 2 || rolling.hits != 1 ||
        rolling.fused_predecessors[6640] != 1 || rolling.fused_predecessors[8192] != 0 ||
        rolling.other_predecessor != 1 || rolling.no_predecessor != 0) return 10;
    MoeRollingUploadCensus cold;
    cold.record_ticket(true, false);
    if (cold.no_predecessor != 1 || cold.rotating_uploads != 1) return 11;
    bool refused_rows = false, refused_ticket = false;
    try { rolling.record_job(8193, true, true); }
    catch (const std::invalid_argument&) { refused_rows = true; }
    try { rolling.record_ticket(false, false); }
    catch (const std::invalid_argument&) { refused_ticket = true; }
    if (!refused_rows || !refused_ticket) return 12;
    file = std::tmpfile();
    if (!file) return 13;
    const bool printed = rolling.emit_after_checked_drain(file, 47, 253951, 8193, 22, 20, 1971200, 2);
    const bool invalid_slot = rolling.emit_after_checked_drain(file, 47, 253951, 8193, 22, 20, 1971200, 1);
    std::rewind(file);
    const auto rolling_bytes = std::fread(data, 1, sizeof(data) - 1, file);
    std::fclose(file);
    const std::string rolling_report(data, rolling_bytes);
    if (!printed || invalid_slot || rolling_report !=
            "strata MoE rolling census: {\"version\":1,\"layer\":47,\"first_row\":253951,\"rows\":8193,"
            "\"gu_type\":22,\"down_type\":20,\"blob_bytes\":1971200,\"slots\":2,"
            "\"permanent_uploads\":1,\"rotating_uploads\":2,\"cache_hits\":1,\"no_predecessor\":0,"
            "\"other_predecessor\":1,\"final_drain\":\"checked\",\"fused_predecessor_rows\":[[6640,1]]}\n") return 14;

    // Each record uses the same immutable route owner at a different absolute
    // position. The middle window straddles the 253952 tail cutoff.
    using strata::prefill::detail::emit_moe_rank_counts_after_checked_drain;
    for (const auto& [start, tail_rows] : std::array<std::pair<int64_t, int>, 3>{{
            {0, 0}, {253951, 2}, {262141, 3}}}) {
        file = std::tmpfile();
        if (!file) return 15;
        const bool emitted = emit_moe_rank_counts_after_checked_drain(file, 47, start, 262144, *routes);
        const bool invalid_rank = emit_moe_rank_counts_after_checked_drain(file, 47, 262142, 262144, *routes) ||
            emit_moe_rank_counts_after_checked_drain(file, 48, 0, 262144, *routes);
        std::rewind(file);
        const auto rank_bytes = std::fread(data, 1, sizeof(data) - 1, file);
        std::fclose(file);
        const std::string rank_report(data, rank_bytes);
        if (!emitted || invalid_rank ||
            rank_report.find("\"first_row\":" + std::to_string(start) + ",\"rows\":3") == std::string::npos ||
            rank_report.find("\"tail_rows\":" + std::to_string(tail_rows) + ',') == std::string::npos ||
            rank_report.find("\"counts\":[1,1,3,3,3,3,3,3,3,3,3,0,") == std::string::npos ||
            rank_report.find(tail_rows == 0 ? "\"tail_counts\":[0,0,0,0," :
                tail_rows == 2 ? "\"tail_counts\":[1,1,2,2," : "\"tail_counts\":[1,1,3,3,") == std::string::npos ||
            !rank_report.ends_with(tail_rows == 3 ? ",1]}\n" : ",0]}\n")) return 16;
    }
    std::puts("MoE census host controls passed: literal upload/hit/byte/format bins;invalid rows;empty frame;512expert bound. No GPU qualification.");
    return 0;
}
