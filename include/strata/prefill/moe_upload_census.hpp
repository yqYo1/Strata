#pragma once
// Main-authored; repository LICENSE applies. Host metadata only: no SYCL,
// GPU events, extra device readback, or change to the expert execution order.
#include "strata/prefill/moe_window_routes.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::prefill::detail {

inline bool moe_upload_census_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_CENSUS");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_CENSUS must be0 or1");
    }();
    return enabled;
}

inline int64_t moe_rank_census_end() {
    static const int64_t end = []() -> int64_t {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_RANK_END");
        if (!value) return 0;
        const char* last = value + std::strlen(value);
        int64_t parsed = 0;
        const auto result = std::from_chars(value, last, parsed);
        if (result.ec != std::errc{} || result.ptr != last || parsed < 0 || parsed > 262144)
            throw std::invalid_argument("prefill MoE rank census end must be a position in [0,262144]");
        return parsed;
    }();
    return end;
}

// Call after the existing HC drain, before releasing the immutable routes.
// The observer uses absolute positions to keep the tail cutoff across passes.
inline bool emit_moe_rank_counts_after_checked_drain(FILE* out, int64_t layer,
        int64_t first, int64_t end, const MoeWindowRoutes& routes) {
    const int64_t rows = routes.rows();
    if (!out || layer < 0 || layer >= 48 || first < 0 || end < 1 || end > 262144 ||
        rows < 1 || first > end - rows)
        return false;
    const int64_t tail_start = std::max<int64_t>(0, end - 8192);
    const int32_t cut = static_cast<int32_t>(std::clamp(tail_start - first, int64_t{0}, rows));
    const auto& counts = routes.counts();
    const auto& offsets = routes.offsets();
    const auto& source = routes.source_rows();
    std::array<int32_t, MoeWindowRoutes::experts> tail{};
    int64_t full_entries = 0, tail_entries = 0;
    for (size_t expert = 0; expert < counts.size(); ++expert) {
        const auto begin = source.begin() + offsets[expert];
        const auto last = source.begin() + offsets[expert + 1];
        if (cut == 0) tail[expert] = counts[expert];
        else if (cut < rows)
            tail[expert] = static_cast<int32_t>(last - std::lower_bound(begin, last, cut));
        full_entries += counts[expert];
        tail_entries += tail[expert];
    }
    if (full_entries != rows * MoeWindowRoutes::top_k || tail_entries != (rows - cut) * MoeWindowRoutes::top_k)
        return false;

    std::string record = "strata MoE rank census: {\"version\":1,\"layer\":" + std::to_string(layer) +
        ",\"first_row\":" + std::to_string(first) + ",\"rows\":" + std::to_string(rows) +
        ",\"end\":" + std::to_string(end) + ",\"tail_rows\":" + std::to_string(rows - cut);
    record.reserve(8192);
    const auto append_counts = [&](const char* name, const auto& values) {
        record += name;
        for (size_t expert = 0; expert < values.size(); ++expert) {
            if (expert) record += ',';
            record += std::to_string(values[expert]);
        }
        record += ']';
    };
    append_counts(",\"counts\":[", counts);
    append_counts(",\"tail_counts\":[", tail);
    record += "}\n";
    return std::fwrite(record.data(), 1, record.size(), out) == record.size();
}

struct MoeUploadCensus {
    std::array<uint32_t, 8193> uploads{}, hits{};
    uint32_t upload_count = 0, hit_count = 0;

    // Called exactly once on the first job of each nonempty expert, after its
    // upload was accepted or its private-bank cache hit was established.
    void record(int64_t rows, bool upload) {
        if (rows < 1 || rows > 8192 || upload_count + hit_count >= 512)
            throw std::invalid_argument("MoE census: invalid first-job geometry");
        ++(upload ? uploads : hits)[size_t(rows)];
        ++(upload ? upload_count : hit_count);
    }

    // The caller MUST have completed the existing checked HC-write drain.
    // These counts describe accepted uploads, not measured physical bus bytes.
    bool emit_after_checked_drain(FILE* out, int64_t layer, int64_t first,
            int64_t rows, int gu_type, int down_type, uint64_t blob_bytes) const noexcept {
        if (!out || layer < 0 || layer >= 48 || first < 0 || rows < 1 ||
            rows > 262144 || first > 262144 - rows || !blob_bytes ||
            blob_bytes > (16u << 20) || upload_count + hit_count == 0)
            return false;
        if (std::fprintf(out, "strata MoE upload census: {\"version\":1,\"layer\":%lld,\"first_row\":%lld,\"rows\":%lld,\"gu_type\":%d,\"down_type\":%d,\"blob_bytes\":%llu,\"accepted_uploads\":%u,\"cache_hits\":%u,\"requested_upload_bytes\":%llu,\"final_drain\":\"checked\",\"accepted_upload_rows_histogram\":[",
                (long long)layer, (long long)first, (long long)rows, gu_type, down_type,
                (unsigned long long)blob_bytes, upload_count, hit_count,
                (unsigned long long)(blob_bytes * upload_count)) < 0)
            return false;
        const auto histogram = [out](const auto& values) noexcept {
            bool comma = false;
            for (size_t n = 1; n < values.size(); ++n) if (values[n]) {
                if (std::fprintf(out, "%s[%zu,%u]", comma ? "," : "", n, values[n]) < 0)
                    return false;
                comma = true;
            }
            return true;
        };
        return histogram(uploads) && std::fputs("],\"cache_hit_rows_histogram\":[", out) >= 0 &&
            histogram(hits) && std::fputs("]}\n", out) >= 0;
    }

    // The grouped source rows are stable in original token order. Emit one
    // entry per expert after the existing drain so the observer cannot change
    // router scheduling, copy submission, or bank publication.
    bool emit_first_routes_after_checked_drain(FILE* out, int64_t layer,
            int64_t first, const MoeWindowRoutes& routes) const noexcept {
        const int32_t rows = routes.rows();
        if (!out || layer < 0 || layer >= 48 || first < 0 || rows < 1 || first > 262144 - rows)
            return false;
        const auto& counts = routes.counts();
        const auto& offsets = routes.offsets();
        const auto& source = routes.source_rows();
        std::array<int32_t, MoeWindowRoutes::experts> first_rows;
        first_rows.fill(-1);
        uint32_t nonempty = 0;
        int32_t initial_experts = 0;
        for (size_t expert = 0; expert < counts.size(); ++expert) {
            if (!counts[expert]) continue;
            const auto offset = size_t(offsets[expert]);
            if (offset >= source.size() || source[offset] < 0 || source[offset] >= rows) return false;
            first_rows[expert] = source[offset];
            ++nonempty;
            initial_experts += source[offset] == 0;
        }
        if (nonempty != upload_count + hit_count || initial_experts != MoeWindowRoutes::top_k)
            return false;
        if (std::fprintf(out, "strata MoE first-route census: {\"version\":1,\"layer\":%lld,\"first_row\":%lld,\"rows\":%d,\"experts\":[",
                (long long)layer, (long long)first, rows) < 0)
            return false;
        bool comma = false;
        for (size_t expert = 0; expert < first_rows.size(); ++expert) {
            if (first_rows[expert] < 0) continue;
            if (std::fprintf(out, "%s[%zu,%d]", comma ? "," : "", expert, first_rows[expert]) < 0)
                return false;
            comma = true;
        }
        return std::fputs("]}\n", out) >= 0;
    }
};

// Independent of the legacy router census. The immediate preceding job is
// recorded after actual dispatch, including any last chunk of a split expert.
struct MoeRollingUploadCensus {
    static constexpr int max_job_rows = 8192;
    std::array<uint32_t, max_job_rows + 1> fused_predecessors{};
    uint32_t permanent_uploads = 0, rotating_uploads = 0, hits = 0;
    uint32_t no_predecessor = 0, other_predecessor = 0;
    size_t previous_rows = 0;
    bool previous_fused = false;

    void record_job(int64_t rows, bool fused_gu, bool fused_down) {
        if (rows < 1 || rows > max_job_rows)
            throw std::invalid_argument("MoE rolling census: invalid job rows");
        previous_rows = size_t(rows);
        previous_fused = fused_gu && fused_down;
    }

    // Called once per expert, after a successful demand ticket submission or
    // a hit. A hit can only be attributed to a permanent slot.
    void record_ticket(bool upload, bool permanent) {
        if ((!upload && !permanent) || permanent_uploads + rotating_uploads + hits >= 512)
            throw std::invalid_argument("MoE rolling census: invalid demand ticket");
        if (!upload) ++hits;
        else if (permanent) ++permanent_uploads;
        else {
            ++rotating_uploads;
            if (!previous_rows) ++no_predecessor;
            else if (previous_fused) ++fused_predecessors[previous_rows];
            else ++other_predecessor;
        }
    }

    // Emit only after the existing checked HC-write drain.
    bool emit_after_checked_drain(FILE* out, int64_t layer, int64_t first, int64_t rows,
            int gu_type, int down_type, uint64_t blob_bytes, int slots) const noexcept {
        if (!out || layer < 0 || layer >= 48 || first < 0 || rows < 1 ||
            rows > 262144 || first > 262144 - rows || !blob_bytes || blob_bytes > (16u << 20) ||
            slots < 1 || slots > 512 || permanent_uploads >= uint32_t(slots) ||
            permanent_uploads + rotating_uploads + hits == 0)
            return false;
        uint32_t fused = 0;
        for (auto count : fused_predecessors) fused += count;
        if (fused + no_predecessor + other_predecessor != rotating_uploads)
            return false;
        if (std::fprintf(out, "strata MoE rolling census: {\"version\":1,\"layer\":%lld,\"first_row\":%lld,\"rows\":%lld,"
                "\"gu_type\":%d,\"down_type\":%d,\"blob_bytes\":%llu,\"slots\":%d,"
                "\"permanent_uploads\":%u,\"rotating_uploads\":%u,\"cache_hits\":%u,"
                "\"no_predecessor\":%u,\"other_predecessor\":%u,\"final_drain\":\"checked\",\"fused_predecessor_rows\":[",
                (long long)layer, (long long)first, (long long)rows, gu_type, down_type,
                (unsigned long long)blob_bytes, slots, permanent_uploads, rotating_uploads, hits,
                no_predecessor, other_predecessor) < 0)
            return false;
        bool comma = false;
        for (size_t n = 1; n < fused_predecessors.size(); ++n) if (fused_predecessors[n]) {
            if (std::fprintf(out, "%s[%zu,%u]", comma ? "," : "", n, fused_predecessors[n]) < 0)
                return false;
            comma = true;
        }
        return std::fputs("]}\n", out) >= 0;
    }
};
} // namespace strata::prefill::detail
