#include "strata/kernels/ngram.hpp"
#include "strata/ngram/prefill_record_plan.hpp"
#include "strata/ngram/prefill_record_reader.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
bool parse_u64(const char* arg, uint64_t& value) {
    const std::string_view text(arg);
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

uint64_t cpu_us(const timeval& time) {
    return static_cast<uint64_t>(time.tv_sec) * 1000000 + time.tv_usec;
}

bool expand_to_whole_records(strata::ngram::PrefillPleRecordPlan& plan) {
    using strata::ngram::prefill_ple_record_bytes;
    for (auto& read : plan.reads) {
        const auto prefix = static_cast<uint32_t>(read.offset % prefill_ple_record_bytes);
        if (read.length > prefill_ple_record_bytes - prefix || read.required_bytes > read.length ||
            read.copy_begin > plan.copies.size() || read.copy_count > plan.copies.size() - read.copy_begin)
            return false;
        for (auto& copy : std::span(plan.copies).subspan(read.copy_begin, read.copy_count)) {
            if (copy.source > read.required_bytes || copy.bytes > read.required_bytes - copy.source) return false;
            copy.source += prefix;
        }
        read.offset -= prefix;
        read.required_bytes += prefix;
        read.length = prefill_ple_record_bytes;
    }
    return true;
}

struct ReadOnlyMapping {
    void* address = MAP_FAILED;
    size_t size;

    ~ReadOnlyMapping() {
        if (address != MAP_FAILED) munmap(address, size);
    }

    bool open(const char* path) {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat info{};
        if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && static_cast<uint64_t>(info.st_size) == size)
            address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        return address != MAP_FAILED;
    }

    const uint8_t* bytes() const { return static_cast<const uint8_t*>(address); }
};

template<class Ready>
bool gather_mapped(const ReadOnlyMapping& mapping, const strata::ngram::PrefillPleRecordPlan& plan,
                   std::span<uint8_t> packed, uint64_t chunk_bytes, Ready ready,
                   strata::ngram::PrefillPleReadStats& stats) {
    auto remaining = plan.chunk_fragments;
    size_t next = 0;
    for (const auto& read : plan.reads) {
        if (read.offset > mapping.size || read.required_bytes > mapping.size - read.offset ||
            read.copy_begin > plan.copies.size() || read.copy_count > plan.copies.size() - read.copy_begin)
            return false;
        for (const auto& copy : std::span(plan.copies).subspan(read.copy_begin, read.copy_count)) {
            const auto end = uint64_t{copy.destination} + copy.bytes;
            const auto chunk = copy.destination / chunk_bytes;
            if (copy.bytes == 0 || uint64_t{copy.source} + copy.bytes > read.required_bytes || end > packed.size() ||
                chunk != (end - 1) / chunk_bytes || chunk >= remaining.size() || !remaining[chunk]) return false;
            std::memcpy(packed.data() + copy.destination, mapping.bytes() + read.offset + copy.source, copy.bytes);
            --remaining[chunk];
            stats.returned_bytes += copy.bytes;
        }
        ++stats.issued;
        stats.requested_bytes += read.length;
        while (next < remaining.size() && remaining[next] == 0) {
            if (!ready(next)) return false;
            ++next;
        }
    }
    return next == remaining.size() && stats.returned_bytes == packed.size();
}

int measure(const char* path, uint64_t file_bytes, const strata::ngram::PrefillPleRecordPlan& plan,
            size_t rows, uint32_t chunk_rows, bool mapped) {
    using namespace strata::ngram;
    using strata::kernels::PLE_ROW_BYTES;
    using Clock = std::chrono::steady_clock;
    std::vector<uint8_t> packed(rows * PLE_ROW_BYTES);
    std::vector<int64_t> ready_ns;
    ready_ns.reserve(plan.chunk_fragments.size());
    std::string error;
    strata::platform::DirectFile file;
    ReadOnlyMapping mapping{.size = static_cast<size_t>(file_bytes)};
    std::vector<unsigned char> residency;
    size_t resident_before = 0;
    const auto open_start = Clock::now();
    if (mapped) {
        if (file_bytes > (32ull << 30) || sysconf(_SC_PAGESIZE) != prefill_ple_page_bytes || !mapping.open(path)) {
            std::cerr << "read-only replay mapping failed\n";
            return 1;
        }
    } else if (!file.open(path, error) || file.size() != file_bytes) {
        std::cerr << "replay file admission failed: " << error << '\n';
        return 1;
    }
    const auto open_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - open_start).count();
    if (mapped) {
        residency.resize((file_bytes + prefill_ple_page_bytes - 1) / prefill_ple_page_bytes);
        if (mincore(mapping.address, mapping.size, residency.data()) != 0) return 1;
        resident_before = std::count_if(residency.begin(), residency.end(), [](auto flag) { return flag & 1; });
    }

    rusage before{}, after{}, caller_before{}, caller_after{};
    if (getrusage(RUSAGE_SELF, &before) != 0 || getrusage(RUSAGE_THREAD, &caller_before) != 0) return 1;
    const auto start = Clock::now();
    const auto elapsed_ns = [&] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    };
    const auto ready = [&](size_t chunk) {
        if (chunk != ready_ns.size()) return false;
        ready_ns.push_back(elapsed_ns());
        return true;
    };
    PrefillPleReadStats stats;
    const bool ok = mapped ? gather_mapped(mapping, plan, packed, uint64_t{PLE_ROW_BYTES} * chunk_rows, ready, stats)
        : prefill_ple_execute_record_plan(file, plan, packed, PLE_ROW_BYTES, chunk_rows,
                                          prefill_ple_record_max_inflight, ready, [] { return false; }, stats, error);
    if (!ok) {
        std::cerr << error << '\n';
        return 1;
    }
    const auto duration_ns = elapsed_ns();
    if (getrusage(RUSAGE_SELF, &after) != 0 || getrusage(RUSAGE_THREAD, &caller_after) != 0) return 1;
    if (ready_ns.size() != plan.chunk_fragments.size() || stats.issued != plan.reads.size()) return 1;

    uint64_t digest = 14695981039346656037ull;
    for (const uint8_t byte : packed) digest = (digest ^ byte) * 1099511628211ull;
    std::cout << "measure " << stats.issued << ' ' << stats.requested_bytes << ' '
              << stats.returned_bytes << ' ' << duration_ns << ' '
              << cpu_us(after.ru_utime) - cpu_us(before.ru_utime) << ' '
              << cpu_us(after.ru_stime) - cpu_us(before.ru_stime) << ' '
              << cpu_us(caller_after.ru_utime) - cpu_us(caller_before.ru_utime) << ' '
              << cpu_us(caller_after.ru_stime) - cpu_us(caller_before.ru_stime) << ' '
              << digest << '\n';
    for (size_t chunk = 0; chunk < ready_ns.size(); ++chunk)
        std::cout << "ready " << chunk << ' ' << ready_ns[chunk] << '\n';
    if (mapped) {
        if (mincore(mapping.address, mapping.size, residency.data()) != 0) return 1;
        const auto resident_after = std::count_if(residency.begin(), residency.end(), [](auto flag) { return flag & 1; });
        std::cout << "residency " << residency.size() << ' ' << resident_before << ' ' << resident_after << ' '
                  << open_ns << '\n';
    }
    return std::cout ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using namespace strata::ngram;
    uint64_t table_offset = 0, file_bytes = 0, token_count = 0, chunk_tokens = 0;
    const std::string_view method = argc == 7 ? argv[6] : "direct";
    if (argc < 5 || argc > 7 || (method != "direct" && method != "mapped" && method != "whole-record") ||
        !parse_u64(argv[1], table_offset) || !parse_u64(argv[2], file_bytes) ||
        !parse_u64(argv[3], token_count) || !parse_u64(argv[4], chunk_tokens) ||
        token_count < 1 || token_count >= 262144 || chunk_tokens != 8192) {
        std::cerr << "usage: ple_replay_spans TABLE_OFFSET FILE_BYTES BATCHED_TOKENS CHUNK_TOKENS "
                     "[FILE [mapped|whole-record]]\n";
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
    auto plan = prefill_ple_record_plan(rows, {}, table_offset, PLE_TABLE_ROWS, file_bytes,
                                       PLE_ROW_BYTES, chunk_rows,
                                       prefill_ple_record_plan_budget(rows.size(), chunk_rows));
    if (!plan || plan->reads.empty()) {
        std::cerr << "empty-cache PLE plan exceeded its bounds\n";
        return 2;
    }
    if (method == "whole-record" && !expand_to_whole_records(*plan)) {
        std::cerr << "record expansion exceeded the native scatter bounds\n";
        return 2;
    }
    if (argc >= 6) return measure(argv[5], file_bytes, *plan, rows.size(), chunk_rows, method == "mapped");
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
