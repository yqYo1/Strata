#include "strata/kernels/ngram.hpp"
#include "strata/ngram/prefill_record_plan.hpp"
#include "strata/ngram/prefill_record_reader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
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

#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
namespace {
using ReplayClock = std::chrono::steady_clock;

struct ReadInterval {
    ReplayClock::time_point start;
    ReplayClock::time_point finish;
};

std::vector<ReadInterval> read_intervals;
std::atomic<size_t> read_count{0};
std::atomic<bool> read_clock_enabled{false};

struct ReadCoverage {
    ReplayClock::duration sum{};
    ReplayClock::duration active{};
};

ReadCoverage read_coverage(ReplayClock::time_point start, ReplayClock::time_point finish) {
    ReadCoverage coverage;
    auto covered_until = start;
    for (const auto& interval : read_intervals) {
        const auto end = std::min(interval.finish, finish);
        if (end <= interval.start) continue;
        coverage.sum += end - interval.start;
        if (end > covered_until) {
            coverage.active += end - std::max(interval.start, covered_until);
            covered_until = end;
        }
    }
    return coverage;
}
}  // namespace

extern "C" ssize_t __real_pread(int fd, void* buffer, size_t size, off_t offset);

extern "C" ssize_t __wrap_pread(int fd, void* buffer, size_t size, off_t offset) {
    if (!read_clock_enabled.load(std::memory_order_acquire)) return __real_pread(fd, buffer, size, offset);
    const auto slot = read_count.fetch_add(1, std::memory_order_relaxed);
    const auto start = ReplayClock::now();
    const auto bytes = __real_pread(fd, buffer, size, offset);
    const int read_errno = errno;
    const auto finish = ReplayClock::now();
    // DirectFile publishes the completion after the wrapper returns.
    if (slot < read_intervals.size()) read_intervals[slot] = {start, finish};
    errno = read_errno;
    return bytes;
}
#endif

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

bool stage_anonymous_file(strata::platform::DirectFile& file, ReadOnlyMapping& mapping, std::string& error) {
    constexpr uint32_t block_bytes = 1 << 20;
    constexpr size_t wave = 16;
    constexpr uint32_t page = strata::platform::DirectFile::alignment();
    mapping.address = mmap(nullptr, mapping.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping.address == MAP_FAILED) return false;
    auto* bytes = static_cast<uint8_t*>(mapping.address);
    for (size_t base = 0; base < mapping.size; base += wave * block_bytes) {
        const auto blocks = std::min(wave, (mapping.size - base + block_bytes - 1) / block_bytes);
        std::array<uint32_t, wave> pending{};
        for (size_t slot = 0; slot < blocks; ++slot) {
            const size_t offset = base + slot * block_bytes;
            const auto valid = static_cast<uint32_t>(std::min<size_t>(mapping.size - offset, block_bytes));
            const uint32_t length = ((valid + page - 1) / page) * page;
            if (!file.submit(offset, bytes + offset, length, slot, error)) return false;
            pending[slot] = valid;
        }
        size_t completed = 0;
        while (completed < blocks) {
            strata::platform::Completion results[wave];
            const int count = file.wait(results, wave, 100);
            for (int i = 0; i < count; ++i) {
                const auto& result = results[i];
                if (!result.ok || result.tag >= blocks || pending[result.tag] == 0 ||
                    pending[result.tag] != result.bytes) {
                    error = "sequential staging returned an invalid completion";
                    return false;
                }
                pending[result.tag] = 0;
                ++completed;
            }
        }
    }
    file.close();
    return mprotect(mapping.address, mapping.size, PROT_READ) == 0;
}

template<class Ready>
bool gather_mapped(const ReadOnlyMapping& mapping, strata::ngram::PrefillPleRecordPlan& plan,
                   std::span<uint8_t> packed, uint32_t row_bytes, uint32_t chunk_rows,
                   strata::platform::DirectFile* suffix, Ready ready, strata::ngram::PrefillPleReadStats& stats,
                   strata::ngram::PrefillPleReadStats& resident, std::string& error) {
    const uint64_t chunk_bytes = uint64_t{row_bytes} * chunk_rows;
    auto& remaining = plan.chunk_fragments;
    size_t next = 0, missing = 0;
    for (const auto& read : plan.reads) {
        if (read.offset > mapping.size || read.required_bytes > mapping.size - read.offset) {
            if (!suffix) return false;
            plan.reads[missing++] = read;
            continue;
        }
        if (read.copy_begin > plan.copies.size() || read.copy_count > plan.copies.size() - read.copy_begin)
            return false;
        for (const auto& copy : std::span(plan.copies).subspan(read.copy_begin, read.copy_count)) {
            const auto end = uint64_t{copy.destination} + copy.bytes;
            const auto chunk = copy.destination / chunk_bytes;
            if (copy.bytes == 0 || uint64_t{copy.source} + copy.bytes > read.required_bytes || end > packed.size() ||
                chunk != (end - 1) / chunk_bytes || chunk >= remaining.size() || !remaining[chunk]) return false;
            std::memcpy(packed.data() + copy.destination, mapping.bytes() + read.offset + copy.source, copy.bytes);
            --remaining[chunk];
            resident.returned_bytes += copy.bytes;
        }
        ++resident.issued;
        resident.requested_bytes += read.length;
        while (!suffix && next < remaining.size() && remaining[next] == 0) {
            if (!ready(next)) return false;
            ++next;
        }
    }
    if (!suffix) {
        stats = resident;
        return next == remaining.size() && resident.returned_bytes == packed.size();
    }
    // The remaining reads keep their first-chunk order. Only the original
    // reader publishes the chunks, using the outstanding fragment counts.
    plan.reads.resize(missing);
    if (!prefill_ple_execute_record_plan(*suffix, plan, packed, row_bytes, chunk_rows,
                                         strata::ngram::prefill_ple_record_max_inflight,
                                         ready, [] { return false; }, stats, error))
        return false;
    stats.issued += resident.issued;
    stats.requested_bytes += resident.requested_bytes;
    stats.returned_bytes += resident.returned_bytes;
    return true;
}

int measure(const char* path, uint64_t file_bytes, strata::ngram::PrefillPleRecordPlan& plan,
            size_t rows, uint32_t chunk_rows, std::string_view method, uint64_t prefix_bytes) {
    using namespace strata::ngram;
    using strata::kernels::PLE_ROW_BYTES;
    using Clock = std::chrono::steady_clock;
    std::vector<uint8_t> packed(rows * PLE_ROW_BYTES);
    std::vector<int64_t> ready_ns;
    ready_ns.reserve(plan.chunk_fragments.size());
    std::string error;
    const size_t planned_reads = plan.reads.size();
    ReadOnlyMapping mapping{.size = static_cast<size_t>(prefix_bytes ? prefix_bytes : file_bytes)};
    // Outstanding reads must drain before their anonymous destination is unmapped.
    strata::platform::DirectFile file;
    const bool staged = method == "staged";
    const bool mapped = staged || method == "mapped";
    std::vector<unsigned char> residency;
    size_t resident_before = 0;
    const auto open_start = Clock::now();
    if (mapped && (file_bytes > (32ull << 30) || sysconf(_SC_PAGESIZE) != prefill_ple_page_bytes)) return 1;
    if (method == "mapped") {
        if (!mapping.open(path)) {
            std::cerr << "read-only replay mapping failed\n";
            return 1;
        }
    } else if (!file.open(path, error) || file.size() != file_bytes) {
        std::cerr << "replay file admission failed: " << error << '\n';
        return 1;
    }
    if (staged && !stage_anonymous_file(file, mapping, error)) {
        std::cerr << "anonymous replay staging failed: " << error << '\n';
        return 1;
    }
    if (prefix_bytes && (!file.open(path, error) || file.size() != file_bytes)) {
        std::cerr << "replay suffix admission failed: " << error << '\n';
        return 1;
    }
    const auto open_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - open_start).count();
    if (mapped) {
        residency.resize((mapping.size + prefill_ple_page_bytes - 1) / prefill_ple_page_bytes);
        if (mincore(mapping.address, mapping.size, residency.data()) != 0) return 1;
        resident_before = std::count_if(residency.begin(), residency.end(), [](auto flag) { return flag & 1; });
        if (staged && resident_before != residency.size()) return 1;
    }

#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
    const bool observe_reads = method == "read-service";
    if (observe_reads) read_intervals.resize(planned_reads);
#endif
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
    PrefillPleReadStats stats, resident;
#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
    if (observe_reads) read_clock_enabled.store(true, std::memory_order_release);
#endif
    const bool ok = mapped ? gather_mapped(mapping, plan, packed, PLE_ROW_BYTES, chunk_rows,
                                           prefix_bytes ? &file : nullptr, ready, stats, resident, error)
        : prefill_ple_execute_record_plan(file, plan, packed, PLE_ROW_BYTES, chunk_rows,
                                          prefill_ple_record_max_inflight, ready, [] { return false; }, stats, error);
#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
    if (observe_reads) read_clock_enabled.store(false, std::memory_order_release);
#endif
    if (!ok) {
        std::cerr << error << '\n';
        return 1;
    }
    const auto duration_ns = elapsed_ns();
    if (getrusage(RUSAGE_SELF, &after) != 0 || getrusage(RUSAGE_THREAD, &caller_after) != 0) return 1;
    if (ready_ns.size() != plan.chunk_fragments.size() || stats.issued != planned_reads) return 1;

#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
    if (observe_reads) {
        const auto finish = start + std::chrono::nanoseconds(duration_ns);
        if (read_count.load(std::memory_order_relaxed) != planned_reads ||
            std::any_of(read_intervals.begin(), read_intervals.end(), [&](const auto& interval) {
                return interval.start < start || interval.finish <= interval.start || interval.finish > finish;
            })) {
            std::cerr << "incomplete replay read timing\n";
            return 1;
        }
        std::sort(read_intervals.begin(), read_intervals.end(), [](const auto& left, const auto& right) {
            return left.start < right.start;
        });
        const auto first = read_coverage(start, start + std::chrono::nanoseconds(ready_ns.front()));
        const auto total = read_coverage(start, finish);
        const auto ns = [](auto duration) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
        };
        std::cout << "read-service " << planned_reads << ' ' << ns(first.sum) << ' ' << ns(first.active)
                  << ' ' << ns(total.sum) << ' ' << ns(total.active) << '\n';
    }
#endif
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
    if (prefix_bytes)
        std::cout << "prefix " << prefix_bytes << ' ' << resident.issued << ' '
                  << resident.requested_bytes << ' ' << resident.returned_bytes << '\n';
    if (mapped) {
        if (mincore(mapping.address, mapping.size, residency.data()) != 0) return 1;
        const auto resident_after = std::count_if(residency.begin(), residency.end(), [](auto flag) { return flag & 1; });
        std::cout << "residency " << residency.size() << ' ' << resident_before << ' ' << resident_after << ' '
                  << open_ns << ' ' << after.ru_maxrss << '\n';
    }
    return std::cout ? 0 : 1;
}

bool report_record_sizes(const strata::ngram::PrefillPleRecordPlan& plan, uint32_t chunk_rows) {
    using namespace strata::ngram;
    using strata::kernels::PLE_ROW_BYTES;
    struct Span {
        uint32_t first_chunk = UINT32_MAX;
        uint32_t begin = prefill_ple_record_bytes;
        uint32_t end = 0;

        uint32_t requested_bytes() const {
            const uint32_t first_page = begin / prefill_ple_page_bytes;
            const uint32_t end_page = (end + prefill_ple_page_bytes - 1) / prefill_ple_page_bytes;
            return (end_page - first_page) * prefill_ple_page_bytes;
        }
    };
    struct Chunk {
        uint64_t reads = 0;
        uint64_t requested_bytes = 0;
    };
    constexpr uint32_t record_sizes[] = {4096, 16384, 32768, 65536, prefill_ple_record_bytes};
    const uint32_t chunk_bytes = chunk_rows * PLE_ROW_BYTES;
    for (uint32_t record_size : record_sizes) {
        std::vector<Chunk> chunks(plan.chunk_fragments.size());
        for (const auto& read : plan.reads) {
            // Each smaller record belongs to just one original record.
            std::array<Span, prefill_ple_record_bytes / prefill_ple_page_bytes> spans;
            for (uint32_t i = 0; i < read.copy_count; ++i) {
                const auto& copy = plan.copies[read.copy_begin + i];
                uint32_t begin = read.offset % prefill_ple_record_bytes + copy.source;
                const uint32_t end = begin + copy.bytes;
                const uint32_t chunk = copy.destination / chunk_bytes;
                while (begin < end) {
                    const uint32_t block = begin / record_size;
                    const uint32_t base = block * record_size;
                    const uint32_t limit = std::min(end, base + record_size);
                    auto& span = spans[block];
                    span.first_chunk = std::min(span.first_chunk, chunk);
                    span.begin = std::min(span.begin, begin - base);
                    span.end = std::max(span.end, limit - base);
                    begin = limit;
                }
            }
            if (record_size == prefill_ple_record_bytes &&
                (spans[0].first_chunk != read.first_chunk ||
                 spans[0].begin / prefill_ple_page_bytes * prefill_ple_page_bytes !=
                     read.offset % prefill_ple_record_bytes ||
                 spans[0].requested_bytes() != read.length))
                return false;
            for (const auto& span : spans) {
                if (span.first_chunk == UINT32_MAX) continue;
                auto& chunk = chunks[span.first_chunk];
                ++chunk.reads;
                chunk.requested_bytes += span.requested_bytes();
            }
        }
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto& chunk = chunks[i];
            std::cout << "geometry " << record_size << ' ' << i << ' ' << chunk.reads << ' '
                      << chunk.requested_bytes << ' ' << chunk.reads * record_size << '\n';
        }
    }
    return bool(std::cout);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using namespace strata::ngram;
    constexpr uint64_t mib = 1 << 20;
    uint64_t table_offset = 0, file_bytes = 0, token_count = 0, chunk_tokens = 0, prefix_mib = 0;
    const bool record_census = argc >= 6 && std::string_view(argv[5]) == "--record-size-census";
    const std::string_view method = argc >= 7 ? argv[6] : "direct";
    bool valid_method = method == "direct" || method == "mapped" || method == "whole-record" || method == "staged";
#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
    valid_method = valid_method || method == "read-service";
#endif
    if (argc < 5 || argc > 8 || !valid_method || (record_census && argc != 6) ||
        !parse_u64(argv[1], table_offset) || !parse_u64(argv[2], file_bytes) ||
        !parse_u64(argv[3], token_count) || !parse_u64(argv[4], chunk_tokens) ||
        token_count < 1 || token_count >= 262144 || chunk_tokens != 8192 ||
        (argc == 8 && (method != "staged" || !parse_u64(argv[7], prefix_mib) || prefix_mib == 0 ||
                       prefix_mib > UINT64_MAX / mib || prefix_mib * mib >= file_bytes))) {
        std::cerr << "usage: ple_replay_spans TABLE_OFFSET FILE_BYTES BATCHED_TOKENS CHUNK_TOKENS "
                     "[--record-size-census | FILE [mapped|whole-record|staged [PREFIX_MIB]";
#if defined(STRATA_PLE_REPLAY_READ_CLOCKS)
        std::cerr << "|read-service";
#endif
        std::cerr << "]]\n";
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
    if (record_census) {
        if (report_record_sizes(*plan, chunk_rows)) return 0;
        std::cerr << "record census disagrees with the production plan\n";
        return 2;
    }
    if (argc >= 6) return measure(argv[5], file_bytes, *plan, rows.size(), chunk_rows, method, prefix_mib * mib);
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
