#pragma once

#include <cuda_runtime.h>
#include <array>
#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace strata::sycl_backend::decode_segment_clocks {

struct Config {
    std::uint64_t request;
    bool device;
    int width = 4;
    bool resident = false;
};
inline Config configuration() {
    static const auto config = []() -> Config {
        const char* text = std::getenv("STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST");
        if (!text) return {};
        const bool wall_only = std::strncmp(text, "wall:", 5) == 0;
        const bool resident = std::strncmp(text, "overlap:", 8) == 0;
        if (wall_only) text += 5;
        if (resident) text += 8;
        std::uint64_t value = 0;
        const char* end = text + std::strlen(text);
        auto parsed = std::from_chars(text, end, value);
        const bool explicit_width = end - parsed.ptr == 2 && parsed.ptr[0] == ':' &&
            parsed.ptr[1] >= '1' && parsed.ptr[1] <= '4';
        if (parsed.ec == std::errc{} && (parsed.ptr == end || explicit_width)) {
            const int width = explicit_width ? parsed.ptr[1] - '0' : 4;
            if (!resident || width == 4) return {value, value != 0 && !wall_only, width, resident};
        }
        std::fprintf(stderr, "strata decode segment clocks: invalid request or width\n");
        return {};
    }();
    return config;
}

// The 48-layer, unsplit verifier has 49 sequential layer segments.
// Segment i contains the previous layer's post and the incoming layer's pre.
constexpr unsigned layers = 48;
constexpr unsigned first_sampled_window = 9;
struct Sample {
    compat::GraphEnvelopeTimestamps device;
    std::int64_t host_wait_ns;
    std::int64_t pool_callback_ns;
    int status;
};

enum class ResidentAtPoolReturn { unsubmitted, pending, ready, error };

struct ResidentSample {
    compat::GraphEnvelopeTimestamps device{};
    int status = int(cudaErrorNotReady);
    ResidentAtPoolReturn at_pool_return = ResidentAtPoolReturn::unsubmitted;
};

class Request;
inline thread_local Request* active = nullptr;

class Request {
    Request* previous_;
    std::uint64_t id_;
    unsigned windows_ = 0;
    std::unique_ptr<std::array<Sample, layers + 1>> samples_;
    std::unique_ptr<std::array<ResidentSample, layers>> resident_;
public:
    explicit Request(std::uint64_t id) : previous_(active), id_(id) {
        active = id != 0 && configuration().request == id ? this : nullptr;
    }
    ~Request() { active = previous_; }
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;

    bool sample_next_window() {
        if (windows_ >= 12 || ++windows_ < first_sampled_window) return false;
        if (configuration().device && !samples_) samples_ = std::make_unique<std::array<Sample, layers + 1>>();
        if (configuration().resident && !resident_) resident_ = std::make_unique<std::array<ResidentSample, layers>>();
        return true;
    }

    const char* route_snapshot_path() const {
        if (windows_ != first_sampled_window || configuration().device) return nullptr;
        static const char* path = std::getenv("STRATA_SYCL_DECODE_ROUTE_SNAPSHOT");
        return path && *path ? path : nullptr;
    }

    std::uint64_t id() const { return id_; }

    void record(unsigned segment, cudaEvent_t completion, std::int64_t host_wait_ns) {
        auto& sample = samples_->at(segment);
        sample.host_wait_ns = host_wait_ns;
        sample.pool_callback_ns = 0;
        sample.status = int(compat::graph_completion_timestamps(completion, &sample.device));
        if (resident_ && segment < layers) resident_->at(segment) = {};
    }

    void record_pool(unsigned segment, std::int64_t elapsed_ns) {
        samples_->at(segment).pool_callback_ns = elapsed_ns;
    }

    void record_resident_pool_return(unsigned segment, cudaError_t status) {
        auto& sample = resident_->at(segment);
        if (status == cudaSuccess) sample.at_pool_return = ResidentAtPoolReturn::ready;
        else if (status == cudaErrorNotReady) sample.at_pool_return = ResidentAtPoolReturn::pending;
        else sample.at_pool_return = ResidentAtPoolReturn::error;
    }

    void record_completed_resident(unsigned segment, cudaEvent_t completion) {
        auto& sample = resident_->at(segment);
        sample.status = int(compat::graph_completion_timestamps(completion, &sample.device));
    }

    void emit_window(std::int64_t position, std::int64_t elapsed_ns, int width) const {
        char width_field[24] = {};
        if (width != 4) std::snprintf(width_field, sizeof(width_field), " width=%d", width);
        std::fprintf(stderr, "strata decode sample: request=%" PRIu64 " window=%u pos=%" PRId64
            " device=%d wall_ns=%" PRId64 "%s\n", id_, windows_, position, int(configuration().device),
            elapsed_ns, width_field);
    }

    // Called after the sampled window's existing compute and copy drains.
    void emit(std::int64_t position, std::int64_t qsa_interval) const {
        for (unsigned i = 0; i < samples_->size(); ++i) {
            const auto& s = (*samples_)[i];
            const auto& d = s.device;
            std::fprintf(stderr, "strata decode segment: request=%" PRIu64 " window=%u pos=%" PRId64
                " qsa_interval=%" PRId64 " segment=%u status=%d fields=%u submit=%" PRIu64
                " start=%" PRIu64 " end=%" PRIu64 " resolution_ns=%" PRIu64
                " host_wait_ns=%" PRId64 " pool_callback_ns=%" PRId64 "\n",
                id_, windows_, position, qsa_interval, i, s.status, d.available_fields,
                d.submit, d.start, d.end, d.timer_resolution, s.host_wait_ns, s.pool_callback_ns);
        }
        if (resident_) {
            for (unsigned i = 0; i < resident_->size(); ++i) {
                const auto& sample = (*resident_)[i];
                const auto& d = sample.device;
                std::fprintf(stderr, "strata decode resident: request=%" PRIu64 " window=%u pos=%" PRId64
                    " layer=%u status=%d fields=%u start=%" PRIu64 " end=%" PRIu64 " resolution_ns=%" PRIu64
                    " at_pool_return=%d\n", id_, windows_, position, i, sample.status, d.available_fields,
                    d.start, d.end, d.timer_resolution, static_cast<int>(sample.at_pool_return));
            }
        }
    }
};

} // namespace strata::sycl_backend::decode_segment_clocks
