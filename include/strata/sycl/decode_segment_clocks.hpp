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

constexpr unsigned layers = 48;

struct Config {
    std::uint64_t request;
    bool device;
    int width = 4;
    int expert_layer = -1;
};
inline Config configuration() {
    static const auto config = []() -> Config {
        const char* text = std::getenv("STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST");
        if (!text) return {};
        const bool wall_only = std::strncmp(text, "wall:", 5) == 0;
        if (wall_only) text += 5;
        std::uint64_t value = 0;
        const char* end = text + std::strlen(text);
        auto parsed = std::from_chars(text, end, value);
        const bool explicit_width = end - parsed.ptr == 2 && parsed.ptr[0] == ':' &&
            parsed.ptr[1] >= '1' && parsed.ptr[1] <= '4';
        if (parsed.ec == std::errc{} && (parsed.ptr == end || explicit_width)) {
            const int width = explicit_width ? parsed.ptr[1] - '0' : 4;
            int layer = -1;
            if (const char* setting = std::getenv("STRATA_SYCL_DECODE_EXPERT_CLOCK_LAYER")) {
                const char* layer_end = setting + std::strlen(setting);
                const auto layer_parsed = std::from_chars(setting, layer_end, layer);
                if (layer_parsed.ec != std::errc{} || layer_parsed.ptr != layer_end ||
                    value == 0 || width != 4 || layer < 0 || layer >= static_cast<int>(layers)) {
                    std::fprintf(stderr, "strata decode segment clocks: invalid width-four expert clock layer\n");
                    return {};
                }
            }
            return {value, value != 0 && !wall_only, width, layer};
        }
        std::fprintf(stderr, "strata decode segment clocks: invalid request or width\n");
        return {};
    }();
    return config;
}

// The 48-layer, unsplit verifier has 49 sequential layer segments.
// Segment i contains the previous layer's post and the incoming layer's pre.
struct Sample {
    compat::GraphEnvelopeTimestamps device;
    std::int64_t host_wait_ns;
    std::int64_t pool_callback_ns;
    int status;
};

struct ExpertLayerSample {
    std::int64_t ready_to_next_ns = 0;
    std::int64_t pool_callback_ns = 0;
    std::int64_t copy_retirement_ns = 0;
    std::uint64_t copied_blobs = 0;
    std::uint64_t copied_bytes = 0;
    int resident_ready_at_pool_return = -1;
};

class Request;
inline thread_local Request* active = nullptr;

class Request {
    Request* previous_;
    std::uint64_t id_;
    unsigned windows_ = 0;
    std::unique_ptr<std::array<Sample, layers + 1>> samples_;
public:
    explicit Request(std::uint64_t id) : previous_(active), id_(id) {
        active = id != 0 && configuration().request == id ? this : nullptr;
    }
    ~Request() { active = previous_; }
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;

    bool sample_next_window() {
        if (windows_ >= 12 || ++windows_ <= 8) return false;
        if (configuration().device && !samples_) samples_ = std::make_unique<std::array<Sample, layers + 1>>();
        return true;
    }

    void record(unsigned segment, cudaEvent_t completion, std::int64_t host_wait_ns) {
        auto& sample = samples_->at(segment);
        sample.host_wait_ns = host_wait_ns;
        sample.pool_callback_ns = 0;
        sample.status = int(compat::graph_completion_timestamps(completion, &sample.device));
    }

    void record_pool(unsigned segment, std::int64_t elapsed_ns) {
        samples_->at(segment).pool_callback_ns = elapsed_ns;
    }

    void emit_window(std::int64_t position, std::int64_t elapsed_ns, int width) const {
        char width_field[24] = {};
        if (width != 4) std::snprintf(width_field, sizeof(width_field), " width=%d", width);
        std::fprintf(stderr, "strata decode sample: request=%" PRIu64 " window=%u pos=%" PRId64
            " device=%d wall_ns=%" PRId64 "%s\n", id_, windows_, position, int(configuration().device),
            elapsed_ns, width_field);
    }

    void emit_expert_layer(std::int64_t position, int layer, const ExpertLayerSample& s) const {
        std::fprintf(stderr, "strata decode expert layer: request=%" PRIu64 " window=%u pos=%" PRId64
            " layer=%d ready_to_next_ns=%" PRId64 " pool_callback_ns=%" PRId64
            " copy_retirement_ns=%" PRId64 " copied_blobs=%" PRIu64 " copied_bytes=%" PRIu64
            " resident_ready_at_pool_return=%d\n", id_, windows_, position, layer, s.ready_to_next_ns,
            s.pool_callback_ns, s.copy_retirement_ns, s.copied_blobs, s.copied_bytes,
            s.resident_ready_at_pool_return);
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
    }
};

} // namespace strata::sycl_backend::decode_segment_clocks
