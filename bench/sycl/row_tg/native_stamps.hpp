#pragma once
#include <cstdint>
#include <level_zero/ze_api.h>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>

// Record a one-item ESIMD clock read in the same in-order graph as the
// measured kernels. Never acquire a native handle from inside a callback.
namespace row_tg::observer {
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;

class MarkTick;

inline void submit_clock(sycl::queue &q, uint64_t *out) {
    if (q.get_backend() != backend || !q.is_in_order() || !out || (reinterpret_cast<uintptr_t>(out) & 7))
        throw std::invalid_argument("timestamp queue or target");
    q.single_task<MarkTick>([=]() SYCL_ESIMD_KERNEL { *out = sycl::ext::intel::esimd::rdtsc(); });
}

struct GlobalCounter {
    ze_device_handle_t dev;
    uint64_t frequency = 0, mask = 0;
    uint32_t bits = 0;

    explicit GlobalCounter(const sycl::queue &q) {
        const auto device = q.get_device();
        if (q.get_backend() != backend || !q.is_in_order() ||
            !device.has(sycl::aspect::ext_oneapi_limited_graph))
            throw std::invalid_argument("native command recording unavailable");
        dev = sycl::get_native<backend>(device);
        ze_device_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
        if (zeDeviceGetProperties(dev, &p) != ZE_RESULT_SUCCESS || !p.timerResolution ||
            !p.timestampValidBits || p.timestampValidBits > 64)
            throw std::runtime_error("no global timer properties");
        bits = p.timestampValidBits;
        mask = UINT64_MAX >> (64 - bits);
        frequency = p.timerResolution;
    }

    uint64_t now() const {
        uint64_t host = 0, device = 0;
        if (zeDeviceGetGlobalTimestamps(dev, &host, &device) != ZE_RESULT_SUCCESS)
            throw std::runtime_error("no device timestamp");
        return device & mask;
    }

    uint64_t ticks(uint64_t a, uint64_t b) const { return (b - a) & mask; }
    double us(uint64_t a, uint64_t b) const { return 1.e6 * ticks(a, b) / frequency; }
};
} // namespace row_tg::observer
