#pragma once
#include <atomic>
#include <cstdint>
#include <level_zero/ze_api.h>
#include <stdexcept>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>

// For queue recording on Level Zero only. All observed words live
// on the same device as the recorded queue. The caller keeps them
// and the host counters alive until graph and queue retirement.
namespace row_tg::observer {
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;

struct NativeWrites {
    std::atomic<unsigned> complete{0}, failure{0};

    void submit(sycl::queue &queue, uint64_t *target, bool fence) {
        if (queue.get_backend() != backend || !queue.is_in_order() || !target ||
            (reinterpret_cast<uintptr_t>(target) & 7))
            throw std::invalid_argument("timestamp queue or target");
        auto *status = this;
        queue.submit([=](sycl::handler &h) {
            h.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
                if (ih.get_backend() != backend || !ih.ext_codeplay_has_graph()) {
                    status->failure.store(UINT32_MAX);
                    return;
                }
                auto list = ih.ext_codeplay_get_native_graph<backend>();
                if (!list) {
                    status->failure.store(UINT32_MAX - 1);
                    return;
                }
                ze_result_t rc = ZE_RESULT_SUCCESS;
                if (fence)
                    rc = zeCommandListAppendBarrier(list, nullptr, 0, nullptr);
                if (!rc)
                    rc = zeCommandListAppendWriteGlobalTimestamp(list, target, nullptr, 0, nullptr);
                if (!rc && fence)
                    rc = zeCommandListAppendBarrier(list, nullptr, 0, nullptr);
                if (rc)
                    status->failure.store(static_cast<unsigned>(rc));
                else
                    status->complete.fetch_add(1);
            });
        });
    }
};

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
