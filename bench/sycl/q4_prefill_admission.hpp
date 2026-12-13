// Host-only admission for the two Qwen4 prefill component screens.
#pragma once
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>

namespace q4_prefill_screen {
struct AllocationPlan {
    sycl::device device;
    std::size_t bytes = 0;
    std::size_t largest = 0;
    std::size_t buffers = 0;
    static constexpr std::uint64_t reserve = 512ull << 20;

    std::uint64_t available() const {
        return device.get_info<sycl::ext::intel::info::device::free_memory>();
    }

    AllocationPlan(sycl::queue& q, std::initializer_list<std::size_t> sizes,
                   std::initializer_list<std::size_t> required_subgroups) : device(q.get_device()) {
        const auto widths = device.get_info<sycl::info::device::sub_group_sizes>();
        for (auto sg : required_subgroups)
            if (std::find(widths.begin(), widths.end(), sg) == widths.end())
                throw std::runtime_error("unsupported subgroup size");
        if (!device.has(sycl::aspect::usm_device_allocations) ||
            !device.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("device USM or free memory query unavailable");
        for (auto n : sizes) {
            if (!n || n > SIZE_MAX - bytes) throw std::runtime_error("invalid allocation size");
            bytes += n;
            largest = std::max(largest, n);
            ++buffers;
        }
        const auto limit = device.get_info<sycl::info::device::max_mem_alloc_size>();
        const auto free = available();
        std::printf("admission buffers=%zu bytes=%zu largest=%zu limit=%llu free=%llu\n",
                    buffers, bytes, largest, (unsigned long long)limit, (unsigned long long)free);
        if (largest > limit || free < reserve || bytes > free - reserve)
            throw std::runtime_error("insufficient memory for prefill screen");
    }

    // Each device allocation has also been individually checked for success.
    void confirm(std::size_t count) const {
        const auto free = available();
        std::printf("allocated buffers=%zu free=%llu\n", count, (unsigned long long)free);
        if (count != buffers || free < reserve) throw std::runtime_error("allocation admission");
    }
};
}  // namespace q4_prefill_screen
