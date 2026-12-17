#include <sycl/sycl.hpp>
#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
int main() try {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (auto &error : errors) std::rethrow_exception(error);
    }, sycl::property::queue::in_order{});
    const auto device = q.get_device();
    constexpr size_t batch = 84, limit = batch * 3342336;
    if (device.get_info<sycl::info::device::name>().find("B570") == std::string::npos ||
        device.get_info<sycl::info::device::max_mem_alloc_size>() < limit) return 2;
    auto host = sycl::malloc_host<unsigned char>(limit, q);
    auto src = sycl::malloc_device<unsigned char>(limit, q);
    auto dst = sycl::malloc_device<unsigned char>(limit, q);
    if (!host || !src || !dst) return 3;
    std::vector<unsigned char> readback(limit);
    for (size_t i = 0; i < limit; ++i) host[i] = (i * 17 + (i >> 15) + (i >> 22)) & 255;
    q.memcpy(src, host, limit).wait_and_throw();
    const auto start = Clock::now();
    for (int i = 0; i < 10000; ++i) (void)Clock::now();
    const double ns = std::chrono::duration<double, std::nano>(Clock::now()-start).count()/10000;
    std::cout << "timer_ns " << ns << std::endl;
    if (ns > 500) return 4;
    for (size_t bytes : {1769472, 2039808, 2818048, 3088384, 3342336}) {
        const size_t total = bytes * batch;
        int sample = 0;
        for (char mode : std::string("HDHDDHDHHD")) {
            q.memset(dst, 0xa5, total).wait_and_throw();
            auto input = mode == 'H' ? host : src;
            const auto begin = Clock::now();
            for (size_t i = 0; i < total; i += bytes) q.memcpy(dst+i, input+i, bytes);
            q.wait_and_throw();
            const auto us = std::chrono::duration<double, std::micro>(Clock::now()-begin).count();
            q.memcpy(readback.data(), dst, total).wait_and_throw();
            if (std::memcmp(host, readback.data(), total)) return 5;
            if (++sample <= 2) continue;
            std::cout << bytes << " " << mode << " " << us << std::endl;
            if (us < 500) return 6;
        }
    }
    sycl::free(dst, q);
    sycl::free(src, q);
    sycl::free(host, q);
    q.throw_asynchronous();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
