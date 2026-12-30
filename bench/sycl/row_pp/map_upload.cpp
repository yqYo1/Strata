// Compare BCS reads from host USM with CPU writes into our own exported
// device allocation. This is a PP transfer test, with no server or model.
#include "strata/sycl/native_copy_list.hpp"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <system_error>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#ifndef __SYCL_DEVICE_ONLY__
#include <immintrin.h>
#endif

namespace native = strata::sycl_backend::native_copy;
using native::check_ze;
using Clock = std::chrono::steady_clock;
using Word = uint32_t;

static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void system_error(const char *operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

static int64_t micros(const timeval &t) {
    return t.tv_sec * 1000000LL + t.tv_usec;
}

static void write_access(int fd, uint64_t phase) {
    dma_buf_sync sync{};
    sync.flags = DMA_BUF_SYNC_WRITE | phase;
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
        if (errno != EINTR && errno != EAGAIN) system_error("sync exported PP memory");
    }
}

static void stream_payload(Word *dst, const Word *src, size_t n) {
#ifndef __SYCL_DEVICE_ONLY__
    // Complete cache lines only. Neither this loop nor the plain copy
    // is allowed to read from the DMA-BUF alias.
    for (size_t i = 0; i < n; i += 16) {
        const auto *s = reinterpret_cast<const __m256i *>(src + i);
        auto *d = reinterpret_cast<__m256i *>(dst + i);
        _mm256_stream_si256(d, _mm256_load_si256(s));
        _mm256_stream_si256(d + 1, _mm256_load_si256(s + 1));
    }
#endif
}

struct ConsumerDrain {
    sycl::queue &q;
    ~ConsumerDrain() {
        strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); }, [] {},
                                               "drain PP map verification");
    }
};

struct Upload {
    ze_context_handle_t ctx;
    size_t bytes;
    void *ptr = nullptr;
    int fd = -1;
    void *map = MAP_FAILED;

    Upload(ze_context_handle_t c, size_t n) : ctx(c), bytes(n) {}
    Upload(const Upload &) = delete;
    Upload &operator=(const Upload &) = delete;
    ~Upload() {
        // The driver owns the export handle, including when a later call fails.
        if (map != MAP_FAILED && munmap(map, bytes))
            strata::sycl_backend::cleanup_fail_stop("unmap PP upload target");
        if (ptr && zeMemFree(ctx, ptr) != ZE_RESULT_SUCCESS)
            strata::sycl_backend::cleanup_fail_stop("release PP upload target");
    }

    void open(ze_device_handle_t device) {
        constexpr auto type = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
        ze_device_external_memory_properties_t caps{ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES};
        check_ze(zeDeviceGetExternalMemoryProperties(device, &caps), "PP export support");
        std::cout << "export " << caps.memoryAllocationExportTypes << std::endl;
        require(caps.memoryAllocationExportTypes & type, "no DMA-BUF device export");
        ze_external_memory_export_desc_t sharing{ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC};
        sharing.flags = type;
        ze_device_mem_alloc_desc_t alloc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
        alloc.pNext = &sharing;
        check_ze(zeMemAllocDevice(ctx, &alloc, bytes, 65536, device, &ptr), "PP device storage");
        require(ptr && uintptr_t(ptr) % 64 == 0, "device alignment");
        void *base{};
        size_t span{};
        check_ze(zeMemGetAddressRange(ctx, ptr, &base, &span), "PP storage span");
        require(base == ptr && span >= bytes, "export bounds");
        ze_external_memory_export_fd_t out{ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD};
        out.flags = type;
        out.fd = -1;
        ze_memory_allocation_properties_t prop{ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES};
        prop.pNext = &out;
        ze_device_handle_t owner{};
        check_ze(zeMemGetAllocProperties(ctx, ptr, &prop, &owner), "PP storage fd");
        require(prop.type == ZE_MEMORY_TYPE_DEVICE && owner == device && out.fd >= 0,
                "unexpected PP storage");
        fd = out.fd;
        map = mmap(nullptr, bytes, PROT_WRITE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) system_error("map PP device allocation");
        require(uintptr_t(map) % 64 == 0, "CPU alignment");
    }
};

// Keep the nearest unambiguous unit. This is per-client residency, not
// per-buffer proof. The GPU consumer and the separate readback are mandatory.
static int64_t resident() {
    int64_t peak = -1;
    for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream stream(entry.path());
        bool xe = false;
        int64_t value = -1;
        std::string line;
        while (std::getline(stream, line)) {
            if (line.starts_with("drm-driver:") && line.ends_with("xe")) xe = true;
            if (!line.starts_with("drm-resident-vram0:")) continue;
            const auto n = std::stoll(line.substr(line.find(':') + 1));
            if (line.ends_with(" KiB")) value = n * 1024;
            if (line.ends_with(" MiB")) value = n * 1048576;
            if (line.ends_with(" B")) value = n;
        }
        if (xe && value > peak) peak = value;
    }
    return peak;
}

static Word pattern(size_t i, Word nonce) {
    return (Word(i) * 2654435761u + 13u) ^ (nonce * 0x6d2b79f5u);
}

int main(int argc, char **argv) try {
    require(argc == 2 && std::strlen(argv[1]) == 1, "mode");
    const int mode = argv[1][0] - '0';
    require(mode >= 0 && mode <= 3, "mode range");
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        if (errors.size()) std::rethrow_exception(*errors.begin());
    }, sycl::property::queue::in_order{});
    require(q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos, "GPU");
    auto c = sycl::get_native<native::backend>(q.get_context());
    auto dev = sycl::get_native<native::backend>(q.get_device());
    auto desc = native::copy_config(q, 1);
    desc.flags |= ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
    constexpr size_t edge = 16384;
    const size_t bytes = mode ? size_t(448) << 20 : size_t(64) << 10;
    const size_t n = bytes / sizeof(Word), total = bytes + 2 * edge * sizeof(Word);
    auto *src = sycl::aligned_alloc_host<Word>(64, n, q);
    auto *back = sycl::aligned_alloc_host<Word>(64, n + edge * 2, q);
    auto *plain = sycl::aligned_alloc_device<Word>(64, n + edge * 2, q);
    auto *error = sycl::malloc_device<Word>(1, q);
    require(src && back && plain && error && n % 256 == 0 && uintptr_t(src) % 64 == 0, "payload");
    {
        Upload buffer(c, total);
        buffer.open(dev);
        auto *mapped = static_cast<Word *>(buffer.map) + edge;
        auto *local = static_cast<Word *>(buffer.ptr);
        native::NativeCopyList copy(c, dev, desc);
        Word bad = 1;
        ConsumerDrain drain{q};
        copy.validate_endpoints(q, local + edge, src);
        copy.validate_endpoints(q, plain + edge, src);
        std::memset(back, 0xa5, total);
        copy.append(plain, back, total);
        copy.append(local, back, total);
        copy.wait();
        std::cout << "storage " << total << " " << resident() << std::endl;
        const std::string order = std::string("0123") +
            (mode < 2 ? "" : mode == 2 ? "0123123023013012" : "2103103203213210");
        auto longest = Clock::duration::zero();
        for (int k = 0; k != 64; ++k) {
            const auto start = Clock::now();
            const auto cost = Clock::now() - start;
            if (cost > longest) longest = cost;
        }
        std::cout << "clock_ns " << std::chrono::duration_cast<std::chrono::nanoseconds>(longest).count()
                  << std::endl;
        Word nonce = 0;
        for (char arm : order) {
            auto *base = arm == '0' ? plain : local;
            const auto key = ++nonce;
            for (size_t i = 0; i < n; ++i) src[i] = pattern(i, key);
            std::memset(back, 0x3c, total);
            rusage before{}, after{};
            require(getrusage(RUSAGE_SELF, &before) == 0, "CPU clock");
            const auto start = Clock::now();
            if (arm <= '1') {
                copy.append(base + edge, src, bytes);
                copy.wait();
            } else {
                // All prior commands are complete. No overlapping GPU access.
                write_access(buffer.fd, DMA_BUF_SYNC_START);
                if (arm == '2') std::memcpy(mapped, src, bytes);
                else stream_payload(mapped, src, n);
#ifndef __SYCL_DEVICE_ONLY__
                _mm_sfence();
#endif
                write_access(buffer.fd, DMA_BUF_SYNC_END);
            }
            const auto stop = Clock::now();
            require(getrusage(RUSAGE_SELF, &after) == 0, "CPU clock");
            // First GPU consumer before any D2H from the payload.
            bad = 1;
            q.memset(error, 0, sizeof(Word));
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
                if (base[edge + id[0]] != pattern(id[0], key)) {
                    sycl::atomic_ref<Word, sycl::memory_order::relaxed, sycl::memory_scope::device,
                        sycl::access::address_space::global_space> flag(*error);
                    flag.store(1);
                }
            });
            q.memcpy(&bad, error, sizeof(Word)).wait_and_throw();
            require(!bad, "compute saw stale PP bytes");
            copy.append(back, base, total);
            copy.wait();
            for (size_t i = 0; i < edge; ++i)
                require(back[i] == 0xa5a5a5a5u && back[n + edge + i] == 0xa5a5a5a5u, "guard");
            require(std::memcmp(back + edge, src, bytes) == 0, "payload readback");
            std::cout << "trial " << arm << " " << key << " " << bytes << " "
                      << std::chrono::duration<double,std::micro>(stop - start).count() << " "
                      << micros(after.ru_utime) - micros(before.ru_utime) << " "
                      << micros(after.ru_stime) - micros(before.ru_stime) << " "
                      << after.ru_nvcsw - before.ru_nvcsw << " "
                      << after.ru_nivcsw - before.ru_nivcsw << " " << resident() << std::endl;
        }
    }
    sycl::free(error, q);
    sycl::free(plain, q);
    sycl::free(back, q);
    sycl::free(src, q);
    std::cout << "PASS" << std::endl;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    std::_Exit(1);
}
