// Standalone check of the two serial device-to-host observations used by PP.
// No model weights or attention kernels.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace {
constexpr size_t width = 16 * 256;
constexpr size_t full = 2048 * width;

void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Array {
    sycl::queue &q;
    float *p;
    Array(sycl::queue &q, bool device)
        : q(q), p(device ? sycl::malloc_device<float>(full, q) : sycl::malloc_host<float>(full, q)) {
        require(p, "allocation");
    }
    Array(const Array &) = delete;
    Array &operator=(const Array &) = delete;
    ~Array() {
        q.wait();
        sycl::free(p, q);
    }
};

uint64_t ns(clockid_t id) {
    timespec t{};
    require(!clock_gettime(id, &t), "clock");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

inline uint32_t expected(uint32_t i, uint32_t call) {
    // A permutation of all 23 mantissa bits. Each call changes every word.
    return 0x3f000000u | ((i + call * 524309u) & 0x7fffffu);
}

void write_rows(sycl::queue &q, float *dst, size_t n, uint32_t call) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        dst[i[0]] = sycl::bit_cast<float>(expected(uint32_t(i[0]), call));
    });
}

uint32_t word(float v) { return std::bit_cast<uint32_t>(v); }

void detail(const char *label, const float *p, size_t n, uint32_t call) {
    size_t first = n, end = 0, ranges = 0, bad = 0, stale = 0, poison = 0, zero = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = word(p[i]);
        if (x == expected(uint32_t(i), call))
            continue;
        if (!bad || i != end)
            ++ranges;
        first = std::min(first, i);
        end = i + 1;
        ++bad;
        stale += x == expected(uint32_t(i), call - 1);
        poison += x == 0xffffffffu;
        zero += x == 0;
    }
    std::printf("detail %s %zu %zu %zu %zu %zu %zu %zu %08x %08x\n", label, bad, first, end, ranges, stale,
                poison, zero, first < n ? word(p[first]) : 0u,
                first < n ? expected(uint32_t(first), call) : 0u);
}

void observe(sycl::queue &q, float *dst, float *a, float *b, size_t n, uint32_t call) {
    const size_t bytes = n * sizeof(float);
    write_rows(q, dst, n, call);
    q.memcpy(a, dst, bytes).wait_and_throw();
    q.memset(dst, 255, bytes);
    write_rows(q, dst, n, call);
    q.memcpy(b, dst, bytes).wait_and_throw();
    uint32_t mismatch = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto want = expected(uint32_t(i), call);
        mismatch |= (word(a[i]) ^ want) | (word(b[i]) ^ want);
    }
    if (!mismatch)
        return;
    std::printf("mismatch %u %zu %zu %zu\n", call, n, size_t(reinterpret_cast<uintptr_t>(a) % 2097152),
                size_t(reinterpret_cast<uintptr_t>(b) % 2097152));
    detail("A", a, n, call);
    detail("B", b, n, call);
    std::fflush(stdout);
    // The second result is still live. No competing writes or D2H queue copy.
    Array observer(q, false);
    auto *out = observer.p;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i[0]] = dst[i[0]]; }).wait_and_throw();
    detail("mappedB", out, n, call);
    throw std::runtime_error("copy discrepancy");
}

void process(int arm, int cycles) {
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (auto &e : errors)
                std::rethrow_exception(e);
        },
        sycl::property::queue::in_order{});
    require(q.is_in_order() && q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos,
            "require B570");
    Array dst(q, true);
    const uint64_t wall = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_PROCESS_CPUTIME_ID);
    rusage r0{}, r1{};
    require(!getrusage(RUSAGE_SELF, &r0), "usage start");
    uint64_t elements = 0;
    auto run = [&](float *a, float *b) {
        for (int i = 0; i < cycles; ++i) {
            const size_t n = width * ((i >= 80 && i % 8 == 7) ? 2044 : 2048);
            if (arm == 0) {
                std::vector<float> first(n), second(n);
                observe(q, dst.p, first.data(), second.data(), n, uint32_t(i + 1));
            } else {
                std::fill_n(a, n, 0.f);
                std::fill_n(b, n, 0.f);
                observe(q, dst.p, a, b, n, uint32_t(i + 1));
            }
            elements += n;
        }
        q.wait_and_throw();
    };
    if (arm == 0)
        run(nullptr, nullptr);
    else if (arm == 1) {
        std::vector<float> first(full), second(full);
        run(first.data(), second.data());
    } else {
        Array first(q, false), second(q, false);
        run(first.p, second.p);
    }
    require(!getrusage(RUSAGE_SELF, &r1), "usage end");
    std::printf("copy %d %d %llu %llu %llu %ld %ld\n", arm, cycles, (unsigned long long)elements,
                (unsigned long long)(ns(CLOCK_MONOTONIC) - wall),
                (unsigned long long)(ns(CLOCK_PROCESS_CPUTIME_ID) - cpu), r1.ru_minflt - r0.ru_minflt,
                r1.ru_majflt - r0.ru_majflt);
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 3 && argv[1][0] >= '0' && argv[1][0] <= '2' && !argv[1][1] &&
                (std::string(argv[2]) == "160" || std::string(argv[2]) == "2"),
            "shape");
    process(argv[1][0] - '0', std::stoi(argv[2]));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
