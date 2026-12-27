#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <optional>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>

namespace row_engine::prefill_mid {
// Exclusive to the single serial PP stream. Captured vectors keep their
// regular representation in the prompt cache and never hold USM pointers.
class Transport {
    struct Piece {
        uint8_t *to;
        size_t offset, bytes;
    };
    std::array<Piece, 61> spans{};
    std::optional<sycl::queue> stream;
    uint8_t *host = nullptr;
    size_t copies = 0, capacity = 0, filled = 0;

    struct Sample {
        uint64_t wall, user, system, switches;
        static Sample read() {
            timespec ts{};
            rusage r{};
            if (getrusage(RUSAGE_THREAD, &r) || clock_gettime(CLOCK_MONOTONIC_RAW, &ts))
                throw std::runtime_error("PP transfer counters");
            auto us = [](timeval v) { return uint64_t(v.tv_sec) * 1000000u + v.tv_usec; };
            return {uint64_t(ts.tv_sec) * 1000000000u + ts.tv_nsec, us(r.ru_utime), us(r.ru_stime),
                    uint64_t(r.ru_nivcsw)};
        }
    };
    struct Region {
        uint64_t n = 0, ns = 0, user = 0, system = 0, switches = 0;
        void add(Sample prev) {
            const auto end = Sample::read();
            ++n;
            ns += end.wall - prev.wall;
            user += end.user - prev.user;
            system += end.system - prev.system;
            switches += end.switches - prev.switches;
        }
        void print(const char *name) const {
            std::fprintf(stderr, "ROWTRANSFER %s %llu %llu %llu %llu %llu\n", name, (unsigned long long)n,
                         (unsigned long long)ns, (unsigned long long)user, (unsigned long long)system,
                         (unsigned long long)switches);
        }
    };
    Region page, issue, drain, scatter;
    bool measure = false, released = false;

    static int option() {
        static const int value = [] {
            const auto *t = std::getenv("STRATA_ROW_PP_PIN");
            if (!t)
                return 0;
            if (*t < '0' || *t > '1' || t[1])
                throw std::logic_error("PP host storage");
            return *t - '0';
        }();
        return value;
    }

  public:
    Transport() = default;
    Transport(const Transport &) = delete;
    Transport &operator=(const Transport &) = delete;

    void expect(size_t n) {
        if (n != 66179112 || capacity)
            throw std::logic_error("unexpected transfer extent");
        measure = std::getenv("STRATA_ROW_TRANSFER_CLOCK") != nullptr;
        capacity = n;
    }
    sycl::event enqueue(sycl::queue &q, uint8_t *dst, const void *src, size_t n) {
        if (!stream) {
            auto begin = measure ? Sample::read() : Sample{};
            stream.emplace(q);
            if (option()) {
                host = sycl::malloc_host<uint8_t>(capacity, q);
                if (!host)
                    throw std::bad_alloc();
            }
            if (measure)
                page.add(begin);
        }
        if (!q.is_in_order() || q != *stream || copies >= spans.size() || !n || n > capacity - filled)
            throw std::logic_error("PP transfer range");
        spans[copies++] = {dst, filled, n};
        auto *to = host ? host + filled : dst;
        filled += n;
        if (!measure)
            return q.memcpy(to, src, n);
        const auto begin = Sample::read();
        auto e = q.memcpy(to, src, n);
        issue.add(begin);
        return e;
    }
    void materialize(sycl::event &last) {
        auto start = measure ? Sample::read() : Sample{};
        last.wait_and_throw();
        if (measure) {
            drain.add(start);
            start = Sample::read();
        }
        const bool pinned = host != nullptr;
        if (copies != spans.size() || filled != capacity)
            throw std::logic_error("incomplete PP transfers");
        if (host) {
            for (const auto &piece : spans)
                std::memcpy(piece.to, host + piece.offset, piece.bytes);
            auto *block = host;
            host = nullptr;
            sycl::free(block, *stream);
        }
        released = true;
        if (measure) {
            scatter.add(start);
            page.print("page");
            issue.print("issue");
            drain.print("drain");
            scatter.print("scatter");
        }
        std::fprintf(stderr, "ROWPIN %u %zu %zu\n", unsigned(pinned), copies, filled);
    }
    ~Transport() {
        if (!stream || released)
            return;
        // On an error during submission even a pending event can refer
        // to an earlier copy. Drain before releasing the destination.
        try {
            stream->wait();
            if (host)
                sycl::free(host, *stream);
        } catch (...) {
            std::fputs("PP host state cleanup failed\n", stderr);
            std::terminate();
        }
    }
};
} // namespace row_engine::prefill_mid
