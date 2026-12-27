#pragma once
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <unistd.h>

namespace row_pp::seam {
// A finite, opt-in transcript of the last 16 rows of each 1024-row
// subchunk. No unused columns or partially initialized selections.
class Capture {
    static constexpr size_t limit = 96u << 20;
    sycl::queue &q;
    unsigned char *dst = nullptr;
    int fd = -1;
    size_t cursor = 0;
    bool pending = false;
    int count = 0, required = 0;

    void write_all() {
        for (size_t sent = 0; sent < cursor;) {
            ssize_t n = ::write(fd, dst + sent, cursor - sent);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("short PP boundary write");
            sent += size_t(n);
        }
    }

  public:
    Capture(sycl::queue &queue, int64_t rows, int64_t sub, int64_t start, int64_t layers, bool eligible)
        : q(queue) {
        const char *key = std::getenv("STRATA_ROW_CAPTURE_SEAM_FD");
        if (!key)
            return;
        char *end = nullptr;
        long value = std::strtol(key, &end, 10);
        if (!eligible || value < 3 || value > std::numeric_limits<int>::max() || end == key || *end ||
            rows != 2048 || sub != 1024 || layers != 40 || !q.is_in_order() ||
            !(start == 3 || start == 4 || start == 12 || start == 28))
            throw std::runtime_error("short PP boundary geometry");
        fd = int(value);
        required = 1062 + 10 * (start - 3);
        if (::lseek(fd, 0, SEEK_END) != 0)
            throw std::runtime_error("nonempty short PP transcript");
        dst = sycl::malloc_host<unsigned char>(limit, q);
        if (!dst)
            throw std::bad_alloc();
    }

    ~Capture() {
        if (!dst)
            return;
        if (pending)
            q.wait();
        sycl::free(dst, q);
    }
    Capture(const Capture &) = delete;
    Capture &operator=(const Capture &) = delete;

    void add(int layer, int chunk, int tag, int n, const void *src, size_t width) {
        if (!dst)
            return;
        if (!src || layer < 0 || layer > 40 || (chunk != 0 && chunk != 1) || tag < 0 || n != 1024 ||
            width == 0 || width > 32768)
            throw std::runtime_error("short PP boundary source");
        std::array<uint32_t, 4> header{uint32_t(layer), uint32_t(chunk), uint32_t(tag), uint32_t(width)};
        if (sizeof(header) + width * 16 > limit - cursor)
            throw std::runtime_error("short PP boundary limit");
        __builtin_memcpy(dst + cursor, header.data(), sizeof(header));
        cursor += sizeof(header);
        pending = true;
        q.memcpy(dst + cursor, static_cast<const unsigned char *>(src) + (n - 16) * width, 16 * width);
        cursor += 16 * width;
        ++count;
    }

    void scores(int l, int c, int origin, int count_here, int p, const float *values, size_t stride) {
        if (!dst)
            return;
        if (!values || origin < 0 || count_here < 1 || origin + count_here > 1024 || stride < 520)
            throw std::runtime_error("short PP score geometry");
        for (int r = 0; r < count_here; ++r) {
            const int n = p + origin + r + 1;
            if (n <= 2051)
                continue;
            if (c != 1 || origin + r < 992 || n > 2076)
                throw std::runtime_error("short PP score extent");
            const unsigned blocks = (n + 3) / 4;
            std::array<uint32_t, 4> header{uint32_t(l), uint32_t(c), uint32_t(200 + origin + r - 992),
                                           blocks};
            if (sizeof(header) + size_t(blocks) * 4 > limit - cursor)
                throw std::runtime_error("short PP score limit");
            __builtin_memcpy(dst + cursor, header.data(), sizeof(header));
            cursor += sizeof(header);
            pending = true;
            q.memcpy(dst + cursor, values + size_t(r) * stride, size_t(blocks) * 4);
            cursor += size_t(blocks) * 4;
            ++count;
        }
    }

    void selected(int l, int c, int n, int p, int cap, const int32_t *ids, const int32_t *step, int stride,
                  int field) {
        if (!dst)
            return;
        if (!ids || !step || n != 1024 || cap != 2051 || stride <= field || field < 0)
            throw std::runtime_error("short PP selection geometry");
        for (int r = n - 32; r < n; ++r) {
            int width = step[r * stride + field];
            if (width != (p + r + 1 < cap ? p + r + 1 : cap))
                throw std::runtime_error("short PP selection count");
            std::array<uint32_t, 4> header{uint32_t(l), uint32_t(c), uint32_t(100 + r - (n - 32)),
                                           uint32_t(width)};
            if (sizeof(header) + size_t(width) * 4 > limit - cursor)
                throw std::runtime_error("short PP ID limit");
            __builtin_memcpy(dst + cursor, header.data(), sizeof(header));
            cursor += sizeof(header);
            pending = true;
            q.memcpy(dst + cursor, ids + size_t(r) * cap, size_t(width) * 4);
            cursor += size_t(width) * 4;
            ++count;
        }
    }

    void finish() {
        if (!dst)
            return;
        q.wait_and_throw();
        pending = false;
        // 41 residuals, 80 HC mixes, 40 routers, 40 MoE results,
        // 10 QSA outputs and 320 selections per subchunk and all sparse scores.
        if (count != required)
            throw std::runtime_error("incomplete short PP boundary trace");
        write_all();
    }
};
} // namespace row_pp::seam
