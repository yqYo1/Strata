// Full-chunk Qwen4 PP. Use the linked worker's projection and mixing calls.
// Inputs with exactly representable dots distinguish epilogue differences
// from matrix accumulation order.
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "upmix_local.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace row_pp::upmix {
namespace ref = strata::prefill;
constexpr int count = 7, batch = 16;
static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

template<class T> struct Buffer {
    sycl::queue &q;
    const size_t n;
    T *base;
    static constexpr int guard = 256 / sizeof(T);
    Buffer(sycl::queue &s, size_t length) : q(s), n(length),
        base(sycl::aligned_alloc_device<T>(256, n + 2 * guard, q)) {
        if (!base) throw std::bad_alloc();
        q.memset(base, 0xa7, (n + 2 * guard) * sizeof(T));
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { q.wait(); sycl::free(base, q); }
    T *get() const { return base + guard; }
    void upload(const std::vector<T> &data) {
        require(data.size() == n, "upload length");
        q.memcpy(get(), data.data(), n * sizeof(T)).wait_and_throw();
    }
    void poison() { q.memset(get(), 0xff, n * sizeof(T)); }
    void check() const {
        std::array<unsigned char, 512> edges;
        q.memcpy(edges.data(), base, 256).wait_and_throw();
        q.memcpy(edges.data() + 256, get() + n, 256).wait_and_throw();
        require(std::all_of(edges.begin(), edges.end(), [](auto b){ return b == 0xa7; }), "canary");
    }
    std::vector<T> read() {
        check();
        std::vector<T> data(n);
        q.memcpy(data.data(), get(), n * sizeof(T)).wait_and_throw();
        return data;
    }
};

static uint32_t rand_at(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352d;
    i ^= i >> 15;
    i *= 0x846ca68b;
    return i ^ (i >> 16);
}
static float val(uint16_t a) { return std::bit_cast<float>(uint32_t(a) << 16); }
static uint16_t word(uint32_t id, int fixture) {
    uint32_t u = rand_at(id);
    if (!fixture) return uint16_t(std::bit_cast<uint32_t>((int(u % 31) - 15) * 0.03125f) >> 16);
    // All 7 mantissa bits and a 9-bin exponent range.
    return uint16_t((u & 0x807f) | ((119 + ((u >> 19) % 9)) << 7));
}

struct Image {
    std::vector<float> g, y;
    std::vector<uint16_t> b, h;
};

struct Trial {
    sycl::queue &q;
    ref::Gemm op;
    Buffer<uint16_t> x{q, tokens * inner}, w{q, dim * inner};
    Buffer<float> r{q, tokens * dim}, rs{q, tokens * channels}, scale{q, dim};
    Buffer<float> g{q, tokens * dim}, y{q, tokens * width};
    Buffer<uint16_t> b{q, tokens * width}, h{q, tokens * width};
    std::vector<uint16_t> xx, ww;
    explicit Trial(sycl::queue &s) : q(s) {
        std::string err;
        if (!op.init_external(&q, nullptr, 0, nullptr, 0, err)) throw std::runtime_error(err);
        require(!op.bf16_converts_x(), "BF16 configuration");
    }
    void inputs(int fixture) {
        xx.resize(x.n);
        ww.resize(w.n);
        for (size_t i = 0; i < xx.size(); ++i) xx[i] = word(i + 19391, fixture);
        for (size_t i = 0; i < ww.size(); ++i) ww[i] = word(i + 800661, fixture);
        // Independent saturated, zero and mixed gates on every channel.
        for (int k = 0; k < inner; ++k) {
            xx[k] = 0x3f80;
            for (int c = 0; c < channels; ++c) {
                size_t a = c * width * inner + k;
                ww[a] = 0xbf00;
                ww[a + inner] = 0x3f00;
                ww[a + 2 * inner] = 0;
            }
        }
        x.upload(xx);
        w.upload(ww);
        std::vector<float> z(r.n);
        for (size_t i = 0; i < z.size(); ++i)
            z[i] = (int(rand_at(i + 33554432) >> 10) - (1 << 21)) * 0x1p-20f;
        r.upload(z);
        z.resize(rs.n);
        for (size_t i = 0; i < z.size(); ++i)
            z[i] = 0.25f + float(rand_at(i + 8388608) >> 11) * 0x1p-20f;
        rs.upload(z);
        for (size_t i = 0; i < z.size(); ++i)
            z[i] = 1.f + float(rand_at(i + 16777216) >> 12) * 0x1p-21f;
        scale.upload(z);
    }
    void call(int m) {
        Chunk p{x.get(), w.get(), r.get(), rs.get(), scale.get(),
                g.get(), y.get(), b.get(), h.get()};
        switch (m) {
        case 0: op.bf16(p.low, p.up, p.gates, tokens, dim, inner); break;
        case 1: local_project<8, false>(q, p); break;
        case 2: local_project<8, true>(q, p); break;
        case 3: project<16, false>(q, p); break;
        case 4: project<16, true>(q, p); break;
        case 5: project<16, false, 128>(q, p); break;
        case 6: project<16, true, 128>(q, p); break;
        default: throw std::logic_error("mode");
        }
        if (m == 0 || m % 2)
            ref::gr_mix_r(p.residual, p.scales, p.norm, p.gates, p.mixed, p.bf, tokens, &q, p.fp);
    }
    Image capture(int m) {
        g.poison(); y.poison(); b.poison(); h.poison();
        call(m);
        q.wait_and_throw();
        x.check(); w.check(); r.check(); rs.check(); scale.check();
        auto out = Image{g.read(), y.read(), b.read(), h.read()};
        const bool fused = m && !(m % 2);
        for (float gate : out.g)
            require(fused ? std::bit_cast<uint32_t>(gate) == 0xffffffff : std::isfinite(gate),
                    "missing projection or global intermediate");
        for (size_t i = 0; i < out.y.size(); ++i)
            require(std::isfinite(out.y[i]) && (out.b[i] & 0x7f80) != 0x7f80 &&
                    (out.h[i] & 0x7c00) != 0x7c00, "nonfinite or missing output");
        if (!fused) {
            for (int c = 0; c < channels; ++c) {
                int a = width * c;
                require(out.g[a] == -128 && out.g[a+1] == 128 && out.g[a+2] == 0, "gate sentinel");
            }
        }
        return out;
    }
    double dot(int i) const {
        double v = 0;
        for (int k = 0; k < inner; ++k)
            v += double(val(xx[(i / dim) * inner + k])) * val(ww[(i % dim) * inner + k]);
        return v;
    }
    void compare(const Image &base, const Image &out, int fixture, int m, int control) {
        const bool gates = !m || m % 2;
        size_t ng = 0, ny = 0, nb = 0, nh = 0;
        float dg = 0, dy = 0;
        if (gates) {
            for (size_t i = 0; i < out.g.size(); ++i) {
                float a = base.g[i], b0 = out.g[i];
                if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b0)) {
                    if (!ng) std::printf("gate %d %d %zu %a %a %.17g\n", fixture, m, i, a, b0, dot(i));
                    ++ng;
                    dg = std::max(dg, std::abs(a - b0));
                }
            }
            for (int j = 0; j < 2048; ++j) {
                int i = rand_at(j+505) % (tokens * dim);
                require(std::abs(dot(i)-out.g[i]) <= (fixture ? 0.0001 : 0.0), "FP64 sample");
            }
        }
        for (size_t i = 0; i < out.y.size(); ++i) {
            float a = base.y[i], f = out.y[i];
            if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(f)) {
                if (!ny) std::printf("mix %d %d %d %zu %a %a\n", fixture, m, control, i, a, f);
                ++ny;
                dy = std::max(dy, std::abs(a - f));
            }
            nb += base.b[i] != out.b[i];
            nh += base.h[i] != out.h[i];
        }
        std::printf("check %d %d %d %zu %zu %zu %zu %.9g %.9g\n",
                    fixture, m, control, ng, ny, nb, nh, dg, dy);
        std::fflush(stdout);
        require(dg <= (fixture ? 0.0001f : 0.0f) && dy <= 0.0001f, "numerical stop");
        if (m == 0 || control != 0)
            require(!(ng || ny || nb || nh), "repetition or epilogue differs");
    }
};

using Clock = std::chrono::steady_clock;
static long long elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
}
static long long usage(timeval t) { return 1000000LL * t.tv_sec + t.tv_usec; }
static rusage cpu() {
    rusage r{};
    require(getrusage(RUSAGE_SELF, &r) == 0, "process clock");
    return r;
}

static void run() {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (const auto &e : errors) std::rethrow_exception(e);
    }, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    require(q.is_in_order() && q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            dev.get_info<sycl::info::device::name>().find("B570") != std::string::npos &&
            dev.get_info<sycl::info::device::local_mem_size>() >= 32768, "target queue");
    require(!std::getenv("STRATA_DENSE_XMX") && !std::getenv("STRATA_BF16_TC") &&
            !std::getenv("STRATA_SYCL_GEMM_STAGE") && !std::getenv("STRATA_SYCL_BF16_DET"),
            "unplanned projection");
    Trial a(q);
    for (int f : {0, 1}) {
        a.inputs(f);
        auto base = a.capture(0);
        a.compare(base, a.capture(0), f, 0, 0);
        for (int m : {1, 3, 5}) {
            auto plain = a.capture(m);
            a.compare(base, plain, f, m, 0);
            auto merged = a.capture(m+1);
            a.compare(base, merged, f, m+1, 0);
            a.compare(plain, merged, f, m+1, m);
        }
    }
    auto start = Clock::now();
    for (int i = 0; i < 8192; ++i) require(Clock::now() >= start, "timer");
    std::printf("timer 8192 %lld\n", elapsed(start));
    for (int m = 0; m < count; ++m) {
        a.call(m); a.call(m); q.wait_and_throw();
    }
    for (int round = 0; round < 2*count; ++round) {
        for (int step = 0; step < count; ++step) {
            const int j = round < count ? round*count + step : 2*count*count-1-(round*count+step);
            const int m = (j/count + j%count) % count;
            const auto r0 = cpu();
            auto begin = Clock::now();
            for (int i = 0; i < batch; ++i) a.call(m);
            q.wait_and_throw();
            auto ns = elapsed(begin);
            auto r1 = cpu();
            std::printf("time %d %d %d %d %lld %lld %lld %ld %ld\n", round, step, m, batch, ns,
                usage(r1.ru_utime)-usage(r0.ru_utime), usage(r1.ru_stime)-usage(r0.ru_stime),
                r1.ru_nvcsw-r0.ru_nvcsw, r1.ru_nivcsw-r0.ru_nivcsw);
        }
    }
    const auto tail = a.capture(0);
    a.compare(tail, a.capture(0), 1, 0, 0);
    for (int m = 1; m < count; ++m) a.compare(tail, a.capture(m), 1, m, 0);
}
} // namespace row_pp::upmix

int main() try {
    row_pp::upmix::run();
    std::puts("HC PP done");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "HC PP error %s\n", e.what());
    return 1;
}
