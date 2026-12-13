// Component for the Unbound layer-major prefill path only. Keep the
// production dequantizer, two scratch slots, matrix calls and SwiGLU.
namespace prefill_expert_test {
using Clock = std::chrono::steady_clock;
constexpr size_t matrix = 512 * 2048, packed = (matrix / 256) * 144;
constexpr int experts = 32;
constexpr int rows_cap = 8192;
using Heights = std::array<int, 16>;

// Historical heights retained as stress cases. The weight sample is
// independent of the input routing. All experts are from layer 10.
constexpr Heights shapes[] = {
    {23,1,234,3,1,1,1,43,1,39,21,69,1,104,34,2},
    {200,382,661,441,107,159,58,1073,32,1,31,425,2,14,145,561},
    {192,1,267,2,6590,1,1,1,1,2,1,1,11,1008,52,1},
};

std::vector<uint8_t> weights(const char* path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "expert trunk");
    std::vector<uint8_t> result((experts + 1) * 3 * packed);
    constexpr int64_t offset[] = {9354222848ll, 9508437248ll, 9202113792ll};
    for (int i = 0; i < experts; ++i) {
        for (int part = 0; part < 3; ++part) {
            file.seekg(offset[part] + int64_t(i * packed));
            file.read(reinterpret_cast<char*>(result.data() + (3 * i + part) * packed), packed);
            check(bool(file), "expert plane");
        }
    }
    // Extra synthetic blocks cover both nibble ranges, all scale bits,
    // normalized, subnormal, negative and signed-zero half factors.
    constexpr uint16_t scales[] = {0, 1, 0x8000, 0x8001, 0x3ff, 0x400, 0xaccd, 0x3555};
    uint32_t seed = 0x2411a;
    for (size_t off = experts * 3 * packed; off < result.size(); off += 144) {
        for (size_t j = 0; j < 144; ++j) {
            seed = seed * 1664525u + 1013904223u;
            result[off + j] = uint8_t(seed >> 24);
        }
        for (size_t i = 0; i < 2; ++i) {
            const auto s = scales[((off / 144) >> (i * 3)) & 7];
            result[off + 2 * i] = uint8_t(s);
            result[off + 2 * i + 1] = uint8_t(s >> 8);
        }
    }
    return result;
}

template<class E>
void exact(const std::vector<E>& ref, const std::vector<E>& out, const char* label) {
    check(out.size() == ref.size() && !ref.empty(), label);
    if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(E))) {
        size_t i = 0;
        while (i < ref.size() && !std::memcmp(&ref[i], &out[i], sizeof(E))) ++i;
        std::fprintf(stderr, "expert %s first mismatch %zu of %zu\n", label, i, ref.size());
        throw std::runtime_error(label);
    }
}

void run(const std::string& action, const char* trunk) {
    const bool trace = action == "expert-trace";
    const bool thorough = action == "expert-check";
    const bool reverse = action == "expert-second";
    check(trace || thorough || reverse || action == "expert-first", "expert action");
    check_component_test_environment(trace);
    check(!std::getenv("STRATA_DENSE_XMX") && !std::getenv("STRATA_SYCL_GEMM_STAGE") &&
          !std::getenv("STRATA_SYCL_GEMM_NO_STAGE") && !std::getenv("STRATA_KPROF"), "expert overrides");
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order(), "prefill expert queue");
    auto& q = *worker.q;
    const auto host = weights(trunk);
    constexpr size_t rows = rows_cap;
    constexpr auto bytes = [](size_t n, size_t k) { return (n + 256) * k; };
    q4_prefill_screen::AllocationPlan plan(q, {
        bytes(host.size(), 1), bytes(4 * matrix, 2), bytes(2 * matrix, 2),
        bytes(rows * 2048, 2), bytes(rows * 1024, 4), bytes(rows * 512, 2),
        bytes(rows * 2048, 4)}, {16, 32});
    Buffer<uint8_t> src(q, host.size());
    Buffer<uint16_t> gu16(q, 4 * matrix), dn16(q, 2 * matrix), x(q, rows * 2048);
    Buffer<float> gu(q, rows * 1024);
    Buffer<uint16_t> act(q, rows * 512);
    Buffer<float> down(q, rows * 2048);
    plan.confirm(7);
    src.set(host);
    auto expand = [&](int mode, int e, int slot) {
        auto* p = src.get() + e * 3 * packed;
        auto* a = gu16.get() + slot * 2 * matrix;
        auto* d = dn16.get() + slot * matrix;
        if (mode == 0)
            kernels::iq_dequant_expert_f16(12, 12, p, p + packed, p + 2 * packed, 512, 2048, a, d, &q, nullptr);
        else
            prefill::qwen4::expand_prefill_expert(mode, q, p, p + packed, p + 2 * packed, a, d);
    };
    auto poison = [&](int code) {
        q.memset(gu16.get(), code, 4 * matrix * 2);
        q.memset(dn16.get(), code, 2 * matrix * 2);
    };
    auto compare = [&](int e) {
        std::vector<uint16_t> ref_a, ref_d;
        for (int mode = 0; mode < 5; ++mode) {
            // Keep the unused slot identical and poison the active one differently.
            poison(0xff);
            const int slot = e & 1;
            if (mode) {
                q.memset(gu16.get() + slot * 2 * matrix, 0x7e, 2 * matrix * 2);
                q.memset(dn16.get() + slot * matrix, 0x7e, matrix * 2);
            }
            worker.drain();
            if (trace) std::printf("expert begin %d\n", mode);
            expand(mode, e, slot);
            worker.drain();
            if (trace) std::printf("expert end %d\n", mode);
            auto a = gu16.read();
            auto d = dn16.read();
            if (!mode) {
                auto valid = [slot](const auto& v) {
                    for (size_t i = 0; i < v.size(); ++i) {
                        if (i / (v.size() / 2) == size_t(slot)) {
                            if ((v[i] & 0x7c00) == 0x7c00) return false;
                        } else if (v[i] != 0xffff) return false;
                    }
                    return true;
                };
                check(valid(a) && valid(d), "incomplete or nonfinite reference expert");
                ref_a = std::move(a);
                ref_d = std::move(d);
            } else {
                exact(ref_a, a, "interleaved");
                exact(ref_d, d, "down");
            }
        }
        std::printf("expert checked id=%d modes=5 values=3145728\n", e);
    };
    if (thorough) {
        for (int i = 0; i <= experts; ++i) compare(i);
    } else {
        compare(0);
        if (!trace) compare(experts - 1);
    }
    prefill::Gemm gemm;
    std::string err;
    check(gemm.init_external(&q, nullptr, 0, nullptr, 0, err), "prefill expert GEMM");
    std::vector<uint16_t> input(rows * 2048);
    {
        const auto raw = values(input.size(), 903);
        for (size_t i = 0; i < raw.size(); ++i) {
            const sycl::half v(raw[i]);
            std::memcpy(&input[i], &v, sizeof(v));
        }
    }
    x.set(input);
    auto chain = [&](int mode, int shape) {
        int start = 0;
        for (int e = 0; e < 16; ++e) {
            const int h = shapes[shape][e];
            const int slot = e & 1;
            expand(mode, e, slot);
            gemm.f16(x.get() + start * 2048, gu16.get() + slot * 2 * matrix,
                     gu.get() + start * 1024, h, 1024, 2048);
            prefill::swiglu_interleaved(gu.get() + start * 1024, act.get() + start * 512, h, &q);
            gemm.f16(act.get() + start * 512, dn16.get() + slot * matrix,
                     down.get() + start * 2048, h, 2048, 512);
            start += h;
        }
    };
    for (int g = 0; g < (trace ? 1 : 3); ++g) {
        size_t n = 0;
        for (const int v : shapes[g]) {
            check(v > 0 && n + v <= rows, "expert slice height");
            n += v;
        }
        std::vector<float> first_gu, first_y;
        std::vector<uint16_t> first_act;
        for (int mode = 0; mode < 5; ++mode) {
            q.memset(gu.get(), 255, rows * 1024 * 4);
            q.memset(act.get(), 255, rows * 512 * 2);
            q.memset(down.get(), 255, rows * 2048 * 4);
            poison(255);
            if (trace) std::printf("expert projection %d begin\n", mode);
            chain(mode, g);
            worker.drain();
            if (trace) std::printf("expert projection %d end\n", mode);
            auto got = gu.read();
            auto y = down.read();
            auto h = act.read();
            if (!mode) {
                auto valid = [n](const auto& v, size_t width, auto finite) {
                    for (size_t i = 0; i < n * width; ++i)
                        if (!finite(v[i])) return false;
                    const auto* begin = reinterpret_cast<const uint8_t*>(v.data() + n * width);
                    const auto* end = reinterpret_cast<const uint8_t*>(v.data() + v.size());
                    return std::all_of(begin, end, [](uint8_t ch) { return ch == 255; });
                };
                auto normal = [](float v) { return std::isfinite(v); };
                check(valid(got, 1024, normal) && valid(y, 2048, normal) &&
                      valid(h, 512, [](uint16_t v) { return (v & 0x7c00) != 0x7c00; }),
                      "expert chain coverage");
                first_gu = std::move(got);
                first_y = std::move(y);
                first_act = std::move(h);
            } else {
                exact(first_gu, got, "gate/up product");
                exact(first_act, h, "activation");
                exact(first_y, y, "down product");
            }
        }
        std::printf("expert chain g=%d rows=%zu modes=5\n", g, n);
    }
    if (!thorough && !trace) {
        auto start = Clock::now();
        for (int i = 0; i < 10000; ++i) (void) Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10000;
        check(ns > 0 && ns < 1000, "expert timer");
        std::printf("expert timer_ns=%.3f\n", ns);
        for (int g = -1; g < 3; ++g) {
            const int count = g < 0 ? 256 : 8;
            auto repeat = [&](int mode, int n) {
                if (g < 0) {
                    for (int i = 0; i < n; ++i) {
                        expand(mode, i % experts, i % 2);
                        if ((i + 1) % 16 == 0) worker.drain();
                    }
                } else {
                    for (int i = 0; i < n; ++i) {
                        chain(mode, g);
                        worker.drain();
                    }
                }
            };
            for (int mode = 0; mode < 5; ++mode) repeat(mode, g < 0 ? experts : 1);
            for (int r = 0; r < 10; ++r) {
                for (int s = 0; s < 5; ++s) {
                    const int mode = (r + (((r >= 5) != reverse) ? 4 - s : s)) % 5;
                    start = Clock::now();
                    repeat(mode, count);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    std::printf("expert sample g=%d r=%d mode=%d n=%d ms=%.6f\n", g, r, mode, count, ms);
                    check(std::isfinite(ms) && ms >= 5, "expert batch duration");
                }
            }
        }
    }
    exact(host, src.read(), "input");
    exact(input, x.read(), "activation input");
    (void) gu16.read();
    (void) dn16.read();
    (void) gu.read();
    (void) act.read();
    (void) down.read();
    worker.drain();
    check(!dpct::strata_common_async_failed.load(), "prefill common queue");
    std::printf("prefill expert PASS %s\n", action.c_str());
}
}  // namespace prefill_expert_test
