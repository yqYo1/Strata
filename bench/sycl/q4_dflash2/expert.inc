// Component for the Unbound layer-major prefill path only. Keep the
// production dequantizer, two scratch slots, matrix calls and SwiGLU.
namespace prefill_expert_test {
constexpr size_t matrix = 512 * 2048;
constexpr size_t gu_plane = matrix / 32 * 34, down_plane = matrix / 256 * 210;
constexpr size_t blob = 2 * gu_plane + down_plane;
static_assert(blob == 3088384);
constexpr int experts = 32;
constexpr int rows_cap = 8192;
using Heights = std::array<int, 16>;

// Historical heights retained as stress cases. The weight sample is
// independent of the input routing. All experts are from layer 7 (Q8_0 gate/up, Q6_K down).
constexpr Heights shapes[] = {
    {23,1,234,3,1,1,1,43,1,39,21,69,1,104,34,2},
    {200,382,661,441,107,159,58,1073,32,1,31,425,2,14,145,561},
    {192,1,267,2,6590,1,1,1,1,2,1,1,11,1008,52,1},
};

std::vector<uint8_t> weights(const char* path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "expert trunk");
    std::vector<uint8_t> result(experts * blob);
    constexpr int64_t offset[] = {7044498176ll, 7332930304ll, 6823183104ll};
    for (int i = 0; i < experts; ++i) {
        for (int part = 0; part < 3; ++part) {
            const size_t plane = part == 2 ? down_plane : gu_plane;
            file.seekg(offset[part] + int64_t(i * plane));
            file.read(reinterpret_cast<char*>(result.data() + i * blob + part * gu_plane), plane);
            check(bool(file), "expert plane");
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

void coverage(size_t n, const std::vector<float>& got, const std::vector<uint16_t>& h,
              const std::vector<float>& y) {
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
}

// Replay the failed L19 slice sequence using its actual 12/12 expert
// weights. Token indices and hidden states here are synthetic. Every
// assignment maps to one of 4097 source rows with a unique expert.
void replay_l19(bool trace, const char* trunk) {
    constexpr int counts[256] = {
        3, 2, 4062, 1, 3, 1, 0, 0, 489, 0, 1286, 38, 4, 0, 0, 18,
        1, 1, 19, 0, 0, 0, 0, 0, 765, 187, 181, 0, 277, 1, 1101, 2,
        1, 0, 880, 4, 1, 1, 0, 30, 3, 1, 323, 2, 284, 39, 2, 31,
        2, 0, 0, 38, 0, 1602, 1, 80, 0, 1, 9, 0, 10, 0, 111, 0,
        6, 0, 4, 82, 32, 10, 2, 0, 0, 1, 0, 2, 34, 0, 0, 1155,
        4006, 0, 8, 0, 126, 35, 24, 6, 2, 0, 1098, 1, 9, 3, 0, 6,
        0, 0, 5, 0, 30, 12, 10, 108, 2, 9, 5, 1837, 1, 0, 50, 110,
        61, 0, 0, 98, 2, 0, 1, 308, 0, 9, 0, 388, 1, 0, 4, 876,
        0, 36, 84, 129, 19, 22, 4, 31, 30, 7, 51, 0, 187, 1, 526, 0,
        1, 0, 0, 0, 0, 189, 3, 0, 1, 144, 7, 36, 34, 64, 4, 0,
        19, 1, 1, 5, 0, 8, 0, 81, 0, 0, 22, 0, 0, 0, 0, 0,
        0, 1, 22, 20, 50, 1913, 3, 101, 4, 3, 5, 0, 0, 32, 1, 0,
        311, 0, 230, 253, 3, 31, 3, 1, 2, 29, 121, 0, 96, 28, 5, 17,
        45, 22, 1, 548, 82, 0, 0, 0, 0, 3885, 0, 0, 32, 1, 11, 0,
        37, 12, 0, 1, 86, 2, 0, 67, 0, 0, 31, 0, 0, 1, 0, 20,
        30, 0, 0, 0, 2, 17, 38, 0, 5, 43, 48, 0, 76, 1, 0, 123,
    };
    constexpr int64_t offsets[] = {13881115136ll, 14035329536ll, 13729006080ll};
    constexpr size_t plane = matrix / 256 * 144, packed = 3 * plane;
    static_assert(packed == 1769472);
    const int n = trace ? 1 : 4097, total = 8 * n, active = trace ? 8 : 172;
    std::vector<int> ids, sizes, starts;
    std::vector<int32_t> tokens(total);
    std::vector<float> prob(total);
    int next = 0;
    for (int i = 0; i < 256 && int(ids.size()) < active; ++i) {
        if (!counts[i]) continue;
        ids.push_back(i);
        starts.push_back(next);
        sizes.push_back(trace ? 1 : counts[i]);
        next += sizes.back();
    }
    check(next == total && int(ids.size()) == active, "L19 histogram");
    for (int r = 0; r < total; ++r) {
        tokens[r] = r % n;
        prob[r] = 0.25f / (1 + r % 23);
    }
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order(), "L19 queue");
    auto& q = *worker.q;
    const int capacity = trace ? 8 : 8192;
    const auto bytes = [](size_t n, size_t k) { return (n + 256) * k; };
    q4_prefill_screen::AllocationPlan plan(q, {
        bytes(8 * packed, 1), bytes(4 * matrix, 2), bytes(2 * matrix, 2),
        bytes(n * 2048, 2), bytes(capacity * 2048, 2),
        bytes(capacity * 1024, 4), bytes(capacity * 512, 2), bytes(capacity * 2048, 4),
        bytes(total, 4), bytes(total, 4)}, {16, 32});
    Buffer<uint8_t> src(q, 8 * packed);
    Buffer<uint16_t> gu16(q, 4 * matrix), dn16(q, 2 * matrix), bank(q, n * 2048), x(q, capacity * 2048);
    Buffer<float> gu(q, capacity * 1024), down(q, capacity * 2048);
    Buffer<uint16_t> act(q, capacity * 512);
    Buffer<int32_t> tok(q, total);
    Buffer<float> w(q, total);
    plan.confirm(10);
    check(q.get_device().has(sycl::aspect::usm_host_allocations) &&
          q.get_device().get_info<sycl::info::device::max_mem_alloc_size>() >= packed * active, "L19 host USM");
    struct Weights {
        sycl::queue& q;
        uint8_t* data;
        ~Weights() { q.wait(); if (data) sycl::free(data, q); }
    } host{q, sycl::malloc_host<uint8_t>(packed * active, q)};
    check(host.data != nullptr, "L19 pinned weights");
    std::ifstream file(trunk, std::ios::binary);
    for (int j = 0; j < active; ++j) for (int k = 0; k < 3; ++k) {
        file.seekg(offsets[k] + int64_t(ids[j] * plane));
        file.read(reinterpret_cast<char*>(host.data + j * packed + k * plane), plane);
        check(bool(file), "L19 matrix read");
    }
    const auto floats = values(n * 2048, 941);
    std::vector<uint16_t> input(floats.size());
    for (size_t i = 0; i < input.size(); ++i) {
        sycl::half v(floats[i]);
        std::memcpy(&input[i], &v, sizeof(v));
    }
    bank.set(input);
    w.set(prob);
    tok.set(tokens);
    prefill::Gemm gemm;
    std::string err;
    check(gemm.init_external(&q, nullptr, 0, nullptr, 0, err), "L19 GEMM");
    auto audit = prefill::qwen4::PrefillProjections::open(q, n, true);
    check(audit != nullptr, "L19 diagnostic disabled");
    audit->rows(0, tokens.data(), prob.data());
    int groups = 0;
    for (int first = 0; first < active;) {
        int last = first, rows = 0;
        while (last < active && last < first + 16 && rows + sizes[last] <= capacity)
            rows += sizes[last++];
        check(rows > 0, "L19 zero group");
        std::vector<uint16_t> gathered(capacity * 2048, 0xffff);
        for (int r = 0; r < rows; ++r)
            std::memcpy(gathered.data() + r * 2048, input.data() + tokens[starts[first] + r] * 2048, 4096);
        x.set(gathered);
        std::vector<float> first_gu, first_y;
        std::vector<uint16_t> first_h;
        for (int mode = 0; mode < 4; ++mode) {
            q.memset(src.get(), 255, 8 * packed);
            q.memset(gu16.get(), 255, 4 * matrix * 2);
            q.memset(dn16.get(), 255, 2 * matrix * 2);
            q.memset(gu.get(), 255, capacity * 1024 * 4);
            q.memset(act.get(), 255, capacity * 512 * 2);
            q.memset(down.get(), 255, capacity * 2048 * 4);
            worker.drain();
            if (trace) std::printf("L19 begin %d\n", mode);
            // 0 -> 1 removes the per-expert drain. 1 -> 2 uses
            // seven additional lookahead slots. 2 -> 3 adds checks.
            int copied = first;
            for (int j = first; j < last; ++j) {
                const int slots = mode < 2 ? 1 : 8;
                while (copied < last && copied < j + slots) {
                    q.memcpy(src.get() + (copied % slots) * packed, host.data + copied * packed, packed);
                    ++copied;
                }
                auto* p = src.get() + (j % slots) * packed;
                const int o = starts[j] - starts[first], nr = sizes[j], slot = (j - first) % 2;
                auto* a = gu16.get() + slot * 2 * matrix;
                auto* b = dn16.get() + slot * matrix;
                kernels::iq_dequant_expert_f16(12, 12, p, p + plane, p + 2 * plane, 512, 2048, a, b, &q, nullptr);
                gemm.f16(x.get() + o * 2048, a, gu.get() + o * 1024, nr, 1024, 2048);
                prefill::swiglu_interleaved(gu.get() + o * 1024, act.get() + o * 512, nr, &q);
                gemm.f16(act.get() + o * 512, b, down.get() + o * 2048, nr, 2048, 512);
                if (!mode) worker.drain();
                if (mode == 3)
                    audit->inspect(0, ids[j], starts[j], nr, false, packed, host.data + j * packed,
                        p, a, b, tok.get() + starts[j], w.get() + starts[j], bank.get(), x.get() + o * 2048,
                        gu.get() + o * 1024, act.get() + o * 512, down.get() + o * 2048);
            }
            worker.drain();
            if (trace) std::printf("L19 end %d\n", mode);
            auto got = gu.read();
            auto h = act.read();
            auto y = down.read();
            if (!mode) {
                coverage(rows, got, h, y);
                first_gu = std::move(got);
                first_y = std::move(y);
                first_h = std::move(h);
            } else {
                exact(first_gu, got, "L19 gate/up");
                exact(first_h, h, "L19 activation");
                exact(first_y, y, "L19 down");
            }
        }
        exact(gathered, x.read(), "L19 input");
        std::printf("L19 group=%d members=%d rows=%d modes=4\n", groups++, last - first, rows);
        first = last;
    }
    audit->check_fixture_layer();
    exact(tokens, tok.read(), "L19 token order");
    exact(prob, w.read(), "L19 weights");
    exact(input, bank.read(), "L19 bank");
    (void) src.read();
    (void) gu16.read();
    (void) dn16.read();
    worker.drain();
    check(!dpct::strata_common_async_failed.load(), "L19 async failure");
    std::printf("L19 PASS groups=%d active=%d rows=%d\n", groups, active, total);
}

void run(const std::string& action, const char* trunk) {
    const bool trace = action == "expert-trace";
    const bool thorough = action == "expert-check";
    check(trace || thorough, "expert action");
    check_component_test_environment(trace);
    check(!std::getenv("STRATA_DENSE_XMX") && !std::getenv("STRATA_SYCL_GEMM_STAGE") &&
          !std::getenv("STRATA_SYCL_GEMM_NO_STAGE") && !std::getenv("STRATA_KPROF"), "expert overrides");
    if (const char* layer = std::getenv("STRATA_Q4_EXPERT_LAYER")) {
        check(std::string(layer) == "19", "invalid fixture layer");
        replay_l19(trace, trunk);
        return;
    }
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
    auto expand = [&](int e, int slot) {
        auto* p = src.get() + e * blob;
        auto* a = gu16.get() + slot * 2 * matrix;
        auto* d = dn16.get() + slot * matrix;
        kernels::iq_dequant_expert_f16(8, 14, p, p + gu_plane, p + 2 * gu_plane,
                                      512, 2048, a, d, &q, nullptr);
    };
    auto poison = [&](int code) {
        q.memset(gu16.get(), code, 4 * matrix * 2);
        q.memset(dn16.get(), code, 2 * matrix * 2);
    };
    auto compare = [&](int e) {
        std::vector<uint16_t> ref_a, ref_d;
        for (int mode = 0; mode < 2; ++mode) {
            // Keep the unused slot identical and poison the active one differently.
            poison(0xff);
            const int slot = e & 1;
            if (mode) {
                q.memset(gu16.get() + slot * 2 * matrix, 0x7e, 2 * matrix * 2);
                q.memset(dn16.get() + slot * matrix, 0x7e, matrix * 2);
            }
            worker.drain();
            if (trace) std::printf("expert begin %d\n", mode);
            expand(e, slot);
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
        std::printf("expert checked id=%d modes=2 values=3145728\n", e);
    };
    for (int i = 0; i < (trace ? 1 : experts); ++i) compare(i);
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
        // Bit 0 alternates the two decode-independent prefill scratch
        // slots. Bit 1 defers the per-expert wait to the 16-slice cut.
        int start = 0;
        for (int e = 0; e < 16; ++e) {
            const int h = shapes[shape][e];
            const int slot = e & mode & 1;
            expand(e + (shape == 1 ? 16 : 0), slot);
            gemm.f16(x.get() + start * 2048, gu16.get() + slot * 2 * matrix,
                     gu.get() + start * 1024, h, 1024, 2048);
            prefill::swiglu_interleaved(gu.get() + start * 1024, act.get() + start * 512, h, &q);
            gemm.f16(act.get() + start * 512, dn16.get() + slot * matrix,
                     down.get() + start * 2048, h, 2048, 512);
            if (!(mode & 2)) worker.drain();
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
        for (int mode = 0; mode < 4; ++mode) {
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
                coverage(n, got, h, y);
                first_gu = std::move(got);
                first_y = std::move(y);
                first_act = std::move(h);
            } else {
                exact(first_gu, got, "gate/up product");
                exact(first_act, h, "activation");
                exact(first_y, y, "down product");
            }
        }
        std::printf("expert chain g=%d rows=%zu modes=4\n", g, n);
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
