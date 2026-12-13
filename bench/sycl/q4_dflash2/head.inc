// Private Qwen4 decode projection screen on the real full Unbound head.
namespace decode_head_test {
namespace dh = strata::kernels::qwen4_decode_head;
using Clock = std::chrono::steady_clock;

void equal_pack(const std::vector<uint8_t>& raw, const std::vector<uint8_t>& panel) {
    for (int b = 0; b < dh::blocks; ++b) for (int r = 0; r < 8; ++r) {
        const int offset = (r * dh::blocks + b) * 36;
        const int scale = dh::code_bytes + b * 16 + r * 2;
        const int code = b * 256 + r * 32;
        for (int i = 0; i < 2; ++i)
            check(panel[scale + i] == (r < dh::rows ? raw[offset + i] : 0), "head scale bits");
        for (int i = 0; i < 32; ++i)
            check(panel[code + i] == (r < dh::rows ? raw[offset + 4 + i] : 0), "head code bits");
    }
}

void run(const std::string& action, const char* trunk) {
    const bool trace = action == "head-trace", timed = action == "head-first" || action == "head-second";
    check(trace || timed || action == "head-check", "head action");
    check_component_test_environment(trace);
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order(), "head queue");
    auto& q = *worker.q;
    constexpr int HN = dh::rows * H, VN = dh::rows * V, cap = 8 * dh::blocks * 36;
    constexpr size_t head_bytes = size_t(V) * dh::blocks * 34;
    static_assert(V == dh::vocab && H == dh::hidden && dh::packed_bytes <= cap);
    q4_prefill_screen::AllocationPlan plan(q, {head_bytes, (HN + 256) * sizeof(float),
        size_t(cap + 256), (VN + 256) * sizeof(float)}, {16, 32});
    core::NativeHead head;
    std::string err;
    check(head.load({trunk}, H, V, err), err);
    check(head.type() == 8 && head.weight_bytes() == head_bytes && head.weights() &&
          sycl::get_pointer_type(head.weights(), q.get_context()) == sycl::usm::alloc::device &&
          sycl::get_pointer_device(head.weights(), q.get_context()) == q.get_device(), "Unbound Q8_0");
    Buffer<float> x(q, HN), y(q, VN);
    Buffer<uint8_t> a(q, cap);
    auto select = [&](int mode, int n, int t) {
        return dh::select(mode, head.type(), head.weights(), H, n, t, a.get(), 0, &q);
    };
    bool refused = false;
    try { (void)select(2, V, dh::rows); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused && head.build_q8_soa_cache(), "unregistered or repacked head");
    plan.confirm(4);
    check(select(2, V - 1, dh::rows) == dh::Route::native &&
          select(1, V, dh::rows - 1) == dh::Route::native &&
          kernels::b60_cached_mtp_q8_weight(head.weights(), V, H, dh::rows, 0) == head.weights(),
          "wrong shape or layout selection");
    auto execute = [&](int mode, int runs) {
        int reached = 0;
        const auto start = Clock::now();
        for (int i = 0; i < runs; ++i) {
            const auto route = select(mode, V, dh::rows);
            reached += int(route) == mode;
            dh::prepare(route, x.get(), a.get(), H, dh::rows, &q);
            dh::project(route, head.type(), head.weights(), a.get(), y.get(), H, V, dh::rows, &q);
        }
        worker.drain();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        check(reached == runs && !dpct::strata_common_async_failed.load(), "unexpected decode dispatch");
        return ms;
    };
    std::vector<float> expected;
    std::vector<uint8_t> raw;
    auto inspect = [&](int mode, bool reference) {
        auto bytes = a.read();
        const int used = mode == 2 ? dh::packed_bytes : dh::raw_bytes;
        check(std::all_of(bytes.begin() + used, bytes.end(), [](uint8_t b) { return b == 0xcd; }),
              "activation scratch overrun");
        auto result = y.read();
        if (reference) {
            check(std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }),
                  "nonfinite reference logits");
            expected = std::move(result);
            raw = std::move(bytes);
        } else {
            if (mode == 2) equal_pack(raw, bytes);
            else check(bytes == raw, "Q8_1 input");
            check(std::memcmp(expected.data(), result.data(), VN * sizeof(float)) == 0, "Q8_0 logits");
        }
        worker.drain();
    };
    auto poison = [&] {
        q.memset(a.get(), 0xcd, cap);
        q.memset(y.get(), 0xff, VN * sizeof(float));
        worker.drain();
    };
    const int fixtures = timed || trace ? 1 : 5;
    for (int f = 0; f < fixtures; ++f) {
        auto v = values(HN, 3261 + f);
        for (int i = 0; i < HN; ++i) {
            if (f == 1) v[i] = 0;
            if (f == 2) v[i] = i % 32 ? (float(i % 15) - 7.5f) : (i & 32) ? 127.f : -127.f;
            if (f == 3) v[i] *= (i & 32) ? 1.e-7f : 9.e6f;
            if (f == 4) v[i] = (i % 32 == (i / 32) % 32) ? float(i % 97) - 48.f : 0.f;
        }
        x.set(v);
        for (int mode = 0; mode < 3; ++mode) {
            poison();
            if (trace) std::fprintf(stderr, "head begin %d\n", mode);
            execute(mode, 1);
            if (trace) std::fprintf(stderr, "head end %d\n", mode);
            inspect(mode, mode == 0);
            check(x.read() == v, "activation input changed");
            std::printf("head checked set=%d mode=%d values=%d\n", f, mode, VN);
        }
    }
    if (timed) {
        const auto start = Clock::now();
        for (int i = 0; i < 10000; ++i) (void)Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10000;
        check(ns > 0 && ns < 1000, "head timer overhead");
        std::printf("head timer_ns=%.3f\n", ns);
        for (int r = 0; r < 12; ++r) for (int i = 0; i < 3; ++i) {
            const bool reverse = (r % 6 >= 3) != (action == "head-second");
            const int mode = (r + (reverse ? 2 - i : i)) % 3;
            poison();
            const double ms = execute(mode, 8);
            check(std::isfinite(ms) && ms >= 5, "head batch duration");
            inspect(mode, false);
            std::printf("head sample round=%d mode=%d count=8 ms=%.6f\n", r, mode, ms);
        }
    }
    worker.drain();
    check(!dpct::strata_common_async_failed.load(), "head worker failure");
    std::printf("decode head PASS %s\n", action.c_str());
}
} // namespace decode_head_test
