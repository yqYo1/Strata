// Exercise the layer-major Qwen4 prefill recurrence and its output normalization.
namespace prefill_gdn_test {
using Receipt = prefill::qwen4::PrefillDispatch;
using Clock = std::chrono::steady_clock;
constexpr int width = 4096, heads = 32, channels = 8192;
constexpr int state_size = heads * 128 * 128;
constexpr auto geometry = core::kCompiledGeometry;
static_assert(geometry.ssm_state_size == 128 && geometry.ssm_v_heads == heads &&
              geometry.ssm_k_heads == 16 && geometry.ssm_conv_channels == channels);

template<class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const char* label) {
    check(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)), label);
}

void exercise(ComponentTestQueue& worker, int n, int pad, bool trace, bool timed, bool reverse) {
    auto& q = *worker.q;
    const size_t rows = size_t(n) * width, steps = size_t(n) * heads;
    const int ld = width + pad;
    const size_t packed = size_t(n) * ld;
    constexpr auto bytes = [](size_t n, size_t k = 4) { return (n + 256) * k; };
    q4_prefill_screen::AllocationPlan plan(q, {
        bytes(state_size), bytes(size_t(n) * channels), bytes(steps), bytes(steps),
        bytes(rows), bytes(128), bytes(rows), bytes(packed, 2)}, {16, 32});
    Buffer<float> state(q, state_size), h(q, size_t(n) * channels), gate(q, steps), beta(q, steps);
    Buffer<float> z(q, rows), gamma(q, 128), y(q, rows);
    Buffer<uint16_t> normalized(q, packed);
    plan.confirm(8);
    auto initial = values(state_size, 7);
    auto input = values(size_t(n) * channels, 11);
    auto decay = values(steps, 13);
    auto weight = values(steps, 17);
    auto residual = values(rows, 19);
    auto scale = values(128, 23);
    for (auto& v : initial) v *= 0.03125f;
    for (size_t j = 0; j < input.size(); ++j) {
        if (j % channels < 4096) input[j] *= 0.125f;
    }
    for (auto& v : decay) v = (v - 1.f) * 0.03125f;
    for (auto& v : weight) v = v * 0.25f + 0.5f;
    for (auto& v : scale) v = v * 0.125f + 1.f;
    h.set(input);
    gate.set(decay);
    beta.set(weight);
    z.set(residual);
    gamma.set(scale);
    auto call = [&](int mode) {
        Receipt receipt;
        check(!Receipt::active, "nested recurrence receipt");
        Receipt::active = &receipt;
        struct Reset { ~Reset() { Receipt::active = nullptr; } } reset;
        prefill::qwen4::prefill_gdn(mode, state.get(), h.get(), gate.get(), beta.get(), z.get(), gamma.get(),
                                     1.e-6f, y.get(), normalized.get(), n, &q, pad ? ld : 0);
        constexpr Receipt::Kind kinds[] = {Receipt::gdn_pipe, Receipt::gdn_reg, Receipt::gdn_paired};
        check(receipt.calls == 1 && receipt.kind == kinds[mode] && receipt.rows == n, "GDN dispatch");
    };
    std::vector<float> want_state, want_y;
    std::vector<uint16_t> want_norm;
    for (int mode = 0; mode < 3; ++mode) {
        state.set(initial);
        q.memset(y.get(), 255, rows * sizeof(float));
        q.memset(normalized.get(), 255, packed * sizeof(uint16_t));
        worker.drain();
        if (trace) std::printf("gdn enter %d\n", mode);
        call(mode);
        worker.drain();
        if (trace) std::printf("gdn leave %d\n", mode);
        auto final_state = state.read();
        auto raw = y.read();
        auto norm = normalized.read();
        if (!mode) {
            auto finite = [](float v) { return std::isfinite(v); };
            check(std::all_of(final_state.begin(), final_state.end(), finite) && final_state != initial,
                  "GDN recurrent state");
            check(std::all_of(raw.begin(), raw.end(), finite), "GDN raw output");
            for (int t = 0; t < n; ++t) {
                bool live = false;
                for (int c = 0; c < ld; ++c) {
                    const uint16_t v = norm[size_t(t) * ld + c];
                    if (c >= width) check(v == 65535, "GDN padding");
                    else {
                        check((v & 0x7c00) != 0x7c00, "GDN half output");
                        live |= (v & 0x7fff) != 0;
                    }
                }
                check(live, "empty GDN row");
            }
            want_state = std::move(final_state);
            want_y = std::move(raw);
            want_norm = std::move(norm);
        } else {
            exact(final_state, want_state, "GDN final state mismatch");
            exact(raw, want_y, "GDN raw output mismatch");
            exact(norm, want_norm, "GDN normalized output mismatch");
        }
    }
    std::printf("gdn checked rows=%d pad=%d modes=3\n", n, pad);
    std::fflush(stdout);
    if (timed) {
        const int repeats = n == 416 ? 64 : 16;
        auto batch = [&](int mode, int count) {
            state.set(initial);
            const auto start = Clock::now();
            for (int i = 0; i < count; ++i) call(mode);
            worker.drain();
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        };
        for (int mode = 0; mode < 3; ++mode) batch(mode, 2);
        constexpr int order[6][3] = {{0,1,2}, {2,1,0}, {1,2,0}, {0,2,1}, {2,0,1}, {1,0,2}};
        for (int round = 0; round < 12; ++round) {
            for (int mode : order[reverse ? 5 - round % 6 : round % 6]) {
                const auto ns = batch(mode, repeats);
                std::printf("gdn batch %d %d %d %d %d %lld\n", n, pad, round, mode, repeats,
                            static_cast<long long>(ns));
                std::fflush(stdout);
                check(ns >= 5000000, "short GDN batch");
            }
        }
        (void) state.read();
        (void) y.read();
        (void) normalized.read();
    }
    exact(input, h.read(), "GDN input mutated");
    exact(decay, gate.read(), "GDN decay mutated");
    exact(weight, beta.read(), "GDN beta mutated");
    exact(residual, z.read(), "GDN Z mutated");
    exact(scale, gamma.read(), "GDN scale mutated");
    worker.drain();
    check(!dpct::strata_common_async_failed.load(), "GDN asynchronous error");
}

void run(const std::string& action) {
    const bool trace = action == "gdn-trace", reverse = action == "gdn-second";
    const bool timed = reverse || action == "gdn-first";
    check(trace || timed || action == "gdn-check", "GDN action");
    check_component_test_environment(trace);
    for (auto* key : {"STRATA_GDN_PIPELINE", "STRATA_GDN_XE", "STRATA_GDN_REC_HEADS",
                      "STRATA_GDN_KEYHEAD", "STRATA_SYCL_GDN_PREFILL_REG_QK", "STRATA_KPROF"})
        check(!std::getenv(key), key);
    ComponentTestQueue worker;
    check(worker.q && worker.q->is_in_order(), "GDN queue");
    if (timed) {
        auto start = Clock::now();
        for (int i = 0; i < 10000; ++i) (void) Clock::now();
        const double overhead = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10000;
        check(overhead > 0 && overhead < 1000, "GDN timer");
        std::printf("gdn timer %.6f\n", overhead);
    }
    if (trace) exercise(worker, 7, 64, true, false, false);
    else {
        for (int n : {1, 7, 127, 128, 416, 2047, 2048}) {
            if (timed && n != 416 && n != 2048) continue;
            for (int pad : {0, 64}) exercise(worker, n, pad, false, timed, reverse);
        }
    }
    worker.drain();
    std::printf("GDN PASS %s\n", action.c_str());
}
}  // namespace prefill_gdn_test
