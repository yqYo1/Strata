// SPDX-License-Identifier: MIT
// Included inside the private parity executable's anonymous namespace.
namespace prefill_scatter_test {
namespace ord = strata::prefill::qwen4::ordered;
using Clock = std::chrono::steady_clock;

struct Worker {
    std::shared_ptr<std::atomic<bool>> failed = std::make_shared<std::atomic<bool>>(false);
    sycl::queue* q = dpct::get_current_device().create_in_order_queue_with_handler(
        [flag = failed](sycl::exception_list list) noexcept { if (list.size()) flag->store(true); });

    Worker() = default;
    Worker(const Worker&) = delete;
    ~Worker() {
        if (q) dpct::get_current_device().destroy_queue(q);
    }
    void drain() const {
        q->wait_and_throw();
        check(!failed->load(), "asynchronous prefill scatter failure");
    }
};

struct Pinned {
    sycl::queue& q;
    int32_t* ids;
    float* weights;
    Pinned(sycl::queue& s, size_t count) : q(s), ids(sycl::malloc_host<int32_t>(count, q)) {
        if (!ids) throw std::bad_alloc();
        try {
            weights = sycl::malloc_host<float>(count, q);
            if (!weights) throw std::bad_alloc();
        } catch (...) {
            sycl::free(ids, q);
            throw;
        }
    }
    Pinned(const Pinned&) = delete;
    ~Pinned() {
        q.wait();
        sycl::free(ids, q);
        sycl::free(weights, q);
    }
};

void host_checks() {
    ord::Links links(65536);
    std::vector<int32_t> ids(8192);
    for (int i = 0; i < 8192; ++i) ids[i] = i;
    ids.front() = ids.back() = 65535;
    check(links.encode(ids.data(), 0, 8192) == 1 &&
          ids.front() == (65535 | (8191 << 16)) && ids.back() == (65535 | ord::follower),
          "largest hop or token");
    int32_t next[] = {65535, 65535, 65535};
    check(links.encode(next, 8192, 3) == 2 && next[0] == (65535 | (1 << 16)) &&
          next[1] == (next[0] | ord::follower) && next[2] == (65535 | ord::follower),
          "chained updates or cross-group link");
    int rejects = 0;
    for (int n : {-1, 0, 65537}) {
        try { ord::Links bad(n); }
        catch (const std::invalid_argument&) { ++rejects; }
    }
    for (int id : {-1, 65536}) {
        try { ord::Links bad(65536); bad.encode(&id, 0, 1); }
        catch (const std::out_of_range&) { ++rejects; }
    }
    for (int n : {0, 8193}) {
        try { ord::Links bad(65536); bad.encode(ids.data(), 0, n); }
        catch (const std::invalid_argument&) { ++rejects; }
    }
    try { links.encode(next, 0, 1); }
    catch (const std::invalid_argument&) { ++rejects; }
    check(rejects == 8, "packed prefill validation");
}

// Synthetic slice sizes, sorted unique token IDs within each expert, at
// most eight distinct experts per token. No measured route distribution.
struct Shape {
    int slots, members, count;
    enum Pattern { random, disjoint, identical } pattern;
    int rows() const { return members * count; }
};

void exercise(Worker& worker, Shape shape, bool timing, bool reverse) {
    auto& q = *worker.q;
    constexpr int width = ord::width;
    const int rows = shape.rows(), slots = shape.slots;
    const size_t src_elems = size_t(slots) * width, out_elems = size_t(rows) * width;
    const int repeats = timing ? 8 : 1;
    check(rows <= ord::max_rows && shape.count <= slots &&
          (shape.pattern != Shape::disjoint || rows <= slots), "shape");
    const q4_prefill_screen::AllocationPlan plan(q, {
        (src_elems + 256) * 2, (out_elems + 256) * 2, (out_elems + 256) * 4, (src_elems + 256) * 4,
        (size_t(rows) + 256) * 4, (size_t(rows) + 256) * 4}, {32});
    Buffer<uint16_t> x(q, src_elems), gathered(q, out_elems);
    Buffer<float> dm(q, out_elems), acc(q, src_elems), weight(q, rows);
    Buffer<int32_t> ids(q, rows);
    Pinned host(q, size_t(rows) * repeats);
    plan.confirm(6);

    uint32_t state = 0x98342acaU;
    auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    std::vector<int32_t> tok(rows), counts(slots, 0);
    for (int s = 0; s < shape.members; ++s) {
        std::vector<bool> used(slots, false);
        for (int i = 0; i < shape.count; ++i) {
            int r = s * shape.count + i;
            int t = shape.pattern == Shape::disjoint ? r : slots - 1 - i;
            if (shape.pattern == Shape::random) {
                t = int(next() % slots);
                while (used[t] || counts[t] >= 8) t = (t + 1) % slots;
            }
            check(!used[t] && ++counts[t] <= 8, "duplicate or fanout");
            used[t] = true;
            tok[r] = t;
        }
        std::sort(tok.begin() + s * shape.count, tok.begin() + (s + 1) * shape.count);
    }
    const int duplicates = rows - int(std::count_if(counts.begin(), counts.end(), [](int n) { return n > 0; }));
    auto number = [&]() { return (int(next() & 0x1ffff) - 65536) * 0x1p-16f; };
    std::vector<float> w(rows), partial(out_elems), expected(src_elems);
    std::vector<uint16_t> source(src_elems), ref(out_elems);
    for (auto& v : source) v = uint16_t(next());
    for (auto& v : partial) v = number();
    for (auto& v : w) v = number();
    for (int r = 0; r < rows; ++r)
        std::copy_n(source.data() + size_t(tok[r]) * width, width, ref.data() + size_t(r) * width);
    for (int pass = 0; pass < repeats; ++pass) {
        std::copy(w.begin(), w.end(), host.weights + pass * rows);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < width; ++j) {
                const size_t a = size_t(tok[r]) * width + j;
                expected[a] = std::fma(w[r], partial[size_t(r) * width + j], expected[a]);
            }
    }
    x.set(source);
    dm.set(partial);
    const int rounds = timing ? 6 : 1;
    for (int round = timing ? -1 : 0; round < rounds; ++round) {
        for (int step = 0; step < 3; ++step) {
            const int k = (step + std::max(0, round)) % 3;
            const int mode = reverse ? 2 - k : k;
            for (int i = 0; i < repeats; ++i)
                std::copy(tok.begin(), tok.end(), host.ids + i * rows);
            q.memset(acc.get(), 0, src_elems * sizeof(float));
            q.memset(gathered.get(), 0xff, out_elems * sizeof(uint16_t));
            worker.drain();
            int linked = 0;
            if (!timing) std::printf("prefill scatter begin %d %d\n", mode, rows);
            const auto begin = Clock::now();
            for (int i = 0; i < repeats; ++i) {
                auto* src = host.ids + i * rows;
                if (mode) {
                    // Deliberately charge a fresh table per group. The model shares it
                    // across a layer. Pinned inputs stay distinct until the final wait.
                    ord::Links links(slots);
                    linked += links.encode(src, 0, rows);
                }
                q.memcpy(ids.get(), src, rows * sizeof(int32_t));
                q.memcpy(weight.get(), host.weights + i * rows, rows * sizeof(float));
                if (mode)
                    ord::gather(x.get(), ids.get(), gathered.get(), rows, &q);
                else
                    prefill::gather_rows16(x.get(), ids.get(), gathered.get(), rows, width, &q);
                if (mode == 2) {
                    ord::scatter_group(dm.get(), ids.get(), weight.get(), acc.get(), rows, &q);
                } else {
                    for (int off = 0; off < rows; off += shape.count) {
                        if (mode == 1)
                            ord::scatter_slice(dm.get() + off * width, ids.get() + off, weight.get() + off,
                                               acc.get(), shape.count, &q);
                        else
                            prefill::moe_scatter_add(dm.get() + off * width, ids.get() + off, weight.get() + off,
                                                     acc.get(), shape.count, width, &q);
                    }
                }
            }
            worker.drain();
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            if (!timing) std::printf("prefill scatter end %d %d\n", mode, rows);
            check(linked == (mode ? repeats * duplicates : 0), "ordered duplicate count");
            check(gathered.read() == ref, "gather bits");
            const auto actual = acc.read();
            check(std::memcmp(actual.data(), expected.data(), src_elems * sizeof(float)) == 0, "ordered FMA bits");
            worker.drain();
            std::printf("scatter slots=%d slices=%d rows=%d duplicates=%d passes=%d round=%d mode=%d us=%.3f\n",
                        slots, shape.members, rows, duplicates, repeats, round, mode, us);
        }
    }
    check(x.read() == source && dm.read() == partial && weight.read() == w, "changed scatter input");
    const auto last = ids.read();
    for (int i = 0; i < rows; ++i)
        check(last[i] == host.ids[(repeats - 1) * rows + i], "changed ordered index");
    worker.drain();
}

void run(const std::string& action) {
    const bool timed = action == "scatter-first" || action == "scatter-second";
    check(timed || action == "scatter-trace" || action == "scatter-check", "scatter action");
    const bool reverse = action == "scatter-second";
    auto setting = [](const char* name, const char* value) {
        const char* p = std::getenv(name);
        check(p && !std::strcmp(p, value), name);
    };
    setting("UR_ENABLE_LAYERS", action == "scatter-trace" ?
            "UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION" : "UR_LAYER_PARAMETER_VALIDATION");
    setting("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu");
    setting("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1");
    setting("NEOReadDebugKeys", "1");
    setting("EnableDirectSubmission", "0");
    setting("STRATA_SYCL_PREFILL_SAME_QUEUE", "1");
    setting("STRATA_SYCL_VERIFY_NATIVE_CAPTURE", "0");
    setting("STRATA_COPY_ENGINE", "0");
    setting("STRATA_ESIMD_LV", "2");
    setting("SYCL_CACHE_PERSISTENT", "0");
    setting("ZES_ENABLE_SYSMAN", "0");
    Worker worker;
    check(worker.q && worker.q->is_in_order() &&
          worker.q->get_device() == dpct::get_in_order_queue().get_device() &&
          worker.q->get_device().has(sycl::aspect::usm_host_allocations), "scatter queue");
    host_checks();
    if (timed) {
        const auto clock = Clock::now();
        for (int i = 0; i < 10000; ++i) (void)Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - clock).count() / 10000;
        check(ns > 0 && ns < 1000, "scatter clock overhead");
        std::printf("scatter timer_ns=%.3f\n", ns);
        for (auto shape : {Shape{8192, 16, 512, Shape::random}, Shape{33184, 8, 1024, Shape::random},
                           Shape{40960, 6, 1280, Shape::random}})
            exercise(worker, shape, true, reverse);
    } else if (action == "scatter-trace") {
        exercise(worker, {67, 3, 19, Shape::identical}, false, false);
    } else {
        for (auto shape : {Shape{1, 1, 1, Shape::identical}, Shape{1, 8, 1, Shape::identical},
                           Shape{8192, 16, 512, Shape::disjoint}, Shape{65536, 8, 1024, Shape::identical},
                           Shape{33184, 7, 1169, Shape::random}})
            exercise(worker, shape, false, false);
    }
    worker.drain();
    std::printf("ordered prefill PASS %s\n", action.c_str());
}
}  // namespace prefill_scatter_test
