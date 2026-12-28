// Bound to the checked_attention fixture by value_compare.py.
#include <chrono>
#include <cstring>
#include <ctime>

namespace row_pp::value_check {
using namespace checked_attention;

static uint64_t cpu_ns() {
    timespec t{};
    need(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) == 0, "process clock");
    return uint64_t(t.tv_sec) * 1000000000 + uint64_t(t.tv_nsec);
}

static void compare(sycl::queue &q, int mode, int turn) {
    constexpr int np = 8192, nr = np * 8;
    const int batch = mode == 2 ? 37 : 2048;
    const size_t words = size_t(batch) * heads * hd;
    std::vector<int32_t> pages_map(np), ids(batch * cap, -1), sizes(batch * kStepCount);
    std::vector<uint8_t> ks(nr * 16), vs(nr * 16);
    std::vector<int8_t> k(nr * 128), v(nr * 128);
    std::vector<float> query(words), init(words + 2 * guard, -98765.f), ref(init.size()), out(init.size());
    std::fill(init.begin() + guard, init.end() - guard, NAN);
    uint32_t state = 0xed17ca31u;
    auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (int i = 0; i < np; ++i)
        pages_map[i] = int((i * 3571 + 4237) % np);
    for (size_t j = 0; j < k.size(); ++j) {
        k[j] = int8_t(next() & 255);
        v[j] = int8_t(next() & 255);
    }
    for (size_t j = 0; j < ks.size(); ++j) {
        ks[j] = uint8_t(14 + next() % 28);
        vs[j] = uint8_t(4 + next() % 60);
        if (mode == 2 && (j % 16 == 3 || j % 53 == 0))
            vs[j] = 0;
    }
    for (auto &x : query)
        x = float(int(next() % 127) - 63) / 64.f;
    for (int i = 0; i < batch; ++i) {
        int count = mode == 0 ? i + 1 : (mode == 1 ? 2048 + i % 4 : lengths[i % lengths.size()]);
        sizes[i * kStepCount + kStepWidth] = count;
        for (int j = 0; j < count; ++j) {
            int cell = j;
            if (mode == 1)
                cell = j < 2048 ? ((j / 4) * 15 + (i % 13)) * 4 + j % 4 : 32764 + j % 4;
            if (mode == 2)
                cell = i % 3 == 0 ? 41 : ((j * 17 + i * 23) % (4 * np));
            need(cell >= 0 && cell < 4 * np, "source");
            ids[i * cap + j] = cell;
        }
    }
    Buffer<int32_t> dt(q, pages_map), di(q, ids), ds(q, sizes);
    Buffer<int8_t> dk(q, k), dv(q, v);
    Buffer<uint8_t> dks(q, ks), dvs(q, vs);
    Buffer<float> dq(q, query), result(q, init);
    const auto shape = qsa_real_shapes();
    QsaAttnPools pools{};
    pools.nvfp4 = true;
    pools.k_q = dk.ptr;
    pools.v_q = dv.ptr;
    pools.k_scale = reinterpret_cast<const uint16_t *>(dks.ptr);
    pools.v_scale = reinterpret_cast<const uint16_t *>(dvs.ptr);
    pools.page_table = dt.ptr;
    Wide wk(q, dk, k.size()), wv(q, dv, v.size());
    auto run = [&](int arm) {
        pools.k_q = wk.use(arm & 1);
        pools.v_q = wv.use(arm & 2);
        need(qsa_prompt_attn_esimd(dq.ptr, pools, di.ptr, ds.ptr, cap, shape, result.ptr + guard, batch, &q,
                                   5 + 32 * arm),
             "paired PV dispatch");
    };
    auto sample = [&](int arm, int repeat, int index) {
        q.memcpy(result.ptr, init.data(), init.size() * sizeof(float)).wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        const auto c0 = cpu_ns();
        for (int j = 0; j < repeat; ++j)
            run(arm);
        q.wait_and_throw();
        const auto c1 = cpu_ns();
        const auto t1 = std::chrono::steady_clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        q.memcpy(out.data(), result.ptr, out.size() * sizeof(float)).wait_and_throw();
        size_t nonzero = 0;
        for (size_t j = 0; j < out.size(); ++j) {
            if (j < guard || j >= guard + words)
                need(out[j] == init[j], "guard");
            else {
                need(std::isfinite(out[j]), "finite");
                nonzero += out[j] != 0.f;
            }
        }
        need(nonzero > words / 2, "degenerate");
        if (turn < 0) {
            if (arm & 1)
                wk.proof(k);
            if (arm & 2)
                wv.proof(v);
        }
        if (index == -4)
            ref = out;
        else if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) != 0) {
            size_t first = out.size(), count = 0;
            float worst = 0;
            for (size_t j = 0; j < out.size(); ++j)
                if (std::memcmp(&ref[j], &out[j], sizeof(float))) {
                    ++count;
                    first = std::min(first, j);
                    worst = std::max(worst, std::abs(ref[j] - out[j]));
                }
            std::fprintf(
                stderr, "PV mismatch mode=%d sample=%d index=%zu changed=%zu ref=%a out=%a max=%a\n", mode,
                index, first - guard, count, double(ref[first]), double(out[first]), double(worst));
            throw std::runtime_error("paired PV values");
        }
        std::printf("PV %d %d %d %d %zu %zu %lld %llu\n", mode, index, arm, repeat, words, nonzero,
                    (long long)ns, (unsigned long long)(c1 - c0));
        std::fflush(stdout);
    };
    for (int arm = 0; arm < 4; ++arm)
        sample(arm, 1, arm - 4);
    if (turn < 0)
        return;
    constexpr int order[] = {0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 0, 2, 1};
    for (int i = 0; i < 16; ++i)
        sample(turn ? order[15 - i] : order[i], 3, i);
}
} // namespace row_pp::value_check

int main(int argc, char **argv) try {
    using namespace row_pp::value_check;
    need(argc == 2, "mode");
    const std::string name(argv[1]);
    const int turn = name == "check" ? -1 : name == "a" ? 0 : name == "b" ? 1 : 2;
    need(turn < 2, "choice");
    if (turn < 0)
        for (unsigned mode : {5u, 37u, 69u, 101u}) {
            test(false, mode);
            test(true, mode);
        }
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (auto &e : errors)
                std::rethrow_exception(e);
        },
        sycl::property::queue::in_order{});
    need(q.is_in_order() && q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
             q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos &&
             q.get_device().get_info<sycl::info::device::local_mem_size>() >= 16384,
         "B570 queue");
    if (turn >= 0) {
        long long maximum = 0;
        for (int r = 0; r < 101; ++r) {
            const auto a = std::chrono::steady_clock::now();
            const auto c0 = cpu_ns();
            const auto c1 = cpu_ns();
            const auto b = std::chrono::steady_clock::now();
            need(c1 >= c0, "CPU clock");
            maximum = std::max(
                maximum, (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
        }
        std::printf("PV overhead %lld\n", maximum);
    }
    if (turn < 0)
        compare(q, 2, -1);
    compare(q, turn == 1 ? 1 : 0, turn);
    compare(q, turn == 1 ? 0 : 1, turn);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "PV error: %s\n", e.what());
    return 1;
}
