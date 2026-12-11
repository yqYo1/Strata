// Appended to the four generated production variants by qwen4_prompt_screen.py.
#include <chrono>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

int main(int argc, char** argv) {
    const bool check = argc == 2 && std::string(argv[1]) == "check";
    auto& queue = dpct::get_in_order_queue();
    const auto shapes = k::qsa_real_shapes();
    const int queries = check ? 16 : 2048;
    const int cells = 32768;
    const int cap = k::qsa_selection_width(cells, shapes);
    const int rows = cells * shapes.n_head_kv;
    std::mt19937 rng(771);
    std::vector<void*> allocations;
    auto upload = [&]<typename T>(const std::vector<T>& data) {
        auto* ptr = sycl::malloc_device<T>(data.size(), queue);
        if (!ptr) throw std::bad_alloc();
        allocations.push_back(ptr);
        queue.memcpy(ptr, data.data(), data.size() * sizeof(T)).wait_and_throw();
        return ptr;
    };
    std::vector<float> q(queries * shapes.n_head * shapes.head_dim);
    for (auto& value : q) value = (int(rng() % 2049) - 1024) / 2048.f;
    auto* query = upload(q);
    std::vector<float> expected(q.size()), actual(q.size());
    auto* out = upload(actual);
    std::vector<int> pages(cells / 4);
    for (int i = 0; i < cells / 4; ++i) pages[i] = (i * 509) % (cells / 4);
    k::QsaAttnPools pools{};
    pools.nvfp4 = true;
    pools.page_table = upload(pages);
    auto codes = [&] {
        std::vector<int8_t> data(rows * 128);
        for (auto& value : data) value = int8_t(rng());
        return upload(data);
    };
    auto scales = [&] {
        std::vector<uint16_t> data(rows * 8);
        for (auto& value : data) value = check ? rng() : 0x1010 + (rng() & 0x1f1f);
        return upload(data);
    };
    pools.k_q = codes();
    pools.v_q = codes();
    pools.k_scale = scales();
    pools.v_scale = scales();
    const auto kernels = {k::reference::qsa_prompt_attn_esimd, k::parallel_max::qsa_prompt_attn_esimd,
                          k::integer_pv::qsa_prompt_attn_esimd, k::combined::qsa_prompt_attn_esimd};
    std::vector<int> ids(queries * cap), steps(queries * k::kStepCount);
    for (int width : {2048, 2051}) {
        for (int i = 0; i < queries; ++i) {
            steps[i * k::kStepCount + k::kStepWidth] = width;
            for (int j = 0; j < cap; ++j)
                ids[i * cap + j] = ((i / 4 + j / 4 * 13) % (cells / 4)) * 4 + j % 4;
        }
        auto* selected = upload(ids);
        auto* counts = upload(steps);
        auto run = [&](int arm) {
            const auto start = std::chrono::steady_clock::now();
            if (!kernels.begin()[arm](query, pools, selected, counts, cap, shapes, out, queries, &queue))
                throw std::runtime_error("ESIMD dispatch failed");
            queue.wait_and_throw();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        for (int arm = 0; arm < 4; ++arm) {
            queue.memset(out, 0xff, actual.size() * sizeof(float)).wait_and_throw();
            run(arm);
            queue.memcpy(actual.data(), out, actual.size() * sizeof(float)).wait_and_throw();
            for (float x : actual) if (!std::isfinite(x)) throw std::runtime_error("nonfinite output");
            if (arm == 0) expected = actual;
            if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
                throw std::runtime_error("attention output differs");
        }
        std::printf("exact width=%d queries=%d\n", width, queries);
        if (check) continue;
        for (int round = 0; round < 12; ++round) {
            for (int slot = 0; slot < 4; ++slot) {
                const int arm = ((round & 1 ? 3 - slot : slot) + round / 2) % 4;
                std::printf("%d %d %d %.6f\n", width, round, arm, run(arm));
            }
        }
    }
    for (void* ptr : allocations) sycl::free(ptr, queue);
}
