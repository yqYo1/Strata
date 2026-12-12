// Single-token, full-vocabulary MTP greedy pick with the same top probability.
#include <sycl/sycl.hpp>
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    const bool check = argc == 2 && std::strcmp(argv[1], "check") == 0;
    constexpr int N = 248320;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos
        || argmax_rows_wanted() || !multi_block_head_ops()) return 2;
    auto logits = sycl::malloc_device<float>(N, q);
    auto id = sycl::malloc_device<int>(1, q);
    auto prob = sycl::malloc_device<float>(1, q);
    auto pick = sycl::malloc_device(argmax_rows_scratch_bytes(1), q);
    auto top = sycl::malloc_device(row_top_prob_scratch_bytes(1), q);
    if (!logits || !id || !prob || !pick || !top) return 3;
    q.memset(pick, 0, argmax_rows_scratch_bytes(1));
    q.memset(top, 0, row_top_prob_scratch_bytes(1));
    SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    auto launch = [&](bool split) {
        if (split) argmax_rows(logits, 1, N, pick, id, &q);
        else sample_tokens(logits, 1, N, nullptr, 0, sp, id, &q);
        row_top_prob_split(logits, 1, N, id, prob, top, &q);
    };
    std::mt19937 rng(13);
    std::vector<float> data(N);
    for (int trial = 0; trial < 12; ++trial) {
        for (float& v : data) v = float(int(rng()%4096)-2048)/256.f;
        const int expected = trial == 0 ? 0 : trial == 1 ? N-1 : int(rng()%(N-1024));
        data[expected] = 19.f;
        if (trial >= 2 && trial%2 == 0) data[expected+1023] = 19.f;
        if (trial == 3) data[N-1] = NAN;
        q.memcpy(logits, data.data(), N*sizeof(float)).wait_and_throw();
        float ref = 0.f;
        for (int i = 0; i < 3; ++i) {
            launch(i != 0);
            int actual;
            float confidence;
            q.memcpy(&actual,id,sizeof(int));
            q.memcpy(&confidence,prob,sizeof(float)).wait_and_throw();
            if (!i) ref = confidence;
            if (actual != expected || std::memcmp(&confidence,&ref,sizeof(float)) ||
                (trial != 3 && !(confidence > 0.f && confidence <= 1.f))) return 4;
        }
    }
    std::puts("12 exact picks and identical probability bits");
    if (!check) {
        for (int r = 0; r < 12; ++r) {
            for (int j = 0; j < 2; ++j) {
                const int split = (j+r)%2;
                const auto start = Clock::now();
                for (int k = 0; k < 1024; ++k) launch(split);
                q.wait_and_throw();
                const auto ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if (ms < 5.) return 5;
                std::printf("%d %d %.6f\n",r,split,ms);
            }
        }
    }
    sycl::free(top,q);
    sycl::free(pick,q);
    sycl::free(prob,q);
    sycl::free(id,q);
    sycl::free(logits,q);
}
