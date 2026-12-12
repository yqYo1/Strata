// Full-vocabulary Qwen4 MTP projection. Host initialization is outside timing.
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    const bool check = argc == 2 && std::strcmp(argv[1], "check") == 0;
    constexpr int KBlocks = 64, N = 248320, Bytes = N * KBlocks * 34;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    if (name.find("B570") == std::string::npos) return 2;
    auto w = sycl::malloc_device<uint8_t>(Bytes, q);
    auto x = sycl::malloc_device<Q81Block>(KBlocks, q);
    auto y = sycl::malloc_device<float>(N, q);
    if (!w || !x || !y) return 3;
    std::mt19937 rng(6327);
    std::vector<uint8_t> data(Bytes);
    for (int b = 0; b < Bytes; b += 544) {
        for (int j = 0; j < 16; ++j) {
            const sycl::half scale = float(1 + rng() % 1024) / 65536.f;
            std::memcpy(data.data() + b + 2*j, &scale, 2);
        }
        for (int j = 32; j < 544; j += 4) {
            const uint32_t bits = rng();
            std::memcpy(data.data() + b + j, &bits, 4);
        }
    }
    q.memcpy(w, data.data(), Bytes).wait_and_throw();
    const auto launch = std::array{wg8::mtp_q8_soa_launch<KBlocks>, wg4::mtp_q8_soa_launch<KBlocks>,
                                   wg2::mtp_q8_soa_launch<KBlocks>, wg1::mtp_q8_soa_launch<KBlocks>};
    std::vector<float> ref(N), got(N);
    for (int trial = 0; trial < 3; ++trial) {
        Q81Block act[KBlocks]{};
        for (auto& a : act) {
            a.ds[0] = sycl::half(float(1 + rng() % 512) / 8192.f);
            for (auto& v : a.qs) v = int(rng() % 255) - 127;
        }
        q.memcpy(x, act, sizeof(act)).wait_and_throw();
        for (int i = 0; i < 4; ++i) {
            q.memset(y, 255, N * sizeof(float));
            launch[i](w, x, y, N, &q);
            q.memcpy(got.data(), y, N * sizeof(float)).wait_and_throw();
            for (float v : got) if (!std::isfinite(v)) return 4;
            if (i == 0) ref = got;
            if (std::memcmp(ref.data(), got.data(), N * sizeof(float))) return 5;
        }
    }
    std::puts("3 x 248320 finite and bitwise equal");
    if (!check) {
        for (int round = 0; round < 12; ++round) {
            for (int j = 0; j < 4; ++j) {
                const int i = (round + j) % 4;
                const auto begin = Clock::now();
                for (int k = 0; k < 16; ++k) launch[i](w, x, y, N, &q);
                q.wait_and_throw();
                const double ms = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                if (ms < 10.0) return 6;
                std::printf("%d %d %.6f\n", round, 8 >> i, ms);
            }
        }
    }
    sycl::free(y,q);
    sycl::free(x,q);
    sycl::free(w,q);
}
