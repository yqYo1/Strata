// Cold-stream decode projections, exact input and output parity first.
// No forward-pass throughput or bus-bandwidth estimate from these clocks.
#include "resident_fixture.hpp"

namespace {
struct Projection : Fixture {
    using Fixture::Fixture;

    void time(int t, bool down, int arm, int order) {
        auto &q = d.q;
        constexpr int cycles = 8;
        auto batch = [&] {
            for (int i = 0; i < plans; ++i)
                d.dispatch(i, t, layer, down, arm);
        };
        batch();
        // Poison the output after warm-up, keeping the quantized inputs
        // for both projections live. Recheck both red zones and holes.
        if (down) {
            q.memset(d.y, 255, plans * stride * words * sizeof(float));
        } else {
            auto hit = d.mem.hit;
            q.parallel_for(sycl::range<1>(plans * capacity * 1024), [=](sycl::id<1> idx) {
                int j = idx[0] / 1024, k = idx[0] % 1024;
                float v = sycl::bit_cast<float>(0xffffffffu);
                (k < 512 ? hit[j].gate : hit[j].up)[k % 512] = v;
            });
        }
        q.wait_and_throw();
        double u = cpu();
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < cycles; ++j)
            batch();
        q.wait_and_throw();
        auto end = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(end - start).count();
        u = cpu() - u;
        if (down) {
            q.memcpy(result.data(), d.y, result.size() * sizeof(float)).wait_and_throw();
            require(!std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)),
                    "timed Down");
        } else
            check_hidden();
        std::printf("time %d %d %d %d %d %d %.3f %.3f\n", layer, t, int(down), order, arm, cycles * plans,
                    us, u);
    }

    void trial(int t, int shape) {
        load_jobs(t, shape);
        for (auto a : arms)
            if (eligible(a, t))
                parity(t, a);
        std::printf("exact %d %d %d\n", layer, t, shape);
        if (t == 1 || shape == 1)
            return;
        int n = t == 3 ? 4 : 2;
        for (int round = 0; round < 2 * n; ++round) {
            int row = round < n ? round : 2 * n - 1 - round;
            for (int part = 0; part < 2; part++) {
                bool down = (part ^ (round & 1)) != 0;
                for (int col = 0; col < n; ++col) {
                    int k = (row + (round < n ? col : n - 1 - col)) % n;
                    time(t, down, t > 3 ? k * 2 : k, round * n + col);
                }
            }
        }
        std::fflush(stdout);
    }
};

} // namespace

int main(int argc, char **argv) try {
    require(argc == 2, "model root");
    Device d;
    for (int layer : {0, 5}) {
        Projection f(argv[1], layer, d);
        for (int t = 1; t <= 8; ++t) {
            f.trial(t, 1);
            f.trial(t, 0);
            if (t > 1)
                f.trial(t, 2);
        }
    }
    int extra;
    require(std::scanf("%d", &extra) == EOF && std::feof(stdin), "trailing rows");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "projection test failed: %s\n", e.what());
    return 1;
}
