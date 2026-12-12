// Compare one and eight independent AVX2 checksum accumulators on the same pages.
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <numeric>
#include <sched.h>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static_assert(Clock::period::num * 1000000 < Clock::period::den);

template<int N>
[[gnu::noinline]] uint64_t scan(const uint64_t *p, size_t words) {
    __m256i acc[N]{};
    for (size_t i=0; i<words; i+=4*N)
        for (int j=0; j<N; ++j)
            acc[j] = _mm256_add_epi64(acc[j], _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(p+i+4*j)));
    for (int j=1; j<N; ++j) acc[0] = _mm256_add_epi64(acc[0], acc[j]);
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc[0]);
    return std::accumulate(lanes, lanes+4, uint64_t(0));
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) std::exit(2);
}

int main(int argc, char**) {
    pin(0);
    constexpr size_t words = (256ull<<20)/8;
    std::vector<uint64_t> data(words);
    uint64_t expected = 0;
    for (size_t i=0; i<words; ++i)
        expected += (data[i] = i*6364136223846793005ull+1442695040888963407ull);
    constexpr int counts[] = {1,2,3,4,5,6,12};
    for (int i=0; i<7; ++i) {
        const int threads = counts[argc==1 ? i : 6-i];
        std::barrier phase(threads);
        std::vector<uint64_t> sums(threads);
        int mode = 0;
        auto part = [&](int id) {
            const auto begin = words/32*id/threads*32;
            const auto end = words/32*(id+1)/threads*32;
            auto p = data.data()+begin;
            sums[id] = mode==1 ? scan<1>(p,end-begin) : scan<8>(p,end-begin);
        };
        std::vector<std::thread> workers;
        for (int i=1; i<threads; ++i) workers.emplace_back([&,i] {
            pin(i);
            for (;;) {
                phase.arrive_and_wait();
                if (!mode) break;
                part(i);
                phase.arrive_and_wait();
            }
        });
        auto pass = [&] {
            phase.arrive_and_wait();
            part(0);
            phase.arrive_and_wait();
            if (std::accumulate(sums.begin(),sums.end(),uint64_t(0))!=expected) std::exit(4);
        };
        for (int round=-1; round<5; ++round) for (int j=0; j<2; ++j) {
            mode = ((round+j+argc)&1) ? 1 : 8;
            if (round==-1) { pass(); continue; }
            auto start = Clock::now();
            int iterations = 0;
            double seconds;
            do {
                pass();
                ++iterations;
                seconds = std::chrono::duration<double>(Clock::now()-start).count();
            } while (seconds<0.3);
            std::printf("%d %d %d %d %.9f\n", threads, mode, round, iterations, seconds);
        }
        mode = 0;
        phase.arrive_and_wait();
        for (auto& worker:workers) worker.join();
    }
}
