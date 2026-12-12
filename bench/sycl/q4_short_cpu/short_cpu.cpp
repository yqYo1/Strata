// AVX2, F16C and FMA. CPU counterpart of the Qwen4 ordinary prefill FP16 products.
#include "short_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <pthread.h>
#include <sched.h>
#include <system_error>
#include <vector>

namespace strata::prefill::short_cpu {
namespace {
constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

inline float half_scale(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    return _cvtsh_ss(h);
}
inline __m128i bytes8(const uint8_t* p) {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
}
inline float sum8(__m256 x) {
    auto y = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    auto z = _mm_add_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_add_ss(z, _mm_shuffle_ps(z, z, 0x55)));
}

// Stream one packed weight row across up to eight tokens. Round the weight
// before multiplication, as in the FP16 dequant + FP32 GEMM device path.
template<int Rows, int K>
struct Dot {
    const float* x;
    static constexpr int chains = Rows <= 3 ? 2 : 1;
    __m256 acc[chains][Rows]{};

    inline void add(int i, __m256 w) {
        const auto h = _mm256_cvtph_ps(_mm256_cvtps_ph(w, rn));
        const int part = (i / 8) % chains;
        for (int t = 0; t < Rows; ++t)
            acc[part][t] = _mm256_fmadd_ps(h, _mm256_load_ps(x + K * t + i), acc[part][t]);
    }

    inline void q4(int offset, const uint8_t* p) {
        const float d = half_scale(p), m = half_scale(p + 2);
        const auto* s = p + 4;
        for (int group = 0; group < 8; ++group) {
            const int scale = group < 4 ? s[group] & 63 :
                (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
            const int minimum = group < 4 ? s[group + 4] & 63 :
                (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
            const __m256 a = _mm256_set1_ps(d * scale), b = _mm256_set1_ps(m * minimum);
            const uint8_t* codes = p + 16 + 32 * (group / 2);
            for (int lane = 0; lane < 32; lane += 8) {
                auto u = bytes8(codes + lane);
                if (group & 1) u = _mm_srli_epi16(u, 4);
                auto q8 = _mm256_cvtepu8_epi32(_mm_and_si128(u, _mm_set1_epi8(15)));
                add(offset + group * 32 + lane, _mm256_fmsub_ps(a, _mm256_cvtepi32_ps(q8), b));
            }
        }
    }

    inline void q6(int offset, const uint8_t* p) {
        const float d = half_scale(p + 208);
        const auto* scales = reinterpret_cast<const int8_t*>(p + 192);
        for (int group = 0; group < 8; ++group) {
            const auto* low = p + 64 * (group / 4) + 32 * (group % 2);
            const auto* high = p + 128 + 32 * (group / 4);
            for (int lane = 0; lane < 32; lane += 8) {
                auto lo = bytes8(low + lane);
                if (group & 2) lo = _mm_srli_epi16(lo, 4);
                auto hi = _mm_srl_epi16(bytes8(high + lane), _mm_cvtsi32_si128(2 * (group % 4)));
                hi = _mm_slli_epi16(hi, 4);
                auto code = _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi8(15)),
                                         _mm_and_si128(hi, _mm_set1_epi8(48)));
                auto q = _mm256_cvtepi8_epi32(_mm_sub_epi8(code, _mm_set1_epi8(32)));
                auto scale = _mm256_set1_ps(d * scales[group * 2 + lane / 16]);
                add(offset + group * 32 + lane, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(q)));
            }
        }
    }

    inline void q8(int offset, const uint8_t* p) {
        const auto d = _mm256_set1_ps(half_scale(p));
        for (int i = 0; i < 32; i += 8) {
            auto q = _mm256_cvtepi8_epi32(bytes8(p + 2 + i));
            add(offset + i, _mm256_mul_ps(_mm256_cvtepi32_ps(q), d));
        }
    }

    template<int Type>
    void run(const uint8_t* row, float* y, int stride) {
        if constexpr (Type == 8) {
            for (int i = 0; i < K / 32; ++i) q8(i * 32, row + i * 34);
        } else {
            for (int i = 0; i < K / 256; ++i) {
                if constexpr (Type == 12) q4(i * 256, row + i * 144);
                else q6(i * 256, row + i * 210);
            }
        }
        for (int t = 0; t < Rows; ++t) {
            if constexpr (chains == 2) acc[0][t] = _mm256_add_ps(acc[0][t], acc[1][t]);
            y[t * stride] = sum8(acc[0][t]);
        }
    }
};

template<int Rows, int Type>
void project(const uint8_t* w, const float* x, float* h) {
    constexpr int row = width / 256 * block_bytes(Type);
    const auto* up = w + row * hidden;
    for (int k = 0; k < hidden; ++k) {
        float g[Rows], u[Rows];
        Dot<Rows, width>{x}.template run<Type>(w + k * row, g, 1);
        Dot<Rows, width>{x}.template run<Type>(up + k * row, u, 1);
        for (int t = 0; t < Rows; ++t) {
            const float v = g[t] / (1.0f + std::exp(-g[t])) * u[t];
            h[t * hidden + k] = _cvtsh_ss(_cvtss_sh(std::clamp(v, -65504.f, 65504.f), rn));
        }
    }
}

template<int Rows, int Type>
void down(const uint8_t* w, const float* h, float* y) {
    constexpr int row = hidden / 256 * block_bytes(Type);
    for (int k = 0; k < width; ++k)
        Dot<Rows, hidden>{h}.template run<Type>(w + k * row, y + k, width);
}

template<int Rows>
void product(const Job& job, int first) {
    alignas(64) float x[Rows * width], h[Rows * hidden];
    for (int i = 0; i < Rows * width; i += 8) {
        auto in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job.input + first * width + i));
        _mm256_store_ps(x + i, _mm256_cvtph_ps(in));
    }
    if (job.gate_type == 12) project<Rows, 12>(job.blob, x, h);
    else project<Rows, 8>(job.blob, x, h);
    auto* y = job.output + first * width;
    auto* w = job.blob + 2 * hidden * (width / 256) * block_bytes(job.gate_type);
    switch (job.down_type) {
        case 12: down<Rows, 12>(w, h, y); break;
        case 14: down<Rows, 14>(w, h, y); break;
        case 8: down<Rows, 8>(w, h, y); break;
    }
}

void expert(const Job& job) {
    for (int first = 0; first < job.rows; first += 8) {
        switch (std::min(8, job.rows - first)) {
            case 1: product<1>(job, first); break;
            case 2: product<2>(job, first); break;
            case 3: product<3>(job, first); break;
            case 4: product<4>(job, first); break;
            case 5: product<5>(job, first); break;
            case 6: product<6>(job, first); break;
            case 7: product<7>(job, first); break;
            case 8: product<8>(job, first); break;
        }
    }
}
} // namespace

struct Team::State {
    std::mutex mutex;
    std::condition_variable ready, finished;
    std::vector<std::thread> workers;
    const Job* jobs = nullptr;
    int count = 0, active = 0;
    unsigned epoch = 0;
    bool stop = false;
    std::atomic<int> next{0};

    void drain() {
        for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) expert(jobs[i]);
    }

    void work() {
        unsigned seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stop || seen != epoch; });
            if (stop) return;
            seen = epoch;
            lock.unlock();
            drain();
            lock.lock();
            if (--active == 0) finished.notify_one();
        }
    }

    ~State() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& worker : workers) worker.join();
    }
};

Team::Team(int workers, const int* cores) : state_(std::make_unique<State>()) {
    if (!cores || workers <= 0 || workers > 5) throw std::invalid_argument("short prefill worker count");
    auto& s = *state_;
    s.workers.reserve(workers);
    for (int i = 0; i < workers; ++i) {
        if (cores[i] < 0 || cores[i] >= CPU_SETSIZE) throw std::invalid_argument("short prefill core");
        s.workers.emplace_back([&s] { s.work(); });
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cores[i], &mask);
        int rc = pthread_setaffinity_np(s.workers.back().native_handle(), sizeof(mask), &mask);
        if (rc) throw std::system_error(rc, std::generic_category(), "short prefill affinity");
    }
}
Team::~Team() { wait(); }

void Team::start(const Job* jobs, int count) {
    auto& s = *state_;
    if (!jobs || count < 1 || count > 256) throw std::invalid_argument("short prefill job count");
    for (int i = 0; i < count; ++i) {
        const Job& j = jobs[i];
        if (!j.blob || !j.input || !j.output || j.rows < 1 || j.rows > limit || !supported(j.gate_type, j.down_type))
            throw std::invalid_argument("short prefill layout");
    }
    {
        std::lock_guard lock(s.mutex);
        if (s.active) throw std::logic_error("short prefill jobs still active");
        s.jobs = jobs;
        s.count = count;
        s.next.store(0, std::memory_order_relaxed);
        s.active = int(s.workers.size());
        ++s.epoch;
    }
    s.ready.notify_all();
}

void Team::wait() {
    std::unique_lock lock(state_->mutex);
    if (!state_->active) return;
    // Once device work is submitted, the host may help finish this layer.
    lock.unlock();
    state_->drain();
    lock.lock();
    state_->finished.wait(lock, [&] { return !state_->active; });
}
} // namespace strata::prefill::short_cpu
