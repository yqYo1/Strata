// Diagnostic only. One real layer per native format pair and synthetic FP16 inputs.
#include "short_cpu.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::prefill::short_cpu;
constexpr int experts = 72;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

float half(const uint8_t* p) {
    _Float16 h;
    std::memcpy(&h, p, sizeof(h));
    return float(h);
}

// Scalar unpack indexed by element, separate from the AVX2 block walk.
double coefficient(const uint8_t* base, int type, int index) {
    if (type == 8) {
        const auto* p = base + (index / 32) * 34;
        return float(_Float16(half(p) * int8_t(p[2 + index % 32])));
    }
    const auto* p = base + (index / 256) * (type == 12 ? 144 : 210);
    const int i = index % 256;
    if (type == 12) {
        const int g = i / 32;
        const int scale = g < 4 ? p[4 + g] % 64 : p[g] / 64 * 16 + p[8 + g] % 16;
        const int bias = g < 4 ? p[8 + g] % 64 : p[4 + g] / 64 * 16 + p[8 + g] / 16;
        const auto q = p[16 + 32 * (i / 64) + i % 32];
        return float(_Float16(half(p) * scale * ((g % 2) ? q / 16 : q % 16) - half(p + 2) * bias));
    }
    const auto lo = p[64 * (i / 128) + i % 64];
    const auto hi = p[128 + 32 * (i / 128) + i % 32];
    const int q = ((i % 128 < 64) ? lo % 16 : lo / 16) + 16 * ((hi >> (2 * (i / 32 % 4))) & 3);
    return float(_Float16(half(p + 208) * int8_t(p[192 + i / 16]) * (q - 32)));
}

std::vector<float> reference(const Job& job) {
    constexpr int plane = width * hidden;
    std::vector<double> w(3 * plane);
    const int bytes = (job.gate_type == 8 ? 34 * 8 : 144) * (plane / 256);
    for (int i = 0; i < 2 * plane; ++i) w[i] = coefficient(job.blob, job.gate_type, i);
    for (int i = 0; i < plane; ++i) w[2 * plane + i] = coefficient(job.blob + 2 * bytes, job.down_type, i);
    std::vector<float> y(limit * width);
    for (int t = 0; t < limit; ++t) {
        double x[width], h[hidden];
        for (int k = 0; k < width; ++k)
            x[k] = half(reinterpret_cast<const uint8_t*>(job.input + t * width + k));
        for (int r = 0; r < hidden; ++r) {
            double g = 0, u = 0;
            for (int k = 0; k < width; ++k) {
                g += w[width * r + k] * x[k];
                u += w[plane + width * r + k] * x[k];
            }
            h[r] = float(_Float16(std::clamp(g / (1 + std::exp(-g)) * u, -65504., 65504.)));
        }
        for (int r = 0; r < width; ++r) {
            double v = 0;
            for (int k = 0; k < hidden; ++k) v += w[2 * plane + hidden * r + k] * h[k];
            y[t * width + r] = float(v);
        }
    }
    return y;
}

struct Layer {
    int id, gt, dt, multiplicity;
    std::array<long long, 3> positions;
    std::vector<uint8_t> weights;
    std::array<Job, experts> jobs{};

    void load(std::ifstream& file, uint16_t* x, float* y) {
        const int gu = block_bytes(gt) * 4096, d = block_bytes(dt) * 4096;
        const int bytes = 2 * gu + d;
        weights.resize(size_t(bytes) * experts);
        for (int j = 0; j < experts; ++j)
            jobs[j] = {weights.data() + size_t(j) * bytes, x + j * width * limit, y + j * width * limit,
                       1, gt, dt};
        for (int k = 0; k < 3; ++k) {
            file.seekg(positions[k]);
            for (int j = 0; j < experts; ++j) {
                auto* dest = weights.data() + size_t(j) * bytes + k * gu;
                file.read(reinterpret_cast<char*>(dest), k == 2 ? d : gu);
                require(bool(file), "trunk read");
            }
        }
    }

    void check(Team& team) {
        auto& job = jobs[0];
        const auto y = reference(job);
        double worst = 0, peak = 0;
        for (int n = 1; n <= limit; ++n) {
            job.rows = n;
            std::fill_n(job.output, width * limit, -12345678.0f);
            team.start(&job, 1);
            team.wait();
            for (int t = 0; t < n; ++t) {
                double err = 0, ref = 0, maxerr = 0, maxref = 0;
                for (int k = t * width; k < (t + 1) * width; ++k) {
                    require(std::isfinite(job.output[k]) && std::isfinite(y[k]), "non-finite");
                    double delta = double(job.output[k]) - y[k];
                    err += delta * delta;
                    ref += double(y[k]) * y[k];
                    maxerr = std::max(maxerr, std::abs(delta));
                    maxref = std::max(maxref, std::abs(double(y[k])));
                }
                require(ref > 0, "empty oracle");
                worst = std::max(worst, std::sqrt(err / ref));
                peak = std::max(peak, maxerr / maxref);
            }
            for (int k = n * width; k < limit * width; ++k) require(job.output[k] == -12345678.f, "tail");
        }
        std::printf("check layer=%d l2=%.8g peak=%.8g\n", id, worst, peak);
        require(worst <= 0.002 && peak <= 0.006, "numerics");
    }

    double elapsed(Team& team, int n) {
        for (auto& job : jobs) job.rows = n;
        const auto start = Clock::now();
        team.start(jobs.data(), experts);
        team.wait();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        for (const auto& job : jobs)
            for (int i = 0; i < n * width; ++i) require(std::isfinite(job.output[i]), "nonfinite result");
        return ms;
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::ifstream file(argv[1], std::ios::binary);
    require(bool(file), "open trunk");
    const int reverse = std::stoi(argv[2]);
    const int cores[] = {1, 2, 3, 4, 5};
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    require(sched_setaffinity(0, sizeof(mask), &mask) == 0, "caller affinity");
    Team team(5, cores);
    std::array<Layer, 5> layers{{
        {0, 8, 14, 5, {1342147840LL, 1630579968LL, 1120832768LL}, {}},
        {4, 8, 12, 5, {4656390656LL, 4944822784LL, 4504281600LL}, {}},
        {10, 12, 12, 27, {9354222848LL, 9508437248LL, 9202113792LL}, {}},
        {31, 12, 14, 2, {19981631744LL, 20135846144LL, 19760316672LL}, {}},
        {39, 8, 8, 1, {24205929216LL, 24494361344LL, 23919602432LL}, {}},
    }};
    std::vector<uint16_t> x(experts * limit * width);
    std::vector<float> y(experts * limit * width);
    uint32_t seed = 0x434343;
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        _Float16 a = (int(seed >> 16) - 32768) / 32768.f;
        std::memcpy(&v, &a, sizeof(a));
    }
    int64_t total = 0;
    for (auto& layer : layers) {
        layer.load(file, x.data(), y.data());
        layer.check(team);
        total += int64_t(layer.weights.size()) * layer.multiplicity;
    }
    Job invalid = layers[0].jobs[0];
    for (int value : {0, 17}) {
        invalid.rows = value;
        try { team.start(&invalid, 1); return 3; } catch (const std::invalid_argument&) {}
    }
    auto start = Clock::now();
    for (int i = 0; i < 10000; ++i) (void) Clock::now();
    const double tick = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10000;
    std::printf("bytes=%lld floor_ms=%.4f tick_ns=%.2f\n", (long long)total, total / 7877000., tick);
    require(tick < 1000 && Clock::is_steady, "timer");
    int shape[] = {1, 2, 4, 8, 16};
    for (int round = -1; round < 6; ++round) {
        for (int j = 0; j < 5; ++j) {
            const int n = shape[(5 + round + (reverse ? 4 - j : j)) % 5];
            double ms = 0;
            for (int k = 0; k < 5; ++k) {
                auto& l = layers[reverse ? 4 - k : k];
                const double part = l.elapsed(team, n);
                if (round >= 0) require(part >= 3., "short timing");
                ms += part * l.multiplicity;
            }
            if (round >= 0) std::printf("sample %d %d %.4f\n", round, n, ms);
        }
    }
}
