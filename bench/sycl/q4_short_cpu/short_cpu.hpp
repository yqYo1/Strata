// Qwen4 ordinary prefill only. Jobs own disjoint contiguous rows until wait().
#pragma once

#include <cstdint>
#include <memory>

namespace strata::prefill::short_cpu {
struct Job {
    const uint8_t* blob;
    const uint16_t* input;
    float* output;
    int rows;
    int gate_type;
    int down_type;
};

constexpr int width = 2048, hidden = 512, limit = 16;

constexpr int block_bytes(int type) {
    return type == 12 ? 144 : type == 14 ? 210 : type == 8 ? 8 * 34 : 0;
}

constexpr bool supported(int gate, int down) {
    return (gate == 12 || gate == 8) && (down == 12 || down == 14 || down == 8);
}

// Fixed geometry, no tail scales or input rotation. Do not borrow decode workers.
class Team {
public:
    Team(int workers, const int* cores);
    ~Team();
    Team(const Team&) = delete;
    Team& operator=(const Team&) = delete;
    void start(const Job* jobs, int count);
    void wait();
private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strata::prefill::short_cpu
