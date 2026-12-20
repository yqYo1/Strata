#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace row_engine {
// The private serial verifier can invoke the layer callback on a worker.
// Identify the request's counter by address, without changing the upstream
// driver ABI or passing a pointer to the mutable history to the worker.
class DecodePairScore {
    inline static std::atomic<const void*> selected{nullptr};
    const void* counter;
    bool enabled=false;
public:
    explicit DecodePairScore(const void* owner):counter(owner) {}
    DecodePairScore(const DecodePairScore&)=delete;
    DecodePairScore& operator=(const DecodePairScore&)=delete;
    ~DecodePairScore() { set(false); }

    void set(bool next) {
        if(next==enabled) return;
        const void* expected=enabled ? counter : nullptr;
        if(!selected.compare_exchange_strong(expected,next ? counter : nullptr)) std::abort();
        enabled=next;
    }
    static bool active(const void* owner) {
        return selected.load()==owner;
    }
};

// Count the first, third, ... reference to each expert within one layer.
// Increment individually to preserve the rounding of the existing counter.
inline void decode_score_pairs(float* scores,const int32_t* ids,int64_t count) {
    uint64_t odd[4]{};
    for(int64_t i=0;i<count;++i) {
        const auto e=static_cast<uint32_t>(ids[i]);
        if(e>=256) continue;
        auto& word=odd[e/64];
        const auto bit=uint64_t{1}<<(e%64);
        word^=bit;
        if(word&bit) scores[e]+=1.f;
    }
}
}
