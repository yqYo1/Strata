#include "spans.hpp"
#include <cstdio>
#include <fstream>
#include <random>

using row_prefill_trial::PrefillSpans;
using Mask = std::array<bool,256>;

struct Batch {
    const std::uint8_t* records[256]{};
    int misses[256]{};
    int count = 0;
};

static void require(bool ok) {
    if (!ok) throw std::runtime_error("PP span invariant");
}

// Minimum copied records by dynamic programming over covered positions,
// independent of the production algorithm's choice of gaps.
static int minimum(const Mask& kept) {
    constexpr int cap = PrefillSpans::limit;
    std::array<int,cap+1> skip, copy;
    skip.fill(999);
    copy.fill(999);
    skip[0] = 0;
    for (bool resident : kept) {
        for (int i = cap; i >= 0; --i) {
            int best = std::min(skip[i],copy[i]);
            copy[i] = 1 + std::min(copy[i],i ? skip[i-1] : 999);
            skip[i] = resident ? best : 999;
        }
    }
    return std::min(*std::min_element(copy.begin(),copy.end()),
                    *std::min_element(skip.begin(),skip.end()));
}

static std::array<int,3> run(const Mask& kept) {
    std::uint8_t slab[256*7]{}, slots[256]{};
    Batch b;
    int runs = 0;
    for (int e=0; e<256; ++e) {
        if (kept[e]) b.records[e] = slots+e;
        else {
            runs += !e || kept[e-1];
            b.records[e] = slab+7*b.count;
            b.misses[b.count++] = e;
        }
    }
    const int old = b.count;
    PrefillSpans plan(b.misses,b.count);
    plan.pack(b,slab,7);
    require(b.count == minimum(kept) && b.count == old+plan.extra);
    int emitted = 0, k = 0;
    for (int e=0; e<256; ++e) {
        if (k<b.count && b.misses[k]==e) {
            emitted += !k || b.misses[k-1]+1!=e;
            require(b.records[e]==slab+7*k);
            ++k;
        } else require(kept[e] && b.records[e]==slots+e);
    }
    require(k==b.count && emitted==std::min(PrefillSpans::limit,runs));
    return {runs,emitted,plan.extra};
}

int main(int argc, char** argv) {
    require(argc==2);
    Mask mask{};
    run(mask);
    mask.fill(true);
    run(mask);
    for (int e=0;e<256;++e) mask[e]=e%2;
    run(mask);
    std::mt19937 rng(17);
    for (int trial=0;trial<10000;++trial) {
        for (auto& bit:mask) bit = rng()%256 < unsigned(trial%257);
        run(mask);
    }
    std::ifstream data(argv[1],std::ios::binary);
    data.seekg(24);
    std::array<Mask,40> kept{};
    for (int i=1;i<=10240;++i) {
        std::uint16_t l,e;
        data.read(reinterpret_cast<char*>(&l),2);
        data.read(reinterpret_cast<char*>(&e),2);
        require(data && l<40 && e<256 && !kept[l][e]);
        kept[l][e]=true;
        if (i!=516 && i!=612 && i!=661 && i!=757 && i!=769 && i!=830 && i!=842 &&
            i!=894 && i!=1026) continue;
        int total=0,peak=0,after=0,added=0,bytes=0;
        for (int layer=0;layer<40;++layer) {
            auto [before,now,extra]=run(kept[layer]);
            total+=before;
            peak=std::max(peak,before);
            after+=now;
            added+=extra;
            bytes+=extra*(layer<5?1677312:1939456);
        }
        std::printf("%d %d %d %d %d %d\n",i,total,peak,after,added,bytes);
    }
}
