#include "qwen4_decode_width.hpp"
#include <cassert>
#include <limits>

using strata::qwen4_decode::CandidateCount;

int main() {
    CandidateCount p;
    auto run = [&](int n, int cap, int done, double ms) {
        for (int i=0;i<n;++i) {
            assert(p.next()==cap);
            p.observe(cap,cap+1,done,ms);
        }
    };
    run(92,7,7,75);
    for (int i=0;i<16;++i) {
        p.observe(3,4,1,10);
        p.observe(7,9,1,10);
        p.observe(7,3,4,10);
        p.observe(7,1,0,10);
        p.observe(7,2,2,std::numeric_limits<double>::infinity());
        p.observe(7,2,2,0);
    }
    run(8,7,1,90);
    run(64,3,2,30);
    run(16,7,8,60);
    // A fresh request begins wide. Time divided by total commits favors
    // wide (80/3 vs 32/1), even though averaging per-step ratios would not.
    CandidateCount r;
    for (int i=0;i<12;++i) r.observe(7,5,i%2?1:5,80);
    assert(r.next()==3);
    for (int i=0;i<8;++i) r.observe(3,4,1,32);
    assert(r.next()==7);
    assert(p.next()==7);
}
