#pragma once
#include <bit>
#include <cstdint>

namespace strata::sycl_backend::qwen4_row {
// Evaluate the bounded argument of the sigmoid. Reduce it by
// split ln(2), evaluate exp(r) with explicit rounding and reconstruct.
inline float row_exp_reduced(float x) {
    int n=int(x*1.4426950408889634f+(x<0?-0.5f:0.5f));
    float r=(x-n*0.693145751953125f)-n*1.4286068203094172e-6f;
    float p=1.f/40320;
    p=p*r+1.f/5040;
    p=p*r+1.f/720;
    p=p*r+1.f/120;
    p=p*r+1.f/24;
    p=p*r+1.f/6;
    p=p*r+0.5f;
    p=p*r+1.f;
    p=p*r+1.f;
    return std::bit_cast<float>(std::uint32_t(n+127)<<23)*p;
}

inline float row_swiglu(float gate,float up) {
    // For positive outliers 1 + exp(-gate) rounds to 1. In the
    // negative tail avoid overflowing exp(-gate) or prematurely
    // underflowing exp(gate). Round SiLU before multiplying by up.
    if(gate>=80.f) return gate*up;
    if(gate<=-110.f) return -0.f*up;
    if(gate<=-80.f) {
        float half_exp=row_exp_reduced(gate*.5f);
        return ((gate*half_exp)*half_exp)*up;
    }
    float expx=row_exp_reduced(-gate);
    return (gate/(1.f+expx))*up;
}

}  // namespace strata::sycl_backend::qwen4_row
