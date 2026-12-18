#pragma once
#include <bit>
#include <cstdint>

namespace strata::sycl_backend::qwen4_row {
// Component contract for the measured finite range. Reduce -gate by
// split ln(2), evaluate exp(r) with explicit rounding and reconstruct.
inline float row_swiglu(float gate,float up) {
    float x=-gate;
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
    float expx=std::bit_cast<float>(std::uint32_t(n+127)<<23)*p;
    return (gate/(1.f+expx))*up;
}

}  // namespace strata::sycl_backend::qwen4_row
