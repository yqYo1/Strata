#pragma once
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/geometry.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"

namespace strata::kernels::tg_step {
constexpr int S = 128, RG = 4, RPG = S / RG;
static_assert(core::kCompiledGeometry.ssm_state_size == S);

// Component generation splices the pinned G25 register routine here.
#include "tg_step.inc"
static_assert(sizeof(GdnQ81) == 36);

template<int Mask> class Step;

// Only the read-only multi-row K/Q register path. State commit, one-row
// self-commit, grouped slots, PP and other geometries stay separate.
template<int Mask>
void issue(sycl::queue &q, float *state, const float *h, int C, const float *gate, const float *beta,
           const float *z, const float *gamma, float eps, float *y, int hk, int hv, int n, void *xq) {
    static_assert(Mask >= 0 && Mask < 8);
    constexpr bool pack = bool(Mask & 4);
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for<Step<Mask>>(
        sycl::nd_range<3>(sycl::range(1, RG, (unsigned) hv * S), sycl::range(1, RG, S)),
        props, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
            gdn_step_norm_multi_kernel<Mask, true, pack, true>(
                state,h,C,gate,beta,z,gamma,eps,y,hk,hv,n,nullptr,0,
                pack ? static_cast<GdnQ81 *>(xq) : nullptr);
        });
}
}  // namespace strata::kernels::tg_step
