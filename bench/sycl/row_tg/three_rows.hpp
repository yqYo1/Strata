#pragma once
#include "qwen4_row_device.hpp"

// Decode-only G25 row-v1. The width guard is outside the graph node.
// Miss staging reuses the resident x, so start[0] may be nonzero.
namespace strata::sycl_backend::qwen4_row::decode {

template <bool down, bool six, bool short_window>
inline void decode_three(sycl::queue &q, int batch, Plan plan, Scratch mem, float *out) {
    if (batch < 3 || batch > 8 || (short_window && batch != 3))
        throw std::invalid_argument("three-row projection width");
    constexpr int strips = down ? 128 : 32, work = down ? strips : 2 * strips;
    q.parallel_for(sycl::nd_range<1>(batch * 8 * work, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id = it.get_global_linear_id(), e = id / work, strip = id % strips;
        if (e >= *plan.count)
            return;
        int role = down ? 2 : (id % work) / strips;
        auto base = reinterpret_cast<const uint8_t *>(plan.ptr[e]) + role * Layout::gate_bytes;
        int i = plan.start[e], end = plan.start[e + 1];
        if constexpr (!short_window) {
            if (end - i == 8) {
                tile<down, six, 8>(i, strip, role, base, plan, mem, out);
                return;
            }
            for (; i + 4 <= end; i += 4)
                tile<down, six, 4>(i, strip, role, base, plan, mem, out);
        }
        // An expert can occur at most once per row. Retain a total
        // fallback for duplicate rows in short-window stress tests.
        if (end - i == 3) {
            tile<down, six, 3>(i, strip, role, base, plan, mem, out);
            return;
        }
        while (i + 2 <= end) {
            tile<down, six, 2>(i, strip, role, base, plan, mem, out);
            i += 2;
            if constexpr (!short_window)
                break;
        }
        if (i < end)
            tile<down, six, 1>(i, strip, role, base, plan, mem, out);
    });
}
} // namespace strata::sycl_backend::qwen4_row::decode
