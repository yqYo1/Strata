// Portable translation of Strata's CUDA fused_gdn and verify GDN arithmetic.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/detail/gdn_storage_casts.hpp"
#include "strata/sycl/launch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
namespace strata::kernels {
namespace {
using namespace sycl_backend;
void dims(bool ok) {
  if (!ok)
    throw std::invalid_argument("invalid SYCL fused GDN geometry");
}
void eps_check(float eps) { dims(std::isfinite(eps) && eps >= 0); }
float xor_sum(sycl::sub_group sg, float x) {
  for (int off = 16; off; off >>= 1)
    x += sycl::permute_group_by_xor(sg, x, off);
  return x;
}
void conv(const float *hist, float *update, const float *x, const float *w,
          float *out, int C, int qkh, float eps, int T, int begin,
          void *stream) {
  dims(C > 0 && C <= INT32_MAX / 4 && C % 128 == 0 && qkh >= 0 &&
       qkh <= C / 128 && T > 0 && begin >= 0 && begin <= INT32_MAX - T &&
       int64_t(begin + T) * (C / 128) <= INT32_MAX &&
       (!update || (T == 1 && begin == 0)));
  eps_check(eps);
  const size_t b = size_t(C) * 4, total = b * (begin + T);
  if (update)
    validate_spans({{out, total}, {update, b * 3}}, {{x, total}, {w, b * 4}});
  else
    validate_spans({{out, total}}, {{hist, b * 3}, {x, total}, {w, b * 4}});
  auto e = queue_for(stream).submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(4, h);
    h.parallel_for(
        sycl::nd_range<1>(size_t(T) * C, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int tid = it.get_local_linear_id(),
                    block = it.get_group_linear_id();
          const int t = begin + block / (C / 128), head = block % (C / 128),
                    c = head * 128 + tid;
          float v[4];
          for (int j = 0; j < 3; ++j) {
            int src = t + j;
            v[j] = src < 3 ? hist[c * 3 + src] : x[size_t(src - 3) * C + c];
          }
          v[3] = x[size_t(t) * C + c];
          float sum = v[0] * w[c * 4];
          for (int j = 1; j < 4; ++j)
            sum = sycl::fma(v[j], w[c * 4 + j], sum);
          if (update)
            for (int j = 0; j < 3; ++j)
              update[c * 3 + j] = v[j + 1];
          float y = sum / (1.f + sycl::exp(-sum));
          if (head < qkh) {
            float sq = xor_sum(it.get_sub_group(), y * y);
            if (tid % 32 == 0)
              part[tid / 32] = sq;
            it.barrier(sycl::access::fence_space::local_space);
            y *= sycl::rsqrt(((part[0] + part[1]) + part[2]) + part[3] + eps);
          }
          out[size_t(t) * C + c] = y;
        });
  });
  finish(stream, e);
}
void recurrence(float *state, const float *q, const float *k, const float *v,
                int stride, const float *gate, const float *beta,
                const float *z, const float *gamma, float eps, float *y, int hk,
                int hv, int T, const int32_t *keep, bool single, int begin,
                void *stream, uint16_t *y16 = nullptr) {
  dims(hk > 0 && hv > 0 && hv % hk == 0 && hv <= INT32_MAX / 16384 && T > 0 &&
       (single || T <= kVerifyMaxT) && begin >= 0 && begin <= T);
  eps_check(eps);
  const size_t vb = size_t(hv) * 128 * 4, qb = size_t(hk) * 128 * 4;
  const size_t tail = size_t(stride) * (T - 1) * 4;
  validate_spans({{state, vb * 128}, {y, vb * T}}, {{q, qb + tail},
                                                    {k, qb + tail},
                                                    {v, vb + tail},
                                                    {gate, size_t(hv) * T * 4},
                                                    {beta, size_t(hv) * T * 4},
                                                    {z, vb * T},
                                                    {gamma, 128 * 4}});
  if (y16)
    validate_spans({{state, vb * 128}, {y, vb * T}, {y16, vb * T / 2}},
                   {{q, qb + tail},
                    {k, qb + tail},
                    {v, vb + tail},
                    {gate, size_t(hv) * T * 4},
                    {beta, size_t(hv) * T * 4},
                    {z, vb * T},
                    {gamma, 128 * 4}});
  if (keep)
    validate_spans({{state, vb * 128}, {y, vb * T}}, {{keep, 4}});
  auto e = queue_for(stream).submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sk(128, h), sq(128, h), red(512, h),
        part(16, h);
    h.parallel_for(
        sycl::nd_range<1>(size_t(hv) * 512, 512),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int tid = it.get_local_linear_id(),
                    head = it.get_group_linear_id(), rg = tid / 128,
                    col = tid % 128;
          const size_t base = (size_t(rg * 32) * hv + head) * 128 + col,
                       rs = size_t(hv) * 128;
          float s[32];
          for (int r = 0; r < 32; ++r)
            s[r] = state[base + r * rs];
          const int n = keep ? sycl::clamp(*keep, 0, T) : T;
          for (int t = 0; t < n; ++t) {
            it.barrier(sycl::access::fence_space::local_space);
            if (tid < 128) {
              sk[tid] = k[size_t(t) * stride + (head % hk) * 128 + tid];
              sq[tid] = q[size_t(t) * stride + (head % hk) * 128 + tid];
            }
            it.barrier(sycl::access::fence_space::local_space);
            const float decay = sycl::exp(gate[size_t(t) * hv + head]);
            float kv = 0;
            for (int r = 0; r < 32; ++r)
              kv = sycl::fma(s[r], sk[rg * 32 + r], kv);
            red[tid] = kv;
            it.barrier(sycl::access::fence_space::local_space);
            const float proj =
                ((red[col] + red[128 + col]) + red[256 + col]) + red[384 + col];
            const float delta =
                sycl::fma(-decay, proj,
                          v[size_t(t) * stride + head * 128 + col]) *
                beta[size_t(t) * hv + head];
            float o = 0;
            for (int r = 0; r < 32; ++r) {
              s[r] = sycl::fma(decay, s[r], sk[rg * 32 + r] * delta);
              o = sycl::fma(s[r], sq[rg * 32 + r], o);
            }
            it.barrier(sycl::access::fence_space::local_space);
            red[tid] = o;
            it.barrier(sycl::access::fence_space::local_space);
            float oc = 0, sumsq = 0;
            if (rg == 0) {
              oc = (((red[col] + red[128 + col]) + red[256 + col]) +
                    red[384 + col]) *
                   sycl::rsqrt(128.f);
              sumsq = oc * oc;
            }
            if (t < begin)
              continue;
            sumsq = xor_sum(it.get_sub_group(), sumsq);
            if (tid % 32 == 0)
              part[tid / 32] = sumsq;
            it.barrier(sycl::access::fence_space::local_space);
            if (rg == 0) {
              const float ss = ((part[0] + part[1]) + part[2]) + part[3];
              const size_t idx = (size_t(t) * hv + head) * 128 + col;
              const float value =
                  ((oc * sycl::rsqrt(ss / 128.f + eps)) * gamma[col]) *
                  (1.f / (1.f + sycl::exp(-z[idx])));
              y[idx] = value;
              if (y16)
                y16[idx] = f16_from_f32(value);
            }
          }
          if ((single || keep) && n > 0)
            for (int r = 0; r < 32; ++r)
              state[base + r * rs] = s[r];
        });
  });
  finish(stream, e);
}

// Main-authored scheduling variant of this file's recurrence. A column owns
// its complete128-row state, so partitions never communicate during the scan.
// RMS is the only cross-column operation and runs after the ordered scan.
inline float stored_value(float value) { return value; }
inline float stored_value(uint16_t bits) {
  return strata::prefill::detail::gdn_half_load(bits);
}

template <int Partitions, bool SplitReductions = false, class Input = float, bool CommitState = true>
void recurrence_columns(std::conditional_t<CommitState, float, const float> *state, const Input *h, const float *gate,
                        const float *beta, float *raw, int T, void *stream) {
  constexpr int Columns = 128 / Partitions, WG = 4 * Columns, HV = 48, C = 10240;
  auto event = queue_for(stream).submit([&](sycl::handler &handler) {
    sycl::local_accessor<float, 1> sk(128, handler), sq(128, handler),
        red(WG * (SplitReductions ? 2 : 1), handler);
    constexpr int Output = SplitReductions ? WG : 0;
    handler.parallel_for(
        sycl::nd_range<1>(size_t(HV * Partitions) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const int tid = it.get_local_linear_id(), group = it.get_group_linear_id();
          const int head = group / Partitions, partition = group % Partitions;
          const int rg = tid / Columns, local_col = tid % Columns;
          const int col = partition * Columns + local_col;
          const size_t rs = size_t(HV) * 128;
          const size_t base = (size_t(rg * 32) * HV + head) * 128 + col;
          float s[32];
          for (int r = 0; r < 32; ++r)
            s[r] = state[base + r * rs];
          for (int t = 0; t < T; ++t) {
            // In the split-scratch variant, the preceding output-publication
            // barrier already follows every read of the old q/k tile.
            if constexpr (!SplitReductions)
              it.barrier(sycl::access::fence_space::local_space);
            for (int d = tid; d < 128; d += WG) {
              sq[d] = stored_value(h[size_t(t) * C + (head % 16) * 128 + d]);
              sk[d] = stored_value(h[size_t(t) * C + 16 * 128 + (head % 16) * 128 + d]);
            }
            it.barrier(sycl::access::fence_space::local_space);
            const float decay = sycl::exp(gate[size_t(t) * HV + head]);
            float kv = 0;
            for (int r = 0; r < 32; ++r)
              kv = sycl::fma(s[r], sk[rg * 32 + r], kv);
            red[tid] = kv;
            it.barrier(sycl::access::fence_space::local_space);
            const float proj = ((red[local_col] + red[Columns + local_col]) +
                                red[2 * Columns + local_col]) + red[3 * Columns + local_col];
            const float delta = sycl::fma(-decay, proj,
                stored_value(h[size_t(t) * C + 32 * 128 + head * 128 + col])) * beta[size_t(t) * HV + head];
            float o = 0;
            for (int r = 0; r < 32; ++r) {
              s[r] = sycl::fma(decay, s[r], sk[rg * 32 + r] * delta);
              o = sycl::fma(s[r], sq[rg * 32 + r], o);
            }
            // Reusing one array requires all projection readers to finish.
            // Distinct output scratch removes that WAR dependency. The next
            // q/k-publication barrier orders the prior output reads before
            // any subsequent overwrite of this output scratch.
            if constexpr (!SplitReductions)
              it.barrier(sycl::access::fence_space::local_space);
            red[Output + tid] = o;
            it.barrier(sycl::access::fence_space::local_space);
            if (rg == 0)
              raw[(size_t(t) * HV + head) * 128 + col] =
                  (((red[Output + local_col] + red[Output + Columns + local_col]) +
                    red[Output + 2 * Columns + local_col]) +
                    red[Output + 3 * Columns + local_col]) * sycl::rsqrt(128.f);
          }
          if constexpr (CommitState)
            for (int r = 0; r < 32; ++r)
              state[base + r * rs] = s[r];
        });
  });
  finish(stream, event);
}

} // namespace
void fused_gdn_conv_l2(float *hist, const float *x, const float *w, float *out,
                       int C, int qkh, float eps, void *stream) {
  conv(hist, hist, x, w, out, C, qkh, eps, 1, 0, stream);
}
void gdn_conv_l2_multi(const float *hist, const float *x, const float *w,
                       float *out, int C, int qkh, float eps, int T,
                       void *stream, int begin) {
  dims(T > 0 && T <= kVerifyMaxT && begin >= 0 && begin <= kVerifyMaxT - T);
  conv(hist, nullptr, x, w, out, C, qkh, eps, T, begin, stream);
}
void gdn_conv_commit(float *hist, const float *x, int C, const int32_t *keep,
                     void *stream) {
  dims(C > 0);
  validate_spans({{hist, size_t(C) * 12}}, {{x, size_t(C) * 4}, {keep, 4}});
  for_each(C, stream, [=](size_t c) {
    const int n = *keep;
    if (n <= 0 || n > kVerifyMaxT)
      return;
    float v[3];
    for (int j = 0; j < 3; ++j) {
      int src = n + j;
      v[j] = src < 3 ? hist[c * 3 + src] : x[size_t(src - 3) * C + c];
    }
    for (int j = 0; j < 3; ++j)
      hist[c * 3 + j] = v[j];
  });
}
void gdn_ab_multi(const float *x, const uint16_t *wa, const uint16_t *wb,
                  const float *dt, const float *a, float *gate, float *beta,
                  int N, int hv, int T, void *stream) {
  dims(N > 0 && N % 8 == 0 && hv > 0 && hv <= INT32_MAX / 2 && T > 0 &&
       T <= kVerifyMaxT);
  validate_spans({{gate, size_t(hv) * T * 4}, {beta, size_t(hv) * T * 4}},
                 {{x, size_t(N) * T * 4},
                  {wa, size_t(N) * hv * 2},
                  {wb, size_t(N) * hv * 2},
                  {dt, size_t(hv) * 4},
                  {a, size_t(hv) * 4}});
  auto e = queue_for(stream).parallel_for(
      sycl::nd_range<1>(size_t(2 * hv) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int row = it.get_group_linear_id(),
                  lane = it.get_local_linear_id(), r = row % hv;
        const uint16_t *w = (row >= hv ? wb : wa) + size_t(r) * N;
        float acc[kVerifyMaxT] = {};
        for (int j = lane; j < N / 8; j += 32)
          for (int i = 0; i < 8; ++i) {
            float weight = f32_from_bf16(w[j * 8 + i]);
            for (int t = 0; t < T; ++t)
              acc[t] = sycl::fma(weight, x[size_t(t) * N + j * 8 + i], acc[t]);
          }
        for (int t = 0; t < T; ++t) {
          const float sum = xor_sum(it.get_sub_group(), acc[t]);
          if (lane == 0) {
            if (row >= hv)
              beta[size_t(t) * hv + r] = 1.f / (1.f + sycl::exp(-sum));
            else {
              const float v = sum + dt[r];
              gate[size_t(t) * hv + r] =
                  (v > 20.f ? v : sycl::log1p(sycl::exp(v))) * a[r];
            }
          }
        }
      });
  finish(stream, e);
}
void fused_gdn_ab(const float *x, const uint16_t *wa, const uint16_t *wb,
                  const float *dt, const float *a, float *gate, float *beta,
                  int N, int hv, void *stream) {
  gdn_ab_multi(x, wa, wb, dt, a, gate, beta, N, hv, 1, stream);
}
void fused_gdn_step_norm(float *state, const float *q, const float *k,
                         const float *v, const float *gate, const float *beta,
                         const float *z, const float *gamma, float eps,
                         float *y, int hk, int hv, void *stream) {
  recurrence(state, q, k, v, 0, gate, beta, z, gamma, eps, y, hk, hv, 1,
             nullptr, true, 0, stream);
}
void gdn_step_norm_multi(float *state, const float *h, int C, const float *gate,
                         const float *beta, const float *z, const float *gamma,
                         float eps, float *y, int hk, int hv, int T,
                         const int32_t *keep, void *stream, int begin) {
  dims(hk > 0 && hv > 0 && int64_t(C) == int64_t(2 * int64_t(hk) + hv) * 128);
  recurrence(state, h, h + size_t(hk) * 128, h + size_t(hk) * 256, C, gate,
             beta, z, gamma, eps, y, hk, hv, T, keep, false, begin, stream);
}

void gdn_decode_window4_columns(const float *state, const float *h, const float *gate,
                                const float *beta, const float *z, const float *gamma,
                                float eps, float *y, void *stream) {
  constexpr size_t T = 4, HV = 48, V = HV * 128, C = 10240;
  eps_check(eps);
  const std::initializer_list<Span> outputs = {{y, T * V * sizeof(float)}};
  const std::initializer_list<Span> inputs = {
      {state, V * 128 * sizeof(float)}, {h, T * C * sizeof(float)},
      {gate, T * HV * sizeof(float)}, {beta, T * HV * sizeof(float)},
      {z, T * V * sizeof(float)}, {gamma, 128 * sizeof(float)}};
  validate_spans(outputs, inputs);
  auto &queue = queue_for(stream);
  const auto device = queue.get_device();
  const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
  dims(queue.is_in_order() && device.get_info<sycl::info::device::max_work_group_size>() >= 128 &&
       device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0] >= 128 &&
       device.get_info<sycl::info::device::local_mem_size>() >= 512 * sizeof(float) &&
       std::find(subgroups.begin(), subgroups.end(), size_t(32)) != subgroups.end());
  for (const auto &span : inputs) validate_device_span(span.pointer, span.bytes, queue);
  for (const auto &span : outputs) validate_device_span(span.pointer, span.bytes, queue);

  recurrence_columns<4, true, float, false>(state, h, gate, beta, y, int(T), stream);
  // The ordered queue publishes all raw columns before the per-head RMS.
  // Each lane only overwrites its own input, after the work-group reduction.
  auto event = queue.submit([&](sycl::handler &handler) {
    sycl::local_accessor<float, 1> part(4, handler);
    handler.parallel_for(
        sycl::nd_range<1>(T * V, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const size_t idx = it.get_global_linear_id();
          const int col = it.get_local_linear_id();
          const float value = y[idx];
          const float sum = xor_sum(it.get_sub_group(), value * value);
          if (col % 32 == 0) part[col / 32] = sum;
          it.barrier(sycl::access::fence_space::local_space);
          const float ss = ((part[0] + part[1]) + part[2]) + part[3];
          y[idx] = ((value * sycl::rsqrt(ss / 128.f + eps)) * gamma[col]) *
                   (1.f / (1.f + sycl::exp(-z[idx])));
        });
  });
  finish(stream, event);
}

void gdn_decode_commit_state(float *state, const float *h, const float *gate, const float *beta,
                             int tokens, const int32_t *keep, void *stream) {
  constexpr int HK = 16, HV = 48, Dim = 128, WG = 4 * Dim, C = (2 * HK + HV) * Dim;
  constexpr size_t state_bytes = size_t(HV) * Dim * Dim * sizeof(float);
  dims(tokens > 0 && tokens <= kVerifyMaxT);
  const std::initializer_list<Span> inputs = {
      {h, size_t(tokens) * C * sizeof(float)}, {gate, size_t(tokens) * HV * sizeof(float)},
      {beta, size_t(tokens) * HV * sizeof(float)}, {keep, sizeof(int32_t)}};
  validate_spans({{state, state_bytes}}, inputs);
  auto &queue = queue_for(stream);
  const auto device = queue.get_device();
  const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
  dims(device.get_info<sycl::info::device::max_work_group_size>() >= WG &&
       device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0] >= WG &&
       device.get_info<sycl::info::device::local_mem_size>() >= (Dim + WG) * sizeof(float) &&
       std::find(subgroups.begin(), subgroups.end(), size_t(32)) != subgroups.end());
  validate_device_span(state, state_bytes, queue);
  for (const auto &span : inputs) validate_device_span(span.pointer, span.bytes, queue);

  auto event = queue.submit([&](sycl::handler &handler) {
    sycl::local_accessor<float, 1> key(Dim, handler), dot(WG, handler);
    handler.parallel_for(sycl::nd_range<1>(HV * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          // Every lane reads the same immutable prefix length before barriers.
          const int count = sycl::clamp(*keep, 0, tokens);
          if (!count) return;
          const int tid = it.get_local_linear_id(), head = it.get_group_linear_id();
          const int group = tid / Dim, col = tid % Dim;
          const size_t stride = size_t(HV) * Dim;
          const size_t base = (size_t(group * 32) * HV + head) * Dim + col;
          float s[32];
          for (int r = 0; r < 32; ++r) s[r] = state[base + r * stride];
          for (int t = 0; t < count; ++t) {
            // The previous row's key and dot readers retire before reuse.
            if (t) it.barrier(sycl::access::fence_space::local_space);
            const auto *row = h + size_t(t) * C;
            if (tid < Dim) key[tid] = row[(HK + head % HK) * Dim + tid];
            it.barrier(sycl::access::fence_space::local_space);
            float part = 0.f;
            for (int r = 0; r < 32; ++r) part = sycl::fma(s[r], key[group * 32 + r], part);
            dot[tid] = part;
            it.barrier(sycl::access::fence_space::local_space);
            const float projection = ((dot[col] + dot[Dim + col]) + dot[2 * Dim + col]) + dot[3 * Dim + col];
            const float decay = sycl::exp(gate[size_t(t) * HV + head]);
            const float delta = sycl::fma(-decay, projection, row[(2 * HK + head) * Dim + col]) *
                                beta[size_t(t) * HV + head];
            for (int r = 0; r < 32; ++r)
              s[r] = sycl::fma(decay, s[r], key[group * 32 + r] * delta);
          }
          for (int r = 0; r < 32; ++r) state[base + r * stride] = s[r];
        });
  });
  finish(stream, event);
}
} // namespace strata::kernels

namespace strata::prefill {
// Independent prefill-only FP16 storage boundary. The decode conv above keeps
// its original FP32 input/output and persistent history representation.
void gdn_conv_f16(float *history, const uint16_t *qkv, const float *w,
                  uint16_t *out, int64_t T, float eps, void *stream) {
  using namespace strata::sycl_backend;
  constexpr size_t C = 10240;
  strata::kernels::dims(T > 0 && T <= 8192);
  strata::kernels::eps_check(eps);
  const std::initializer_list<Span> outputs = {
      {history, C * 3 * sizeof(float)}, {out, size_t(T) * C * sizeof(uint16_t)}};
  const std::initializer_list<Span> inputs = {
      {qkv, size_t(T) * C * sizeof(uint16_t)}, {w, C * 4 * sizeof(float)}};
  validate_spans(outputs, inputs);
  auto &queue = queue_for(stream);
  for (auto span : outputs) validate_device_span(span.pointer, span.bytes, queue);
  for (auto span : inputs) validate_device_span(span.pointer, span.bytes, queue);
  const auto device = queue.get_device();
  strata::kernels::dims(device.has(sycl::aspect::fp16) &&
      device.get_info<sycl::info::device::max_work_group_size>() >= 128 &&
      device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0] >= 128 &&
      device.get_info<sycl::info::device::local_mem_size>() >= 4 * sizeof(float));
  const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
  strata::kernels::dims(std::find(subgroups.begin(), subgroups.end(), size_t(32)) != subgroups.end());
  auto event = queue.submit([&](sycl::handler &handler) {
    sycl::local_accessor<float, 1> partial(4, handler);
    handler.parallel_for(sycl::nd_range<1>(size_t(T) * C, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const size_t lane = it.get_local_linear_id(), block = it.get_group_linear_id();
          const size_t t = block / (C / 128), head = block % (C / 128), c = head * 128 + lane;
          float value[4];
          for (size_t j = 0; j < 3; ++j) {
            const size_t src = t + j;
            value[j] = src < 3 ? history[c * 3 + src] :
                detail::gdn_half_load(qkv[(src - 3) * C + c]);
          }
          value[3] = detail::gdn_half_load(qkv[t * C + c]);
          float sum = value[0] * w[c * 4];
          for (size_t j = 1; j < 4; ++j) sum = sycl::fma(value[j], w[c * 4 + j], sum);
          float y = sum / (1.f + sycl::exp(-sum));
          if (head < 32) {
            const float ss = strata::kernels::xor_sum(it.get_sub_group(), y * y);
            if (lane % 32 == 0) partial[lane / 32] = ss;
            it.barrier(sycl::access::fence_space::local_space);
            y *= sycl::rsqrt(((partial[0] + partial[1]) + partial[2]) + partial[3] + eps);
          }
          out[t * C + c] = detail::gdn_half_store(y);
        });
  });
  finish(stream, event);
  // Separate ordered history publication, including chunks shorter than3.
  // Every old history cell needed by convolution is retired before this write.
  for_each(C, stream, [=](size_t c) {
    float value[3];
    for (int j = 0; j < 3; ++j) {
      const int64_t t = T - 3 + j;
      value[j] = t < 0 ? history[c * 3 + size_t(t + 3)] :
          detail::gdn_half_load(qkv[size_t(t) * C + c]);
    }
    for (size_t j = 0; j < 3; ++j) history[c * 3 + j] = value[j];
  });
}

void gdn_conv(float *history, const float *qkv, const float *w, float *out,
              int64_t T, float eps, void *stream) {
  constexpr int C = 10240;
  strata::kernels::dims(T > 0 && T <= INT32_MAX / (C / 128));
  strata::sycl_backend::validate_spans(
      {{history, size_t(C) * 12}, {out, size_t(T) * C * 4}},
      {{qkv, size_t(T) * C * 4}, {w, size_t(C) * 16}});
  // Every cell reads the old history before a separate ordered update.
  strata::kernels::conv(history, nullptr, qkv, w, out, C, 32, eps, int(T), 0,
                        stream);
  strata::sycl_backend::for_each(C, stream, [=](size_t c) {
    float v[3];
    for (int j = 0; j < 3; ++j) {
      int64_t t = T - 3 + j;
      v[j] = t < 0 ? history[c * 3 + size_t(t + 3)] : qkv[size_t(t) * C + c];
    }
    for (int j = 0; j < 3; ++j)
      history[c * 3 + j] = v[j];
  });
}
void gdn_recurrence(float *state, const float *h, const float *gate,
                    const float *beta, const float *z, const float *gamma,
                    float eps, float *y, uint16_t *y16, int64_t T,
                    void *stream) {
  strata::kernels::dims(T > 0 && T <= INT32_MAX && y16);
  strata::kernels::recurrence(state, h, h + 16 * 128, h + 32 * 128, 10240, gate,
                              beta, z, gamma, eps, y, 16, 48, int(T), nullptr,
                              true, 0, stream, y16);
}

namespace {
template <class Input>
void gdn_recurrence_separate(float *state, const Input *h, const float *gate,
                            const float *beta, const Input *z, const float *gamma,
                            float eps, float *y, uint16_t *y16, int64_t T,
                            int partitions, bool split_reductions, void *stream) {
  using namespace strata::sycl_backend;
  constexpr size_t HV = 48, V = HV * 128, C = 10240;
  strata::kernels::dims(T > 0 && T <= 8192 &&
      (partitions == 1 || partitions == 2 || partitions == 4 || partitions == 8));
  strata::kernels::eps_check(eps);
  const std::initializer_list<Span> outputs = {
      {state, V * 128 * sizeof(float)}, {y, size_t(T) * V * sizeof(float)},
      {y16, size_t(T) * V * sizeof(uint16_t)}};
  const std::initializer_list<Span> inputs = {
      {h, size_t(T) * C * sizeof(Input)}, {gate, size_t(T) * HV * sizeof(float)},
      {beta, size_t(T) * HV * sizeof(float)}, {z, size_t(T) * V * sizeof(Input)},
      {gamma, 128 * sizeof(float)}};
  validate_spans(outputs, inputs);
  auto &queue = queue_for(stream);
  strata::kernels::dims(queue.has_property<sycl::property::queue::in_order>());
  const auto device = queue.get_device();
  const size_t wg = 512 / partitions;
  strata::kernels::dims(device.get_info<sycl::info::device::max_work_group_size>() >= std::max(wg, size_t(128)) &&
      device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0] >= std::max(wg, size_t(128)) &&
      device.get_info<sycl::info::device::local_mem_size>() >= (256 + wg * (split_reductions ? 2 : 1)) * sizeof(float));
  const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
  strata::kernels::dims(std::find(subgroups.begin(), subgroups.end(), size_t(32)) != subgroups.end());
  for (auto span : outputs) validate_device_span(span.pointer, span.bytes, queue);
  for (auto span : inputs) validate_device_span(span.pointer, span.bytes, queue);
  if (std::getenv("STRATA_TRACE")) {
    std::fprintf(stderr, "strata GDN dispatch: schedule=%s partitions=%d tokens=%lld\n",
                 split_reductions ? "barriers3" : "columns", partitions, (long long)T);
    if constexpr (!std::is_same_v<Input, float>)
      std::fprintf(stderr, "strata GDN storage: fp16;state=fp32;tokens=%lld\n", (long long)T);
  }
  if constexpr (!std::is_same_v<Input, float>) {
    strata::kernels::dims(device.has(sycl::aspect::fp16));
    strata::kernels::dims(partitions == 4 && split_reductions);
    strata::kernels::recurrence_columns<4, true>(state, h, gate, beta, y, int(T), stream);
  } else if (split_reductions) {
    strata::kernels::dims(partitions == 4);
    strata::kernels::recurrence_columns<4, true>(state, h, gate, beta, y, int(T), stream);
  } else switch (partitions) {
  case 1: strata::kernels::recurrence_columns<1>(state, h, gate, beta, y, int(T), stream); break;
  case 2: strata::kernels::recurrence_columns<2>(state, h, gate, beta, y, int(T), stream); break;
  case 4: strata::kernels::recurrence_columns<4>(state, h, gate, beta, y, int(T), stream); break;
  case 8: strata::kernels::recurrence_columns<8>(state, h, gate, beta, y, int(T), stream); break;
  }
  // y's read/write role is admitted once above as an owned intermediate, not
  // passed as an aliased input/output to a disjoint-span helper. The in-order
  // queue publishes every raw column before the separate128-lane RMS kernel.
  auto event = queue.submit([&](sycl::handler &handler) {
    sycl::local_accessor<float, 1> part(4, handler);
    handler.parallel_for(
        sycl::nd_range<1>(size_t(T) * V, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          const size_t idx = it.get_global_linear_id();
          const int col = it.get_local_linear_id();
          const float oc = y[idx];
          const float sumsq = strata::kernels::xor_sum(it.get_sub_group(), oc * oc);
          if (col % 32 == 0) part[col / 32] = sumsq;
          it.barrier(sycl::access::fence_space::local_space);
          const float ss = ((part[0] + part[1]) + part[2]) + part[3];
          const float value = ((oc * sycl::rsqrt(ss / 128.f + eps)) * gamma[col]) *
                             (1.f / (1.f + sycl::exp(-strata::kernels::stored_value(z[idx]))));
          if constexpr (std::is_same_v<Input, float>) {
            y[idx] = value;
            y16[idx] = strata::kernels::f16_from_f32(value);
          } else {
            y16[idx] = detail::gdn_half_store(value);
          }
        });
  });
  finish(stream, event);
}
} // namespace

void gdn_recurrence_partitioned(float *state, const float *h, const float *gate,
                               const float *beta, const float *z, const float *gamma,
                               float eps, float *y, uint16_t *y16, int64_t T,
                               int partitions, void *stream) {
  gdn_recurrence_separate(state, h, gate, beta, z, gamma, eps, y, y16, T,
                          partitions, false, stream);
}
void gdn_recurrence_barriers3(float *state, const float *h, const float *gate,
                            const float *beta, const float *z, const float *gamma,
                            float eps, float *y, uint16_t *y16, int64_t T,
                            void *stream) {
  gdn_recurrence_separate(state, h, gate, beta, z, gamma, eps, y, y16, T, 4, true, stream);
}
void gdn_recurrence_barriers3_f16(float *state, const uint16_t *h, const float *gate,
                                const float *beta, const uint16_t *z, const float *gamma,
                                float eps, float *raw, uint16_t *y16, int64_t T,
                                void *stream) {
  gdn_recurrence_separate(state, h, gate, beta, z, gamma, eps, raw, y16, T, 4, true, stream);
}
} // namespace strata::prefill
