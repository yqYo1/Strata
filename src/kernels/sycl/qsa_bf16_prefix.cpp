// Authored for Strata; repository LICENSE (MIT) applies.
// Independent typed online-attention implementation. Numerical design source:
// bench/results/2026-10-15-pr6-recovery-audit/qsa-framework-precision-plan-v1.ja.md.
// Live logical K8/V8 prefix decodes once to BF16; padding/unmapped rows are zero.
// No FP32 Q/O tensor or high/low matrix decomposition. Opt-in Mode0 long-prefill caller.
// Diagnostic-only bits are local through the tile loop and reduced once at end.
// Matrix operand arrays explicitly satisfy the extension's 4-byte base alignment.
#include "strata/kernels/qsa_bf16_prefix.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/sycl/launch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <cstddef>
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
#include <limits>
#endif
#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST)
#include <vector>
#endif
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace strata::kernels {
namespace {
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace mi = sycl::ext::intel::experimental::matrix;
using BFloat = sycl::ext::oneapi::bfloat16;
constexpr int Dim = 256, Heads = 12, Cells = 32, Workgroup = 128, Subgroup = 16;
template<int Count> struct alignas(4) MatrixTile { BFloat values[Count]; };
static_assert(std::is_trivially_copyable_v<MatrixTile<16 * Dim>>);
static_assert(alignof(MatrixTile<16 * Dim>) >= 4);
static_assert(sizeof(MatrixTile<16 * Dim>) == 16 * Dim * sizeof(BFloat));
static_assert(sizeof(BFloat) == 2);
template<int Count> constexpr bool storage_contract() {
  using Tile = MatrixTile<Count>;
  static_assert(std::is_standard_layout_v<Tile> && std::is_trivially_copyable_v<Tile>);
  static_assert(alignof(Tile) >= 4 && offsetof(Tile, values) == 0);
  static_assert(sizeof(Tile) == Count * sizeof(BFloat));
  return true;
}
static_assert(storage_contract<16 * Dim>());
static_assert(storage_contract<Cells * Dim>());
static_assert(storage_contract<16 * Cells>());
static_assert(16 * sizeof(BFloat) % 8 == 0 && 32 * sizeof(BFloat) % 8 == 0);

template<int ScoreStride, bool CacheQueries = false> constexpr size_t LocalPayload =
    (16 * Dim + Cells * Dim + 16 * Cells) * 2
    + (16 * ScoreStride + 3 * 16) * 4 + Cells * 8 + 16 * 4
    - (CacheQueries ? 16 * Dim * 2 - 4 : 0);
static_assert(LocalPayload<Cells> == 28160);
static_assert(LocalPayload<Cells + 1> == 28224);
static_assert(LocalPayload<Cells + 1, true> == 20036);

bool matrix_available(const sycl::device &device, size_t local_payload) {
  if (!device.has(sycl::aspect::ext_intel_matrix) || !device.is_gpu() || device.get_info<sycl::info::device::vendor_id>() != 0x8086 ||
      device.get_info<sycl::info::device::max_work_group_size>() < Workgroup ||
      device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0] < Workgroup ||
      device.get_info<sycl::info::device::local_mem_size>() < local_payload + 4096)
    return false;
  const auto subgroups = device.get_info<sycl::info::device::sub_group_sizes>();
  if (std::find(subgroups.begin(), subgroups.end(), Subgroup) == subgroups.end()) return false;
  const auto fits = [](size_t fixed, size_t maximum, size_t needed) {
    return fixed == needed || (!fixed && maximum >= needed);
  };
  for (const auto &c : device.get_info<
           sycl::ext::oneapi::experimental::info::device::matrix_combinations>())
    if (c.atype == mx::matrix_type::bf16 && c.btype == mx::matrix_type::bf16 &&
        c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 &&
        fits(c.msize, c.max_msize, 8) && fits(c.nsize, c.max_nsize, 16) &&
        fits(c.ksize, c.max_ksize, 16)) return true;
  return false;
}
} // namespace

#ifndef STRATA_QSA_ORDERED_EXP_ONLY
std::optional<PrefillQ8ValueScratch> prefill_qsa_q8_value_scratch() {
  static const auto storage = []() -> std::optional<PrefillQ8ValueScratch> {
    const char *option = std::getenv("STRATA_SYCL_PREFILL_QSA_Q8_VALUE");
    const std::string_view value = option ? option : "off";
    if (value == "off") return std::nullopt;
    if (value == "padded") return PrefillQ8ValueScratch::Padded;
    if (value == "compact") return PrefillQ8ValueScratch::Compact;
    throw std::invalid_argument("STRATA_SYCL_PREFILL_QSA_Q8_VALUE requires off, padded or compact");
  }();
  return storage;
}
#endif

#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST) && !defined(STRATA_QSA_ORDERED_EXP_ONLY)
class QsaOrderedExpJitPack;
class QsaOrderedExpJitSuffix;
class QsaOrderedExpJitAttention;
class QsaOrderedExpQ8JitPack;
class QsaOrderedExpQ8JitSuffix;
class QsaOrderedExpQ8JitAttention;

bool prefill_qsa_bf16_ordered_exp_jit_supported(const sycl::device &device, bool direct_q8_value) {
  return !prefill_qsa_bf16_ordered_exp_selects_aot() &&
         (!direct_q8_value || device.has(sycl::aspect::fp16)) &&
         matrix_available(device, LocalPayload<Cells + 1, true>);
}

bool prefill_qsa_bf16_ordered_exp_prepare_jit(const sycl::context &context, const sycl::device &device,
                                           bool direct_q8_value) {
  const auto kernels = direct_q8_value ? std::vector<sycl::kernel_id>{
      sycl::get_kernel_id<QsaOrderedExpQ8JitPack>(),
      sycl::get_kernel_id<QsaOrderedExpQ8JitSuffix>(),
      sycl::get_kernel_id<QsaOrderedExpQ8JitAttention>()} : std::vector<sycl::kernel_id>{
      sycl::get_kernel_id<QsaOrderedExpJitPack>(),
      sycl::get_kernel_id<QsaOrderedExpJitSuffix>(),
      sycl::get_kernel_id<QsaOrderedExpJitAttention>()};
  const auto executable = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      context, {device}, kernels);
  return std::all_of(kernels.begin(), kernels.end(), [&](const sycl::kernel_id &id) {
    return executable.has_kernel(id, device);
  });
}

bool prefill_qsa_bf16_ordered_exp_prepare_jit(void *stream, bool direct_q8_value) {
  auto &queue = sycl_backend::queue_for(stream);
  const auto device = queue.get_device();
  return prefill_qsa_bf16_ordered_exp_jit_supported(device, direct_q8_value) &&
         prefill_qsa_bf16_ordered_exp_prepare_jit(queue.get_context(), device, direct_q8_value);
}
#endif

#ifdef STRATA_QSA_ORDERED_EXP_ONLY
// Keep separately compiled pack and attention kernels distinct from JIT kernels.
namespace prefill_aot_image {
#endif
enum class PrefillValueSource { Expanded, Direct };
template<int ScoreStride, bool TilePacked = false, bool SubgroupSoftmax = false,
         bool CacheQueries = false, bool VectorK4 = false, bool VectorV4 = false,
         bool OrderedExp = false, bool CaptureState = false,
         PrefillValueSource ValueSource = PrefillValueSource::Expanded>
static bool prefix_batch_impl(const uint16_t *query, const QsaAttnPools &pools,
                             const int32_t *ids, const int32_t *steps,
                             int64_t cap, const QsaShapes &shape, uint16_t *output,
                             int64_t queries, const QsaPromptBf16Bounds &bounds,
                             int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream,
                             QsaPrefixStateProbe probe = {}, int64_t retained_pages = 0,
                             PrefillQ8ValueScratch storage = PrefillQ8ValueScratch::Padded) {
  static_assert(!SubgroupSoftmax || !TilePacked);
  static_assert(!CacheQueries || !TilePacked);
  static_assert(!VectorK4 || (CacheQueries && !TilePacked));
  static_assert(!VectorV4 || (VectorK4 && !TilePacked));
  static_assert(!OrderedExp || (VectorV4 && !SubgroupSoftmax && !TilePacked));
  static_assert(Dim % 4 == 0);
  constexpr bool direct_value = ValueSource == PrefillValueSource::Direct;
  static_assert(!direct_value || (OrderedExp && !CaptureState));
  // Reuse the qualified admission contract; it never enqueues or waits.
  if (!qsa_prompt_attn_bf16_validate(query, pools, ids, steps, cap, shape,
                                    output, queries, bounds, stream)) return false;
  if (!queries) return true;
  if (live_cells <= 0 || uint64_t(live_cells) >
      uint64_t(bounds.logical_pages) * uint64_t(shape.page_size))
    throw std::invalid_argument("QSA BF16 prefix exceeds logical capacity");
  auto &queue = sycl_backend::queue_for(stream);
  if (!matrix_available(queue.get_device(), LocalPayload<ScoreStride, CacheQueries>)) return false;
  // Validate all writable scratch together with the final output before pack.
  // The old admission also checks the full original inputs and output domains.
  using namespace sycl_backend;
  const size_t rows_count = checked_count(checked_count(bounds.physical_pages, 2), shape.page_size);
  const size_t active_pages = (uint64_t(live_cells) + shape.page_size - 1) / shape.page_size;
  if (retained_pages < 0 || uint64_t(retained_pages) >= active_pages)
    throw std::invalid_argument("QSA packed suffix must include the last live page");
  const size_t active_rows = checked_count(checked_count(active_pages, 2), shape.page_size);
  if constexpr (direct_value) {
    constexpr size_t row_limit = std::numeric_limits<int32_t>::max();
    if (!queue.get_device().has(sycl::aspect::fp16) ||
        rows_count > row_limit || active_rows > row_limit) return false;
  }
  const size_t packed_bytes = checked_count(checked_count(active_rows, Dim), 2);
  const size_t query_bytes = checked_count(checked_count(checked_count(queries, 24), Dim), 2);
  const Span pk{scratch.k, packed_bytes}, pv{scratch.v, packed_bytes},
             bad{scratch.bad_rows, checked_count(active_rows, 4)};
  const auto check_scratch = [&](std::initializer_list<Span> outputs) {
    validate_spans(outputs, {{query, query_bytes}, {ids, checked_count(checked_count(queries, cap), 4)},
        {steps, checked_count(checked_count(queries, kStepCount), 4)},
        {pools.page_table, checked_count(bounds.logical_pages, 4)},
        {pools.k_q, checked_count(rows_count, Dim)}, {pools.v_q, checked_count(rows_count, Dim)},
        {pools.k_scale, checked_count(checked_count(rows_count, 4), 2)},
        {pools.v_scale, checked_count(checked_count(rows_count, 4), 2)}}, 1);
  };
  if (direct_value && storage == PrefillQ8ValueScratch::Compact) {
    if (scratch.v) throw std::invalid_argument("compact prefill scratch requires no expanded V");
    check_scratch({pk, bad, {output, query_bytes}});
    validate_spans({}, {pk}, 2); validate_spans({}, {bad}, 4);
    for (auto span : {pk, bad}) validate_device_span(span.pointer, span.bytes, queue);
  } else {
    check_scratch({pk, pv, bad, {output, query_bytes}});
    validate_spans({}, {pk, pv}, 2); validate_spans({}, {bad}, 4);
    for (auto span : {pk, pv, bad}) validate_device_span(span.pointer, span.bytes, queue);
  }
  if constexpr (CaptureState) {
    if (probe.query < 0 || probe.query >= queries || probe.kv_head < 0 ||
        probe.kv_head >= 2 || probe.head < 0 || probe.head >= 16)
      throw std::invalid_argument("QSA prefix state probe coordinate");
    const size_t state_bytes = checked_count(checked_count((uint64_t(cap) + Cells - 1) / Cells, 4), 4);
    // Capture output must be disjoint from all input, pack and final-output
    // spans, not merely registered device memory. Check before either launch.
    validate_spans({{probe.states, state_bytes}},
        {pk, pv, bad, {output, query_bytes}, {query, query_bytes},
         {ids, checked_count(checked_count(queries, cap), 4)},
         {steps, checked_count(checked_count(queries, kStepCount), 4)},
         {pools.page_table, checked_count(bounds.logical_pages, 4)},
         {pools.k_q, checked_count(rows_count, Dim)}, {pools.v_q, checked_count(rows_count, Dim)},
         {pools.k_scale, checked_count(checked_count(rows_count, 4), 2)},
         {pools.v_scale, checked_count(checked_count(rows_count, 4), 2)}}, 1);
    validate_spans({}, {{probe.states, state_bytes}}, 4);
    validate_device_span(probe.states, state_bytes, queue);
  }
  const auto packed = scratch;
  // A row in scratch is logical. The page table is consulted before ANY
  // source code/scale read, and final-page padding never reads an input row.
  const auto pack_row = [=](size_t row, size_t lane) {
    const size_t logical = row / (2 * shape.page_size),
                 head = row / shape.page_size % 2, offset = row % shape.page_size;
    const size_t cell = logical * shape.page_size + offset;
    const int page = pools.page_table[logical];
    const bool valid = cell < uint64_t(live_cells) && page >= 0 && page < bounds.physical_pages;
    const size_t source_row = valid ? (size_t(page) * 2 + head) * shape.page_size + offset : 0;
    if (!lane) {
      int invalid = 0;
      if (valid) for (int g = 0; g < 4; ++g)
        invalid |= !sycl::isfinite(f32_from_f16(pools.k_scale[source_row * 4 + g])) ||
                   !sycl::isfinite(f32_from_f16(pools.v_scale[source_row * 4 + g]));
      packed.bad_rows[row] = invalid;
    }
    for (size_t d = lane; d < Dim; d += 64) {
      float k = 0.f;
      [[maybe_unused]] float v = 0.f;
      if (valid) {
        k = float(pools.k_q[source_row * Dim + d]) * f32_from_f16(pools.k_scale[source_row * 4 + d / 64]);
        if constexpr (!direct_value)
          v = float(pools.v_q[source_row * Dim + d]) * f32_from_f16(pools.v_scale[source_row * 4 + d / 64]);
      }
      packed.k[row * Dim + d] = sycl::bit_cast<uint16_t>(BFloat(k));
      if constexpr (!direct_value)
        packed.v[row * Dim + d] = sycl::bit_cast<uint16_t>(BFloat(v));
    }
  };
  auto pack_all = [&] {
#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST) && !defined(STRATA_QSA_ORDERED_EXP_ONLY)
    const auto submit = [&](auto body) {
      const auto range = sycl::nd_range<1>(active_rows * 64, 64);
      if constexpr (OrderedExp && !CaptureState) {
        using Pack = std::conditional_t<direct_value, QsaOrderedExpQ8JitPack, QsaOrderedExpJitPack>;
        return queue.parallel_for<Pack>(range, body);
      } else
        return queue.parallel_for(range, body);
    };
    return submit([=](sycl::nd_item<1> item) {
#else
    return queue.parallel_for(sycl::nd_range<1>(active_rows * 64, 64), [=](sycl::nd_item<1> item) {
#endif
      pack_row(item.get_group_linear_id(), item.get_local_linear_id());
    });
  };
  sycl::event prepared;
  if constexpr (OrderedExp && !CaptureState) {
    if (retained_pages) {
      const size_t first_row = size_t(retained_pages) * 2 * shape.page_size;
      const auto range = sycl::nd_range<1>((active_rows - first_row) * 64, 64);
      const auto pack_suffix = [=](sycl::nd_item<1> item) {
        pack_row(first_row + item.get_group_linear_id(), item.get_local_linear_id());
      };
#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST) && !defined(STRATA_QSA_ORDERED_EXP_ONLY)
      using Suffix = std::conditional_t<direct_value, QsaOrderedExpQ8JitSuffix, QsaOrderedExpJitSuffix>;
      prepared = queue.parallel_for<Suffix>(range, pack_suffix);
#else
      prepared = queue.parallel_for(range, pack_suffix);
#endif
    } else prepared = pack_all();
  } else prepared = pack_all();
  // queue_for requires in_order; no host tensor work or wait is introduced for
  // the explicit stream. Both events remain covered by the caller's lifetime.
  sycl_backend::finish(stream, prepared);
  auto event = queue.submit([&](sycl::handler &handler) {
    // The whole operand is a real contiguous array in a 4-byte aligned object.
    // No type-punned uint32_t storage or pointer arithmetic across subarrays.
    // Cached Q initially shares the K/V arena. A nonzero four-byte unused
    // Q accessor avoids any zero-extent local allocation contract.
    sycl::local_accessor<MatrixTile<CacheQueries ? 2 : 16 * Dim>, 1> qstorage(1, handler);
    sycl::local_accessor<MatrixTile<Cells * Dim>, 1> kvstorage(1, handler);
    sycl::local_accessor<MatrixTile<16 * Cells>, 1> pstorage(1, handler);
    sycl::local_accessor<float, 1> scores(16 * ScoreStride, handler), maximum(16, handler),
                                  normalizer(16, handler), alpha(16, handler);
    using RowIndex = std::conditional_t<direct_value, int32_t, int64_t>;
    sycl::local_accessor<RowIndex, 1> rows(direct_value ? 2 * Cells : Cells, handler);
    sycl::local_accessor<int, 1> bad_head(16, handler);
#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST) && !defined(STRATA_QSA_ORDERED_EXP_ONLY)
    const auto submit = [&](auto body) {
      const auto range = sycl::nd_range<1>(size_t(queries) * 2 * Workgroup, Workgroup);
      if constexpr (OrderedExp && !CaptureState) {
        using Attention = std::conditional_t<direct_value, QsaOrderedExpQ8JitAttention, QsaOrderedExpJitAttention>;
        handler.parallel_for<Attention>(range, body);
      } else
        handler.parallel_for(range, body);
    };
    submit([=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(Subgroup)]] {
#else
    handler.parallel_for(sycl::nd_range<1>(size_t(queries) * 2 * Workgroup, Workgroup),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(Subgroup)]] {
#endif
      auto qtile = sycl::address_space_cast<sycl::access::address_space::local_space,
          sycl::access::decorated::no>(qstorage[0].values);
      auto kv = sycl::address_space_cast<sycl::access::address_space::local_space,
          sycl::access::decorated::no>(kvstorage[0].values);
      if constexpr (CacheQueries) qtile = kv;
      auto probability = sycl::address_space_cast<sycl::access::address_space::local_space,
          sycl::access::decorated::no>(pstorage[0].values);
      const int tid = item.get_local_linear_id();
      const auto sg = item.get_sub_group();
      const int subgroup = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
      const int64_t batch = int64_t(item.get_group_linear_id()) / 2;
      const int kv_head = int(item.get_group_linear_id() % 2);
      const auto *q = query + (batch * 24 + kv_head * Heads) * Dim;
      // All subgroup lanes participate for real and padded head rows alike.
      for (int head = subgroup; head < 16; head += 8) {
        int bad = 0;
        for (int d = lane; d < Dim; d += 16) {
          float value = head < Heads
              ? sycl::bit_cast<float>(uint32_t(q[head * Dim + d]) << 16) : 0.f;
          bad |= !sycl::isfinite(value);
          // Scale and round before Q.K, matching the configured BF16 contract.
          value = value * 0.0625f;
          value = value * 1.4426950408f;
          if constexpr (TilePacked)
            qtile[(d / 16) * 256 + head * 16 + d % 16] = BFloat(value);
          else qtile[head * Dim + d] = BFloat(value);
        }
        bad = sycl::reduce_over_group(sg, bad, sycl::maximum<int>());
        if (!lane) bad_head[head] = bad;
      }
      if (tid < 16) { maximum[tid] = -INFINITY; normalizer[tid] = 0.f; }
      using Acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16>;
      using Left = mx::joint_matrix<sycl::sub_group, BFloat, mx::use::a, 8, 16,
                                    mx::layout::row_major>;
      using Right = mx::joint_matrix<sycl::sub_group, BFloat, mx::use::b, 16, 16,
                                     TilePacked ? mx::layout::ext_intel_packed : mx::layout::row_major>;
      Acc accumulated[4];
      for (int j = 0; j < 4; ++j) mx::joint_matrix_fill(sg, accumulated[j], 0.f);
      // Noncopyable fragments are loaded directly and reused by every QK tile.
      Left cached_query[CacheQueries ? Dim / 16 : 1];
      const int width = steps[batch * kStepCount + kStepWidth];
      const int count = width >= 0 && int64_t(width) <= cap ? width : 0;
      int local_bad = 0, local_live = 0;
      item.barrier(sycl::access::fence_space::local_space);
      if constexpr (CacheQueries) {
        if (subgroup < 4) {
          const int head = (subgroup / 2) * 8;
          for (int d = 0; d < Dim; d += 16)
            mx::joint_matrix_load(sg, cached_query[d / 16], qtile + head * Dim + d, Dim);
        }
        // All Q readers finish before K overwrites their initial shared arena.
        // Uniform group participation includes empty-width cases.
        item.barrier(sycl::access::fence_space::local_space);
      }
      auto publish_rows = [&](int64_t first) {
        if (tid < Cells) {
          int64_t row = -1;
          [[maybe_unused]] int64_t physical_row = -1;
          if (first + tid < count) {
            const int64_t cell = ids[batch * cap + first + tid];
            const int64_t logical = cell >= 0 ? cell / shape.page_size : -1;
            const int page = logical >= 0 && logical < bounds.logical_pages
                ? pools.page_table[logical] : -1;
            if (cell < live_cells && page >= 0 && page < bounds.physical_pages) {
              const auto offset = cell % shape.page_size;
              row = (logical * 2 + kv_head) * shape.page_size + offset;
              if constexpr (direct_value)
                physical_row = (int64_t(page) * 2 + kv_head) * shape.page_size + offset;
            }
          }
          rows[tid] = static_cast<RowIndex>(row);
          if constexpr (direct_value) rows[Cells + tid] = static_cast<RowIndex>(physical_row);
          if (row >= 0) local_bad |= packed.bad_rows[row];
        }
      };
      for (int64_t first = 0; first < count; first += Cells) {
        publish_rows(first);
        item.barrier(sycl::access::fence_space::local_space);
        if constexpr (VectorK4) {
          for (int i = tid; i < Cells * (Dim / 4); i += Workgroup) {
            const int cell = i % Cells, d = (i / Cells) * 4;
            const int64_t row = rows[cell];
            sycl::vec<uint16_t, 4> words{uint16_t(0)};
            if (row >= 0) {
              // Typed vec::load needs only alignof(uint16_t), not an
              // eight-byte object or a type-punned uint64_t pointer.
              words.load(0, sycl::address_space_cast<
                  sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(packed.k + row * Dim + d));
            }
            // Retain parallel rows and contiguous cell stores within a
            // subgroup. Each of the 8192 local destinations has one writer.
            for (int j = 0; j < 4; ++j)
              kv[(d + j) * Cells + cell] = sycl::bit_cast<BFloat>(uint16_t(words[j]));
          }
        } else {
          for (int i = tid; i < Cells * Dim; i += Workgroup) {
            const int cell = i % Cells, d = i / Cells;
            const int64_t row = rows[cell];
            const uint16_t bits = row >= 0 ? packed.k[row * Dim + d] : uint16_t(0);
            if constexpr (TilePacked)
              kv[((d / 16) * 2 + cell / 16) * 256 + (d % 16 / 2) * 32 +
                 (cell % 16) * 2 + d % 2] = sycl::bit_cast<BFloat>(bits);
            else kv[i] = sycl::bit_cast<BFloat>(bits);
          }
        }
        if (tid < Cells) local_live |= rows[tid] >= 0;
        item.barrier(sycl::access::fence_space::local_space);
        if (subgroup < 4) {
          const int head = (subgroup / 2) * 8, cell = (subgroup % 2) * 16;
          Acc product; Left a; Right b;
          mx::joint_matrix_fill(sg, product, 0.f);
          for (int d = 0; d < Dim; d += 16) {
            if constexpr (TilePacked) {
              mx::joint_matrix_load(sg, a, qtile + (d / 16) * 256 + head * 16, 16);
              mx::joint_matrix_load(sg, b, kv + ((d / 16) * 2 + cell / 16) * 256, 32);
            } else {
              if constexpr (!CacheQueries)
                mx::joint_matrix_load(sg, a, qtile + head * Dim + d, Dim);
              mx::joint_matrix_load(sg, b, kv + d * Cells + cell, Cells);
            }
            if constexpr (CacheQueries)
              mx::joint_matrix_mad(sg, product, cached_query[d / 16], b, product);
            else mx::joint_matrix_mad(sg, product, a, b, product);
          }
          mi::joint_matrix_apply(sg, product, [=](float &value, size_t r, size_t c) {
            scores[(head + r) * ScoreStride + cell + c] = value;
          });
        }
        item.barrier(sycl::access::fence_space::local_space);
        if constexpr (SubgroupSoftmax || OrderedExp) {
          // Each SIMD16 subgroup owns two head rows. Every lane participates,
          // including missing cells and padded heads; FP32 state stays local.
          for (int h = subgroup; h < 16; h += 8) {
            const int c0 = lane, c1 = lane + 16;
            const float s0 = scores[h * ScoreStride + c0];
            const float s1 = scores[h * ScoreStride + c1];
            const bool row0 = rows[c0] >= 0, row1 = rows[c1] >= 0;
            const bool valid0 = row0 && sycl::isfinite(s0);
            const bool valid1 = row1 && sycl::isfinite(s1);
            const int bad = (row0 && !valid0) || (row1 && !valid1);
            const int score_bad = sycl::reduce_over_group(sg, bad, sycl::maximum<int>());
            const float lane_max = sycl::fmax(valid0 ? s0 : -INFINITY,
                                             valid1 ? s1 : -INFINITY);
            const float tile_max = sycl::reduce_over_group(sg, lane_max, sycl::maximum<float>());
            const float prior = !lane ? maximum[h] : -INFINITY;
            const float old_m = sycl::group_broadcast(sg, prior, 0);
            const float m = sycl::fmax(old_m, tile_max);
            const float p0 = valid0 ? sycl::exp2(s0 - m) : 0.f;
            const float p1 = valid1 ? sycl::exp2(s1 - m) : 0.f;
            float sum = 0.f;
            if constexpr (OrderedExp) {
              // Every lane executes every exchange with a uniform source ID.
              // Lane0 alone adds c=0..31 in the original ascending FP32 order.
              // Keeping p0/p1 in FP32 precedes the BF16 probability store.
              for (int c = 0; c < Cells; ++c) {
                const float p = sycl::select_from_group(sg, c < 16 ? p0 : p1, c % 16);
                if (!lane) sum += p;
              }
            } else sum = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
            probability[h * Cells + c0] = BFloat(p0);
            probability[h * Cells + c1] = BFloat(p1);
            if (!lane) {
              const float old_norm = normalizer[h];
              const float a = old_norm > 0.f ? sycl::exp2(old_m - m) : 0.f;
              bad_head[h] |= score_bad;
              maximum[h] = m; alpha[h] = a;
              normalizer[h] = sycl::fma(old_norm, a, sum);
              if constexpr (CaptureState) {
                if (batch == probe.query && kv_head == probe.kv_head && h == probe.head) {
                  const size_t at = size_t(first / Cells) * 4;
                  probe.states[at] = m; probe.states[at + 1] = a;
                  probe.states[at + 2] = normalizer[h]; probe.states[at + 3] = sum;
                }
              }
            }
          }
        } else if (tid < 16) {
          float m = maximum[tid];
          for (int c = 0; c < Cells; ++c) if (rows[c] >= 0) {
            const float score = scores[tid * ScoreStride + c];
            bad_head[tid] |= !sycl::isfinite(score);
            if (sycl::isfinite(score)) m = sycl::fmax(m, score);
          }
          const float a = normalizer[tid] > 0.f ? sycl::exp2(maximum[tid] - m) : 0.f;
          float sum = 0.f;
          for (int c = 0; c < Cells; ++c) {
            const float score = scores[tid * ScoreStride + c];
            const float p = rows[c] >= 0 && sycl::isfinite(score)
                ? sycl::exp2(score - m) : 0.f;
            sum += p;
            if constexpr (TilePacked)
              probability[(c / 16) * 256 + tid * 16 + c % 16] = BFloat(p);
            else probability[tid * Cells + c] = BFloat(p);
          }
          maximum[tid] = m; alpha[tid] = a;
          normalizer[tid] = sycl::fma(normalizer[tid], a, sum);
          if constexpr (CaptureState) {
            if (batch == probe.query && kv_head == probe.kv_head && tid == probe.head) {
              const size_t at = size_t(first / Cells) * 4;
              probe.states[at] = m; probe.states[at + 1] = a;
              probe.states[at + 2] = normalizer[tid]; probe.states[at + 3] = sum;
            }
          }
        }
        if constexpr (direct_value) {
          static_assert(sizeof(sycl::half) == sizeof(uint16_t) &&
                        std::is_trivially_copyable_v<sycl::half>);
          static_assert(Subgroup * 4 == 64 && Dim % 64 == 0 &&
                        Workgroup % Subgroup == 0 && (Cells * (Dim / 4)) % Workgroup == 0);
          const int value_tid = subgroup * Subgroup + lane;
          for (int i = value_tid; i < Cells * (Dim / 4); i += Workgroup) {
            const int cell = i / (Dim / 4), d = (i % (Dim / 4)) * 4;
            const int64_t row = rows[Cells + cell];
            sycl::vec<int8_t, 4> codes{int8_t(0)};
            float scale = 0.f;
            if (row >= 0) {
              codes.load(0, sycl::address_space_cast<
                  sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(pools.v_q + row * Dim + d));
              const uint16_t bits = pools.v_scale[row * 4 + d / 64];
              scale = float(sycl::bit_cast<sycl::half>(bits));
            }
            for (int j = 0; j < 4; ++j)
              kv[cell * Dim + d + j] = BFloat(float(int8_t(codes[j])) * scale);
          }
        } else if constexpr (VectorV4) {
          for (int i = tid; i < Cells * (Dim / 4); i += Workgroup) {
            const int cell = i / (Dim / 4), d = (i % (Dim / 4)) * 4;
            const int64_t row = rows[cell];
            sycl::vec<uint16_t, 4> words{uint16_t(0)};
            if (row >= 0)
              words.load(0, sycl::address_space_cast<
                  sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(packed.v + row * Dim + d));
            // Each vector stays inside one256-value logical row, including
            // tails/missing cells. Typed load keeps the existing align2
            // contract; scalar BF16 stores retain one writer per SLM element.
            for (int j = 0; j < 4; ++j)
              kv[cell * Dim + d + j] = sycl::bit_cast<BFloat>(uint16_t(words[j]));
          }
        } else {
          for (int i = tid; i < Cells * Dim; i += Workgroup) {
            const int cell = i / Dim, d = i % Dim;
            const int64_t row = rows[cell];
            const uint16_t bits = row >= 0 ? packed.v[row * Dim + d] : uint16_t(0);
            if constexpr (TilePacked)
              kv[((cell / 16) * 16 + d / 16) * 256 + (cell % 16 / 2) * 32 +
                 (d % 16) * 2 + cell % 2] = sycl::bit_cast<BFloat>(bits);
            else kv[i] = sycl::bit_cast<BFloat>(bits);
          }
        }
        item.barrier(sycl::access::fence_space::local_space);
        const int head = (subgroup / 4) * 8, dim_base = (subgroup % 4) * 64;
        for (int j = 0; j < 4; ++j) {
          Left a; Right b;
          mi::joint_matrix_apply(sg, accumulated[j], [=](float &v, size_t r, size_t) {
            v *= alpha[head + r];
          });
          for (int c = 0; c < Cells; c += 16) {
            if constexpr (TilePacked) {
              mx::joint_matrix_load(sg, a, probability + (c / 16) * 256 + head * 16, 16);
              mx::joint_matrix_load(sg, b, kv + ((c / 16) * 16 + dim_base / 16 + j) * 256, 32);
            } else {
              mx::joint_matrix_load(sg, a, probability + head * Cells + c, Cells);
              mx::joint_matrix_load(sg, b, kv + c * Dim + dim_base + j * 16, Dim);
            }
            mx::joint_matrix_mad(sg, accumulated[j], a, b, accumulated[j]);
          }
        }
        item.barrier(sycl::access::fence_space::local_space);
      }
      const bool invalid_scales = sycl::any_of_group(item.get_group(), local_bad != 0);
      const bool any_live = sycl::any_of_group(item.get_group(), local_live != 0);
      const int head = (subgroup / 4) * 8, dim_base = (subgroup % 4) * 64;
      for (int j = 0; j < 4; ++j)
        mi::joint_matrix_apply(sg, accumulated[j], [=](float &value, size_t r, size_t c) {
          const int h = head + int(r);
          if (h >= Heads) return;
          uint16_t result = 0;
          if (any_live && (bad_head[h] || invalid_scales)) result = 0x7fc0;
          else if (normalizer[h] > 0.f)
            result = sycl::bit_cast<uint16_t>(BFloat(value / normalizer[h]));
          output[(batch * 24 + kv_head * Heads + h) * Dim + dim_base + j * 16 + c] = result;
        });
    });
  });
  sycl_backend::finish(stream, event);
  return true;
}
#ifdef STRATA_QSA_ORDERED_EXP_ONLY
} // namespace prefill_aot_image
#endif

#ifndef STRATA_QSA_ORDERED_EXP_ONLY
bool qsa_bf16_prefix_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells>(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, stream);
}
bool qsa_bf16_prefix_optimized_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1>(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, stream);
}
bool qsa_bf16_prefix_qcache_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, false, false, true>(query, pools, ids, steps,
      cap, shape, output, queries, bounds, live_cells, scratch, stream);
}
bool qsa_bf16_prefix_kvec4_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, false, false, true, true>(query, pools, ids,
      steps, cap, shape, output, queries, bounds, live_cells, scratch, stream);
}
bool qsa_bf16_prefix_kvvec4_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, false, false, true, true, true>(query,
      pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream);
}
#endif

#if defined(STRATA_QSA_ORDERED_EXP_ONLY)
bool prefill_qsa_bf16_ordered_exp_aot_suffix(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, int64_t retained_pages, void *stream) {
  return prefill_aot_image::prefix_batch_impl<Cells + 1, false, false, true, true, true, true>(query,
      pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream, {}, retained_pages);
}
#else
#ifdef STRATA_QSA_ORDERED_EXP_EXTERNAL
bool prefill_qsa_bf16_ordered_exp_aot_suffix(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, int64_t retained_pages, void *stream);
#endif

bool prefill_qsa_bf16_ordered_exp_selects_aot() {
#ifdef STRATA_QSA_ORDERED_EXP_EXTERNAL
  static const bool enabled = [] {
    const char *value = std::getenv("STRATA_SYCL_PREFILL_QSA_AOT");
    if (!value || std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRATA_SYCL_PREFILL_QSA_AOT must be 0 or 1");
  }();
  return enabled;
#else
  return false;
#endif
}

// Parallel exponentials with an order-preserving scalar FP32 gather-sum.
bool qsa_bf16_prefix_ordered_exp_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefill_qsa_bf16_ordered_exp_suffix(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, 0, stream);
}
bool prefill_qsa_bf16_ordered_exp_suffix(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, int64_t retained_pages, void *stream) {
#ifdef STRATA_QSA_ORDERED_EXP_EXTERNAL
  if (prefill_qsa_bf16_ordered_exp_selects_aot())
    return prefill_qsa_bf16_ordered_exp_aot_suffix(query, pools, ids, steps, cap, shape,
        output, queries, bounds, live_cells, scratch, retained_pages, stream);
#endif
  return prefix_batch_impl<Cells + 1, false, false, true, true, true, true>(query,
      pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream, {}, retained_pages);
}
bool prefill_qsa_ordered_exp_q8_value_suffix(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, int64_t retained_pages,
    PrefillQ8ValueScratch storage, void *stream) {
  return prefix_batch_impl<Cells + 1, false, false, true, true, true, true, false,
      PrefillValueSource::Direct>(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, stream, {}, retained_pages, storage);
}
#endif

#ifndef STRATA_QSA_ORDERED_EXP_ONLY
bool qsa_bf16_prefix_state_probe_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch,
    bool ordered_exp, const QsaPrefixStateProbe &probe, void *stream) {
  if (ordered_exp)
    return prefix_batch_impl<Cells + 1, false, false, true, true, true, true, true>(query,
        pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream, probe);
  return prefix_batch_impl<Cells + 1, false, false, true, true, true, false, true>(query,
      pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream, probe);
}
// FP32 subgroup max/sum; current score33 row-major operands and state layout.
bool qsa_bf16_prefix_subgroup_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, false, true>(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, stream);
}
// Existing subgroup reduction with independently qualified operand staging.
bool qsa_bf16_prefix_cached_subgroup_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, false, true, true, true, true>(query,
      pools, ids, steps, cap, shape, output, queries, bounds, live_cells, scratch, stream);
}
// Dense16 A tiles and BF16 pair-packed B tiles; same numerical contract.
bool qsa_bf16_prefix_tilepack_batch(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *ids, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, void *stream) {
  return prefix_batch_impl<Cells + 1, true>(query, pools, ids, steps, cap, shape,
      output, queries, bounds, live_cells, scratch, stream);
}
#endif
} // namespace strata::kernels
