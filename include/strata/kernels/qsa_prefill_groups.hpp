// Strata long-prefill selection. Each selected four-cell block contributes its first cells.
#pragma once

#include "strata/kernels/qsa_bf16_prefix.hpp"
#include <cstdint>

namespace strata::kernels::qsa_prefill_groups {

// Reserve the original explicit-ID extent during the first model comparison.
constexpr bool supports_capacity(int64_t capacity) {
  return capacity >= 3 && capacity <= 262144;
}

constexpr uint32_t row_words(uint32_t capacity) {
  return 1 + (capacity + 6) / 4;
}

// At most one internal block is cut by the rank budget. The physical tail
// can also be short, but no selected block follows it.
inline uint32_t emit(int32_t *row, uint32_t offset, uint32_t block,
                     uint32_t take, bool physical_tail) {
  row[1 + (offset + 3) / 4] = int32_t(block);
  return take < 4 && !physical_tail ? ((offset + take) << 2) | (4 - take) : 0;
}

inline uint32_t cell(const int32_t *row, uint32_t rank) {
  const auto cut = uint32_t(row[0]);
  const uint32_t slot = rank + (rank >= (cut >> 2) ? cut & 3u : 0u);
  return uint32_t(row[1 + slot / 4]) * 4 + slot % 4;
}

} // namespace strata::kernels::qsa_prefill_groups

#if defined(STRATA_ENABLE_SYCL)
namespace strata::kernels {

bool prefill_qsa_grouped_selection_supported(int64_t cap, const QsaShapes &shape);
void prefill_qsa_select_grouped_ids(const float *scores, const int32_t *steps,
    int64_t queries, int64_t blocks, int64_t cap, const QsaShapes &shape,
    int32_t *groups, void *stream, int64_t active);

// Pair with the grouped selector on the same checked in-order queue. Both
// entrypoints still validate the original explicit-ID allocation extent.
bool prefill_qsa_attend_grouped_ids(const uint16_t *query, const QsaAttnPools &pools,
    const int32_t *groups, const int32_t *steps, int64_t cap, const QsaShapes &shape,
    uint16_t *output, int64_t queries, const QsaPromptBf16Bounds &bounds,
    int64_t live_cells, const QsaBf16PackedScratch &scratch, int64_t retained_pages, void *stream);

} // namespace strata::kernels
#endif
