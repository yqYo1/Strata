#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_prefill_groups.hpp"
#include "strata/sycl/launch.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
using namespace sycl_backend;
int64_t validate(int64_t nq, int64_t blocks, int64_t active,
                 const QsaShapes &s) {
  if (nq <= 0 || nq > 65535 || blocks <= 0 || blocks > INT_MAX ||
      s.idx_dim != 128 || s.idx_n_head != 4 || s.idx_block != 4 ||
      s.idx_top_k < 0 || s.idx_top_k > INT_MAX - 3 ||
      (active != -1 && (active <= 0 || active > blocks)))
    throw std::invalid_argument("invalid SYCL block indexer geometry/capacity");
  return active == -1 ? blocks : active;
}
uint32_t order(float value) {
  uint32_t b = sycl::bit_cast<uint32_t>(value);
  if ((b & 0x7fffffffu) > 0x7f800000u)
    return 0;
  if ((b & 0x7fffffffu) == 0)
    b = 0;
  return b & 0x80000000u ? ~b : b | 0x80000000u;
}
// Independently qualified register-only query reuse. Keep the lane-local
// four-term sums, five XOR collectives and four-head accumulation unchanged.
// One WG is one SG32; every conditional around a collective is SG-uniform.
template <int Tile>
sycl::event submit_scores_querytile(sycl::queue &queue, const float *pooled,
                                    const float *dead, const float *query,
                                    const int32_t *steps, int64_t nq,
                                    int64_t blocks, float *scores,
                                    int64_t active) {
  return queue.parallel_for(
      sycl::nd_range<1>(size_t(((nq + Tile - 1) / Tile) * active) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t q0 = (it.get_group_linear_id() / active) * Tile,
                      b = it.get_group_linear_id() % active;
        const int lane = it.get_local_linear_id();
        float common[4];
        for (int d = 0; d < 4; ++d)
          common[d] = pooled[b * 128 + lane * 4 + d];
#pragma unroll
        for (int row = 0; row < Tile; ++row) {
          const int64_t qi = q0 + row;
          if (qi >= nq)
            continue;
          const auto st = steps + qi * kStepCount;
          const int64_t n = st[kStepNKv], nb = st[kStepNBid];
          if (n < 0 || nb != n / 4 || nb >= active || b > nb)
            continue;
          float key[4];
          for (int d = 0; d < 4; ++d)
            key[d] = b == nb ? dead[lane * 4 + d] : common[d];
          const float *q = query + qi * 512;
          float total = 0;
          for (int h = 0; h < 4; ++h) {
            float dot = key[0] * q[h * 128 + lane * 4];
            for (int d = 1; d < 4; ++d)
              dot += key[d] * q[h * 128 + lane * 4 + d];
            for (int off = 16; off; off /= 2)
              dot += sycl::permute_group_by_xor(it.get_sub_group(), dot, off);
            total += dot > 0 ? dot : 0.f;
          }
          if (lane == 0) {
            if (b == nb && n % 4)
              total += 1e9f;
            scores[qi * blocks + b] = total;
          }
        }
      });
}

int prefill_score_query_tile() {
  static const int tile = [] {
    const char *value = std::getenv("STRATA_SYCL_SCORE_QUERY_TILE");
    if (!value)
      return 0;
    if ((value[0] != '0' && value[0] != '8') || value[1] != '\0')
      throw std::invalid_argument("STRATA_SYCL_SCORE_QUERY_TILE must be 0 or 8");
    const int selected = value[0] == '8' ? 8 : 0;
    std::fprintf(stderr, "strata QSA score prefill: query_tile=%d\n", selected);
    return selected;
  }();
  return tile;
}

// The root sum tree is unchanged: original lanes l,l+8,l+16,l+24
// combine as (p0+p2)+(p1+p3), then XOR4/2/1 inside each eight-lane head.
// All control flow containing a subgroup collective is subgroup-uniform.
template <int Tile>
sycl::event submit_scores_headparallel(sycl::queue &queue, const float *pooled,
                                     const float *dead, const float *query,
                                     const int32_t *steps, int64_t nq,
                                     int64_t blocks, float *scores,
                                     int64_t active) {
  return queue.parallel_for(
      sycl::nd_range<1>(size_t(((nq + Tile - 1) / Tile) * active) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t q0 = (it.get_group_linear_id() / active) * Tile;
        const int64_t b = it.get_group_linear_id() % active;
        const int lane = it.get_local_linear_id(), head = lane / 8, l = lane % 8;
        float common[4][4];
        for (int j = 0; j < 4; ++j)
          for (int d = 0; d < 4; ++d)
            common[j][d] = pooled[b * 128 + (l + j * 8) * 4 + d];
#pragma unroll
        for (int row = 0; row < Tile; ++row) {
          const int64_t qi = q0 + row;
          if (qi >= nq) continue;
          const auto st = steps + qi * kStepCount;
          const int64_t n = st[kStepNKv], nb = st[kStepNBid];
          if (n < 0 || nb != n / 4 || nb >= active || b > nb) continue;
          const float *q = query + qi * 512 + head * 128;
          float part[4];
          for (int j = 0; j < 4; ++j) {
            const int base = (l + j * 8) * 4;
            const float a = b == nb ? dead[base] : common[j][0];
            part[j] = a * q[base];
            for (int d = 1; d < 4; ++d) {
              const float k = b == nb ? dead[base + d] : common[j][d];
              part[j] += k * q[base + d];
            }
          }
          float dot = (part[0] + part[2]) + (part[1] + part[3]);
          for (int off = 4; off; off /= 2)
            dot += sycl::permute_group_by_xor(it.get_sub_group(), dot, off);
          float total = 0;
          for (int h = 0; h < 4; ++h) {
            const float hd = sycl::select_from_group(it.get_sub_group(), dot, h * 8);
            total += hd > 0 ? hd : 0.f;
          }
          if (lane == 0) {
            if (b == nb && n % 4) total += 1e9f;
            scores[qi * blocks + b] = total;
          }
        }
      });
}

bool prefill_score_head_parallel() {
  static const bool enabled = [] {
    const char *value = std::getenv("STRATA_SYCL_SCORE_HEAD_PARALLEL");
    if (!value) return false;
    if ((value[0] != '0' && value[0] != '1') || value[1] != '\0')
      throw std::invalid_argument("STRATA_SYCL_SCORE_HEAD_PARALLEL must be 0 or 1");
    if (value[0] == '0') return false;
    std::fprintf(stderr, "strata QSA score prefill: head_parallel=1\n");
    return true;
  }();
  return enabled;
}

template <int Mapping, bool GroupedIds = false>
sycl::event submit_topk(sycl::queue &queue, const float *scores,
                        const int32_t *steps, int64_t nq, int64_t blocks,
                        int64_t cap, int32_t *ids, int64_t launched) {
  return queue.parallel_for(
      sycl::nd_range<1>(size_t(nq) * 256, 256), [=](sycl::nd_item<1> it) {
        const int64_t qi = it.get_group_linear_id();
        const auto st = steps + qi * kStepCount;
        const int64_t n = st[kStepNKv], nb = st[kStepNBid],
                      width = st[kStepWidth];
        if (n < 0 || nb != n / 4 || nb >= launched || width < 0 ||
            width > cap || width > n)
          return;
        const int t = it.get_local_linear_id();
        const int64_t stride = GroupedIds ? qsa_prefill_groups::row_words(uint32_t(cap)) : cap;
        auto out = ids + qi * stride;
        if (n == width) {
          if constexpr (GroupedIds) {
            if (n > 0 && t == 0) out[0] = 0;
            for (int64_t block = t; 4 * block < n; block += 256)
              out[1 + block] = int32_t(block);
          } else {
            for (int64_t j = t; j < n; j += 256)
              out[j] = int32_t(j);
          }
          return;
        }
        if (!width)
          return;
        const auto sc = scores + qi * blocks;
        const int64_t chunk = (nb + 1 + 255) / 256, lo = t * chunk,
                      hi = sycl::min(nb + 1, lo + chunk);
        auto weight = [=](int64_t b) { return b < nb ? 4 : int(n % 4); };
        uint32_t threshold = 0;
        if constexpr (Mapping == 1) {
          // Rank is in cells, including the partial final block. All counts
          // are subsets of nonnegative int32 n, hence fit int without adding
          // a physical-context restriction to the existing API.
          int rank = int(width);
          uint32_t mask = 0;
          for (int shift = 28; shift >= 0; shift -= 4) {
            int histogram[16] = {};
            // Every round loads every key before checking the prefix.
            for (int64_t b = lo; b < hi; ++b) {
              const uint32_t key = order(sc[b]);
              if ((key & mask) == threshold)
                histogram[(key >> shift) & 15u] += weight(b);
            }
            for (int digit = 0; digit < 16; ++digit)
              histogram[digit] = sycl::reduce_over_group(
                  it.get_group(), histogram[digit], sycl::plus<int>());
            int digit = 15;
            while (digit > 0 && rank > histogram[digit]) {
              rank -= histogram[digit];
              --digit;
            }
            threshold |= uint32_t(digit) << shift;
            mask |= 15u << shift;
          }
        } else {
          for (int bit = 31; bit >= 0; --bit) {
            const uint32_t candidate = threshold | (1u << bit);
            int count = 0;
            // Count partition is independent of the final ordered emission.
            for (int64_t b = Mapping == 2 ? int64_t(t) : lo;
                 b < (Mapping == 2 ? nb + 1 : hi); b += Mapping == 2 ? 256 : 1)
              if (order(sc[b]) >= candidate)
                count += weight(b);
            if (sycl::reduce_over_group(it.get_group(), count,
                                        sycl::plus<int>()) >= width)
              threshold = candidate;
          }
        }
        int gt = 0, eq = 0;
        for (int64_t b = lo; b < hi; ++b) {
          const auto k = order(sc[b]);
          if (k > threshold)
            gt += weight(b);
          if (k == threshold)
            eq += weight(b);
        }
        const int budget =
            int(width) -
            sycl::reduce_over_group(it.get_group(), gt, sycl::plus<int>());
        const int eqstart = sycl::exclusive_scan_over_group(it.get_group(), eq,
                                                            sycl::plus<int>());
        const int chosen = gt + sycl::min(eq, sycl::max(0, budget - eqstart));
        int offset = sycl::exclusive_scan_over_group(it.get_group(), chosen,
                                                     sycl::plus<int>());
        int eqrank = eqstart;
        uint32_t cut = 0;
        for (int64_t b = lo; b < hi; ++b) {
          const auto k = order(sc[b]);
          int take = k > threshold ? weight(b) : 0;
          if (k == threshold) {
            take = sycl::min(weight(b), sycl::max(0, budget - eqrank));
            eqrank += weight(b);
          }
          if constexpr (GroupedIds) {
            if (take > 0) {
              cut |= qsa_prefill_groups::emit(out, uint32_t(offset), uint32_t(b), uint32_t(take), b == nb);
              offset += take;
            }
          } else {
            for (int j = 0; j < take; ++j)
              out[offset++] = int32_t(b * 4 + j);
          }
        }
        if constexpr (GroupedIds) {
          const uint32_t header = sycl::reduce_over_group(it.get_group(), cut, sycl::bit_or<uint32_t>());
          if (t == 0) out[0] = int32_t(header);
        }
      });
}

int64_t validate_topk(const float *scores, const int32_t *steps, int64_t nq,
                      int64_t blocks, int64_t cap, const QsaShapes &s,
                      int32_t *ids, int64_t active) {
  const int64_t launched = validate(nq, blocks, active, s);
  if (cap <= 0 || cap > INT_MAX)
    throw std::invalid_argument("invalid SYCL block selection capacity");
  validate_spans({{ids, checked_count(nq, cap) * 4}},
                 {{scores, checked_count(nq, blocks) * 4},
                  {steps, checked_count(nq, kStepCount) * 4}});
  return launched;
}

int prefill_selection_mapping() {
  // Dedicated layer-major prefill only, default off. Set before exec; environment must
  // remain immutable once runtime/provider initialization starts.
  static const int mapping = [] {
    const char *r = std::getenv("STRATA_SYCL_SELECT_RADIX4");
    const char *c = std::getenv("STRATA_SYCL_SELECT_CYCLIC");
    const bool radix = r && r[0] == '1' && r[1] == '\0';
    const bool cyclic = c && c[0] == '1' && c[1] == '\0';
    if (radix && cyclic)
      throw std::invalid_argument("select radix4 and cyclic are separate experiment arms");
    return cyclic ? 2 : radix ? 1 : 0;
  }();
  return mapping;
}
} // namespace
void qsa_block_scores(const float *pooled, const float *dead,
                      const float *query, const int32_t *steps, int64_t nq,
                      int64_t blocks, const QsaShapes &s, float *scores,
                      void *stream, int64_t active) {
  const int64_t launched = validate(nq, blocks, active, s);
  validate_spans({{scores, checked_count(nq, blocks) * 4}},
                 {{pooled, checked_count(blocks, 128) * 4},
                  {dead, 512},
                  {query, checked_count(nq, 512) * 4},
                  {steps, checked_count(nq, kStepCount) * 4}});
  auto event = queue_for(stream).parallel_for(
      sycl::nd_range<1>(size_t(nq * launched) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t qi = it.get_group_linear_id() / launched,
                      b = it.get_group_linear_id() % launched;
        const auto st = steps + qi * kStepCount;
        const int64_t n = st[kStepNKv], nb = st[kStepNBid];
        if (n < 0 || nb != n / 4 || nb >= launched || b > nb)
          return;
        const int lane = it.get_local_linear_id();
        const float *key = b == nb ? dead : pooled + b * 128;
        const float *q = query + qi * 512;
        float total = 0;
        for (int h = 0; h < 4; ++h) {
          float dot = key[lane * 4] * q[h * 128 + lane * 4];
          for (int d = 1; d < 4; ++d)
            dot += key[lane * 4 + d] * q[h * 128 + lane * 4 + d];
          for (int off = 16; off; off /= 2)
            dot += sycl::permute_group_by_xor(it.get_sub_group(), dot, off);
          total += dot > 0 ? dot : 0.f;
        }
        if (lane == 0) {
          if (b == nb && n % 4)
            total += 1e9f;
          scores[qi * blocks + b] = total;
        }
      });
  finish(stream, event);
}
void qsa_block_scores_decode_grid(const float *pooled, const float *dead,
                                  const float *query, const int32_t *steps,
                                  int64_t nq, int64_t blocks,
                                  const QsaShapes &s, float *scores,
                                  void *stream) {
  const int64_t launched = validate(nq, blocks, -1, s);
  validate_spans({{scores, checked_count(nq, blocks) * 4}},
                 {{pooled, checked_count(blocks, 128) * 4},
                  {dead, 512},
                  {query, checked_count(nq, 512) * 4},
                  {steps, checked_count(nq, kStepCount) * 4}});
  constexpr int64_t grid_limit = 4096;
  const int64_t grid = launched < grid_limit ? launched : grid_limit;
  auto event = queue_for(stream).parallel_for(
      sycl::nd_range<1>(size_t(nq * grid) * 32, 32),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t qi = it.get_group_linear_id() / grid,
                      first = it.get_group_linear_id() % grid;
        const auto st = steps + qi * kStepCount;
        const int64_t n = st[kStepNKv], nb = st[kStepNBid];
        if (n < 0 || nb != n / 4 || nb >= launched)
          return;
        const int lane = it.get_local_linear_id();
        // All lanes in the subgroup read the same step and visit the same blocks.
        for (int64_t b = first; b <= nb; b += grid) {
          const float *key = b == nb ? dead : pooled + b * 128;
          const float *q = query + qi * 512;
          float total = 0;
          for (int h = 0; h < 4; ++h) {
            float dot = key[lane * 4] * q[h * 128 + lane * 4];
            for (int d = 1; d < 4; ++d)
              dot += key[lane * 4 + d] * q[h * 128 + lane * 4 + d];
            for (int off = 16; off; off /= 2)
              dot += sycl::permute_group_by_xor(it.get_sub_group(), dot, off);
            total += dot > 0 ? dot : 0.f;
          }
          if (lane == 0) {
            if (b == nb && n % 4)
              total += 1e9f;
            scores[qi * blocks + b] = total;
          }
        }
      });
  finish(stream, event);
}

void qsa_block_scores_prefill(const float *pooled, const float *dead,
                              const float *query, const int32_t *steps,
                              int64_t nq, int64_t blocks, const QsaShapes &s,
                              float *scores, void *stream, int64_t active) {
  const int tile = prefill_score_query_tile();
  const bool parallel_heads = prefill_score_head_parallel();
  if (parallel_heads && tile != 8)
    throw std::invalid_argument("head-parallel QSA scoring requires query tile 8");
  if (!tile) {
    qsa_block_scores(pooled, dead, query, steps, nq, blocks, s, scores,
                     stream, active);
    return;
  }
  const int64_t launched = validate(nq, blocks, active, s);
  validate_spans({{scores, checked_count(nq, blocks) * 4}},
                 {{pooled, checked_count(blocks, 128) * 4}, {dead, 512},
                  {query, checked_count(nq, 512) * 4},
                  {steps, checked_count(nq, kStepCount) * 4}});
  auto &queue = queue_for(stream);
  auto event = parallel_heads
      ? submit_scores_headparallel<8>(queue, pooled, dead, query, steps, nq,
                                      blocks, scores, launched)
      : submit_scores_querytile<8>(queue, pooled, dead, query, steps, nq,
                                   blocks, scores, launched);
  finish(stream, event);
}
bool qsa_block_scores_tc(const float *, const float *, const float *,
                         const int32_t *, int64_t, int64_t, const QsaShapes &,
                         float *, void *, int64_t) {
  // The caller's documented fallback is qsa_block_scores. No tensor-core
  // accuracy/performance contract has been established on this backend yet.
  return false;
}
void qsa_block_topk(const float *scores, const int32_t *steps, int64_t nq,
                    int64_t blocks, int64_t cap, const QsaShapes &s,
                    int32_t *ids, void *stream, int64_t active) {
  const int64_t launched = validate_topk(scores, steps, nq, blocks, cap, s, ids, active);
  auto &queue = queue_for(stream);
  const auto event = submit_topk<0>(queue, scores, steps, nq, blocks, cap, ids, launched);
  finish(stream, event);
}
void qsa_block_topk_prefill(const float *scores, const int32_t *steps, int64_t nq,
                    int64_t blocks, int64_t cap, const QsaShapes &s,
                    int32_t *ids, void *stream, int64_t active) {
  const int64_t launched = validate_topk(scores, steps, nq, blocks, cap, s, ids, active);
  auto &queue = queue_for(stream);
  const int mapping = prefill_selection_mapping();
  const auto event = mapping == 2
      ? submit_topk<2>(queue, scores, steps, nq, blocks, cap, ids, launched)
      : mapping == 1 ? submit_topk<1>(queue, scores, steps, nq, blocks, cap, ids, launched)
                     : submit_topk<0>(queue, scores, steps, nq, blocks, cap, ids, launched);
  finish(stream, event);
}
bool prefill_qsa_grouped_selection_supported(int64_t cap, const QsaShapes &shape) {
  return shape.idx_block == 4 && shape.page_size == 4 && qsa_prefill_groups::supports_capacity(cap) &&
         prefill_selection_mapping() == 1;
}
void prefill_qsa_select_grouped_ids(const float *scores, const int32_t *steps,
    int64_t queries, int64_t blocks, int64_t cap, const QsaShapes &shape,
    int32_t *groups, void *stream, int64_t active) {
  if (!prefill_qsa_grouped_selection_supported(cap, shape))
    throw std::invalid_argument("grouped prefill QSA requires four-cell pages and the radix4 selector");
  const auto launched = validate_topk(scores, steps, queries, blocks, cap, shape, groups, active);
  auto &queue = queue_for(stream);
  validate_device_span(groups, checked_count(queries, cap) * sizeof(*groups), queue);
  validate_device_span(scores, checked_count(queries, blocks) * sizeof(*scores), queue);
  validate_device_span(steps, checked_count(queries, kStepCount) * sizeof(*steps), queue);
  finish(stream, submit_topk<1, true>(queue, scores, steps, queries, blocks, cap, groups, launched));
}
void qsa_block_topk_ref(const float *scores, const int32_t *steps, int64_t nq,
                        int64_t blocks, int64_t cap, const QsaShapes &s,
                        int32_t *ids, void *stream) {
  qsa_block_topk(scores, steps, nq, blocks, cap, s, ids, stream);
}
} // namespace strata::kernels
