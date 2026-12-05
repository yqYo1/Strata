// Authored for Strata; repository LICENSE (MIT) applies.
// Matched component pairs selected at compile time.
// Wall timing includes admission, prefix refresh, attention and checked drain.
// uploads/readbacks/checks are outside timing. No physical-bandwidth claim.
#include "strata/kernels/qsa_bf16_prefix.hpp"
#include "strata/sycl/runtime.hpp"
#include "strata/sycl/checked_cleanup.hpp"
#if defined(STRATA_QSA_PREFILL_HEAD_MAJOR_COMPONENT) || \
    defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT) || \
    defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT) || \
    defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
#define STRATA_QSA_PREFILL_PAGE4_FIXTURE
#endif
#if defined(STRATA_QSA_PREFILL_PV_COMPONENT) || defined(STRATA_QSA_PREFILL_PAGE4_FIXTURE)
#define STRATA_QSA_COMPARE_EXACT_BITS
#endif
#if defined(STRATA_QSA_PREFILL_PV_COMPONENT)
#include "qsa_prefill_probability.hpp"
#elif defined(STRATA_QSA_PREFILL_HEAD_MAJOR_COMPONENT)
namespace strata::kernels::prefill_head_major {
decltype(strata::kernels::qsa_bf16_prefix_ordered_exp_batch) qsa_bf16_prefix_ordered_exp_batch;
}
#elif defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
namespace strata::kernels::prefill_stage_identity {
decltype(&strata::kernels::qsa_bf16_prefix_ordered_exp_batch) select(
    const QsaAttnPools &, const QsaPromptBf16Bounds &, const int32_t *owned_identity_table);
}
#elif defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
namespace strata::kernels::prefill_key_page {
decltype(strata::kernels::qsa_bf16_prefix_ordered_exp_batch) qsa_bf16_prefix_ordered_exp_batch;
}
#endif
#if defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP)
#include "fullfit_attention_overlap.hpp"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
using namespace strata;
using namespace strata::kernels;
namespace {
#if !defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP) && !defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
#if defined(STRATA_QSA_PREFILL_PV_COMPONENT)
constexpr auto baseline_attention = qsa_bf16_prefix_ordered_exp_batch;
constexpr auto candidate_attention = prefill_probability_reuse::qsa_bf16_prefix_ordered_exp_batch;
constexpr const char *baseline_name = "ordered_exp", *candidate_name = "reuse_probability";
#elif defined(STRATA_QSA_PREFILL_HEAD_MAJOR_COMPONENT)
constexpr auto baseline_attention = qsa_bf16_prefix_ordered_exp_batch;
constexpr auto candidate_attention = prefill_head_major::qsa_bf16_prefix_ordered_exp_batch;
constexpr const char *baseline_name = "ordered_exp", *candidate_name = "head_major";
#elif defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
constexpr auto baseline_attention = qsa_bf16_prefix_ordered_exp_batch;
constexpr const char *baseline_name = "ordered_exp", *candidate_name = "stage_identity";
#elif defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
constexpr auto baseline_attention = qsa_bf16_prefix_ordered_exp_batch;
constexpr auto candidate_attention = prefill_key_page::qsa_bf16_prefix_ordered_exp_batch;
constexpr const char *baseline_name = "ordered_exp", *candidate_name = "key_page";
#elif defined(STRATA_QSA_BENCH_CACHED_SUBGROUP)
constexpr auto baseline_attention=qsa_bf16_prefix_ordered_exp_batch;
constexpr auto candidate_attention=qsa_bf16_prefix_cached_subgroup_batch;
constexpr const char *baseline_name="ordered_exp", *candidate_name="cached_subgroup";
#elif defined(STRATA_QSA_BENCH_ORDERED_EXP)
constexpr auto baseline_attention=qsa_bf16_prefix_kvvec4_batch;
constexpr auto candidate_attention=qsa_bf16_prefix_ordered_exp_batch;
constexpr const char *baseline_name="kvvec4", *candidate_name="ordered_exp";
#else
constexpr auto baseline_attention=qsa_bf16_prefix_kvec4_batch;
constexpr auto candidate_attention=qsa_bf16_prefix_kvvec4_batch;
constexpr const char *baseline_name="kvec4", *candidate_name="kvvec4";
#endif
#endif
std::shared_ptr<sycl_backend::Runtime> rt;
int process_id=0;
void require(bool x,const char *s) { if (!x) throw std::runtime_error(s); }
#if defined(STRATA_QSA_COMPARE_EXACT_BITS)
void check_timer() {
  std::array<int64_t, 10000> intervals{};
  for (auto &ns : intervals) {
    const auto begin = std::chrono::steady_clock::now();
    const auto end = std::chrono::steady_clock::now();
    ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  }
  std::sort(intervals.begin(), intervals.end());
  const double median = (intervals[4999] + intervals[5000]) * 0.5;
  require(intervals.front() >= 0 && median < 1000 && intervals[9899] < 5000, "steady_clock overhead");
  std::cout<<"timer calls=10000 median_ns="<<median<<" p99_ns="<<intervals[9899]<<'\n';
}
#endif
void drain() noexcept {
  sycl_backend::checked_cleanup([] { if (rt) rt->wait(); },[] {},"QSA pitch performance fixture drain");
}
struct Drain { ~Drain() noexcept { drain(); } };
template<class T> struct Buffer {
  sycl_backend::Allocation memory;
  std::vector<T> upload,download;
  explicit Buffer(size_t n):memory(rt,n*sizeof(T),sycl_backend::MemoryKind::Device) {}
  T *data() { return memory.as<T>(); }
  void put(const std::vector<T> &v) {
    require(memory.size()==v.size()*sizeof(T),"upload extent");rt->wait();upload=v;
    rt->wait(rt->compute().memcpy(data(),upload.data(),memory.size()));
  }
  const std::vector<T> &get() {
    rt->wait();download.resize(memory.size()/sizeof(T));
    rt->wait(rt->compute().memcpy(download.data(),data(),memory.size()));return download;
  }
};
uint16_t bf16(float x) {
  const uint32_t b=std::bit_cast<uint32_t>(x);
  return uint16_t((b+0x7fff+((b>>16)&1))>>16);
}
uint16_t half(float x) { return std::bit_cast<uint16_t>(_Float16(x)); }
void gate(bool enabled,const char *phase) {
  if (!enabled) return;
  std::cout<<"QSA_BF16_READY "<<phase<<'\n';require(std::cin.get()=='X',"Main gate token");
}
void run(int cells,int queries,int cap,bool clustered, bool blocks4 = false,
         [[maybe_unused]] bool identity = false, [[maybe_unused]] bool selected_pages = false) {
  const char* pattern = blocks4 ? "blocks4" : clustered ? "clustered" : "gather";
  constexpr int Dim=256,Heads=24,KV=2;
#if defined(STRATA_QSA_PREFILL_PAGE4_FIXTURE)
  const auto Page = static_cast<int>(qsa_real_shapes().page_size);
  require(Page == 4, "expected production KV page size");
#else
  constexpr int Page=16;
#endif
  const int pages=(cells+Page-1)/Page,rows=pages*KV*Page;
  std::vector<int32_t> table(pages),ids(size_t(queries)*cap),steps(size_t(queries)*kStepCount);
  for (int p=0;p<pages;++p) {
#if defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
    table[p]=p;
#else
    table[p]=p%13==5 ? -1 : pages-1-p;
#endif
  }
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
  require(pages >= 6 && cap >= 6, "Q8 V needs distinct page cases and selected cells");
  if (identity) {
    for (int p=0;p<pages;++p) table[p]=p;
  } else {
    table[1]=table[0];
    table[2]=pages;
  }
#endif
#if defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
  const bool boundary_case = cells >= 262143;
  if (boundary_case) {
    require(table.back() == 0, "physical boundary page must be mapped");
    std::swap(table.front(), table.back());
  }
#endif
  std::vector<int8_t> k(size_t(rows)*Dim),v(k.size());
  for (size_t i=0;i<k.size();++i) {
    k[i]=int8_t(int((uint64_t(i)*1664525+1013904223)%255)-127);
    v[i]=int8_t(int((uint64_t(i)*1103515245+12345)%251)-125);
  }
  std::vector<uint16_t> ks(size_t(rows)*4),vs(ks.size()),q(size_t(queries)*Heads*Dim);
  for (size_t i=0;i<ks.size();++i) {
    ks[i]=half(std::ldexp(1.f,-10-int(i%4)));
    vs[i]=half(std::ldexp(i%3 ? 1.f : -1.f,-9-int(i%4)));
  }
  for (size_t i=0;i<q.size();++i) q[i]=bf16(float(int((uint64_t(i)*17+13)%127)-63)*.03125f);
  for (int b=0;b<queries;++b) {
    steps[size_t(b)*kStepCount+kStepPos]=cells-1;
    steps[size_t(b)*kStepCount+kStepNKv]=cells;
    steps[size_t(b)*kStepCount+kStepWidth]=cap;
    for (int c=0;c<cap;++c) {
      int32_t cell=clustered ? int32_t((uint64_t(b)*11+c)%cells)
          : int32_t((uint64_t(b)*8191+uint64_t(c)*7919+37)%cells);
      if (blocks4) {
        // Distinct ascending groups of four, shifted by query. Both arms use the same IDs.
        const int groups = (cap + 3) / 4, available = cells / 4;
        require(available >= groups, "four-cell fixture capacity");
#if defined(STRATA_QSA_PREFILL_HEAD_MAJOR_COMPONENT)
        constexpr int group_shift = 281;
#else
        constexpr int group_shift = 73;
#endif
        cell = int32_t(4 * ((int64_t(c / 4) * available + (int64_t(b) * group_shift) % available) / groups) + c % 4);
      }
      if (c%97==13) cell=-1;
      if (c%103==7) cell=cells+13;
#if defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
      if (c == 0) cell = cells - 1;
      if (c == 1) cell = cells;
#elif defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
      if (boundary_case && c < 2) cell = cells - 1 + c;
#endif
      ids[size_t(b)*cap+c]=cell;
    }
  }
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
  if (queries < 100) {
    const size_t row = size_t(table.front()) * KV * Page;
    vs[row*4] = 0x0001;      // Smallest positive binary16 subnormal.
    vs[row*4+1] = 0x83ff;    // Largest negative binary16 subnormal.
    vs[row*4+2] = 0x0400;    // Smallest positive normal.
    vs[row*4+3] = 0x8000;    // Negative zero.
  }
  for (int b=0;b<queries;++b) {
    auto *row=ids.data()+size_t(b)*cap;
    if (selected_pages) {
      const int n=cells-queries+b+1;
      qsa_step_fill(steps.data()+size_t(b)*kStepCount,n-1,qsa_real_shapes());
      const int groups=(cap-3)/Page, earlier_pages=(n-3)/Page;
      require(cap==2051 && groups==512 && earlier_pages>=groups,"sparse page geometry");
      for (int group=0;group<groups;++group) {
        const int lo=group*earlier_pages/groups, hi=(group+1)*earlier_pages/groups;
        const uint32_t seed=uint32_t(b)*2654435761u+uint32_t(group)*2246822519u;
        const int page=lo+int((seed^(seed>>16))%uint32_t(hi-lo));
        for (int lane=0;lane<Page;++lane) row[group*Page+lane]=page*Page+lane;
      }
      for (int lane=0;lane<3;++lane) row[cap-3+lane]=n-3+lane;
      require(std::adjacent_find(row,row+cap,[](int a,int c){return a>=c;})==row+cap &&
              row[0]>=0 && row[cap-1]==n-1,"invalid ordered sparse row");
    } else {
      row[0]=row[1]=0; row[2]=Page; row[3]=2*Page; row[4]=5*Page; row[5]=cells-1;
    }
  }
#endif
#if defined(STRATA_QSA_PREFILL_HEAD_MAJOR_COMPONENT)
  // Measure shared, valid logical IDs of adjacent queries before either timed arm.
  std::vector<int> last_seen(cells, -2);
  uint64_t shared_ids = 0, valid_ids = 0;
  for (int b = 0; b < queries; ++b) {
    for (int c = 0; c < cap; ++c) {
      const int cell = ids[size_t(b) * cap + c];
      if (cell < 0 || cell >= cells || table[cell / Page] < 0 || last_seen[cell] == b) continue;
      if (b > 0) {
        ++valid_ids;
        shared_ids += last_seen[cell] == b - 1;
      }
      last_seen[cell] = b;
    }
  }
  std::cout << "adjacent_queries cells=" << cells << " queries=" << queries << " cap=" << cap
            << " pattern=" << pattern << " shared_ids=" << shared_ids << " valid_ids=" << valid_ids << '\n';
#endif
  const uint16_t marker=bf16(1234.f);const int32_t bad_marker=0x12345678;
  Buffer<uint16_t> dq(q.size()),dks(ks.size()),dvs(vs.size()),out(q.size()+32);
  Buffer<int8_t> dk(k.size()),dv(v.size());
  Buffer<int32_t> dt(table.size()),di(ids.size()),ds(steps.size());
  constexpr size_t KeyGuard = 16;
  const size_t key_words = size_t(rows) * Dim;
#if defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
  constexpr size_t KeyAlignment = 256;
  constexpr size_t KeyPadding = KeyAlignment / sizeof(uint16_t);
#else
  constexpr size_t KeyPadding = 0;
#endif
  Buffer<uint16_t> pk(key_words+2*KeyGuard+KeyPadding),pv(size_t(rows)*Dim+32);
  Buffer<int32_t> pb(size_t(rows)+32);
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
  // Match the compact allocation layout with only K and bad-row flags.
  static_assert(sizeof(int32_t) == 2 * sizeof(uint16_t) && Dim % 2 == 0);
  const size_t packed_key_i32 = key_words / 2;
  const size_t compact_payload_i32 = packed_key_i32 + size_t(rows);
  Buffer<int32_t> compact_scratch(compact_payload_i32 + 32);
#endif
  Drain pending;
  dq.put(q);dks.put(ks);dvs.put(vs);dk.put(k);dv.put(v);dt.put(table);di.put(ids);ds.put(steps);
  out.put(std::vector<uint16_t>(q.size()+32,marker));
  pk.put(std::vector<uint16_t>(key_words+2*KeyGuard+KeyPadding,marker));
  pv.put(std::vector<uint16_t>(size_t(rows)*Dim+32,marker));
  pb.put(std::vector<int32_t>(size_t(rows)+32,bad_marker));
  QsaAttnPools pools;pools.k_q=dk.data();pools.v_q=dv.data();pools.k_scale=dks.data();pools.v_scale=dvs.data();pools.page_table=dt.data();
  auto shape=qsa_real_shapes();shape.page_size=Page;
  auto *key = pk.data() + KeyGuard;
#if defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT)
  void *aligned = key;
  size_t space = (key_words + KeyPadding) * sizeof(uint16_t);
  key = static_cast<uint16_t *>(std::align(KeyAlignment, key_words * sizeof(uint16_t), aligned, space));
  require(key, "packed K alignment within guard span");
#endif
  const size_t key_start = key - pk.data();
  const QsaBf16PackedScratch scratch{key,pv.data()+16,pb.data()+16};
#if defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
  const QsaPromptBf16Bounds full_stage{pages, pages};
  const auto *owned_identity_table = dt.data();
  using prefill_stage_identity::select;
  const auto specialized = select(pools, full_stage, owned_identity_table);
  require(specialized != baseline_attention &&
          select(pools, full_stage, nullptr) == baseline_attention &&
          select(pools, full_stage, di.data()) == baseline_attention &&
          select(pools, {pages, pages - 1}, owned_identity_table) == baseline_attention,
          "only the matching owned full identity stage may specialize");
#endif
#if !defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP) && !defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
#if defined(STRATA_QSA_COMPARE_EXACT_BITS)
  const std::vector<uint16_t> unwritten(out.memory.size()/sizeof(uint16_t), marker);
#endif
  auto invoke=[&](int variant) {
#if !defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
    auto attention=variant ? candidate_attention : baseline_attention;
#endif
#if defined(STRATA_QSA_BENCH_CACHED_SUBGROUP)
    if (variant==2) attention=qsa_bf16_prefix_subgroup_batch;
#endif
#if defined(STRATA_QSA_COMPARE_EXACT_BITS)
    out.put(unwritten);
#endif
    rt->wait();const auto start=std::chrono::steady_clock::now();
#if defined(STRATA_QSA_PREFILL_STAGE_IDENTITY_COMPONENT)
    auto attention=variant ? select(pools, full_stage, owned_identity_table) : baseline_attention;
#endif
    require(attention(dq.data(),pools,di.data(),ds.data(),cap,shape,
        out.data()+16,queries,{pages,pages},cells,scratch,&rt->compute()),"matrix admission");
    rt->wait();return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  };
#endif
  auto guards=[&] {
    const auto &a=pk.get();const auto &b=pv.get();const auto &c=pb.get();const auto &y=out.get();
    const auto key_guard = [&](uint16_t value) { return value == marker; };
    require(std::all_of(a.begin(),a.begin()+key_start,key_guard) &&
        std::all_of(a.begin()+key_start+key_words,a.end(),key_guard),"packed K guards");
    for (size_t i=0;i<16;++i) require(b[i]==marker && b[b.size()-16+i]==marker && c[i]==bad_marker &&
        c[c.size()-16+i]==bad_marker && y[i]==marker && y[y.size()-16+i]==marker,"output/scratch guards");
  };
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
  const std::vector<uint16_t> blank(q.size()+32,marker);
  const std::vector<uint16_t> untouched(size_t(rows)*Dim+32,marker);
  constexpr int arm_count = 3;
  const std::vector<int32_t> compact_blank(compact_payload_i32 + 32, bad_marker);
  compact_scratch.put(compact_blank);
  auto *compact_base = compact_scratch.data() + 16;
  const QsaBf16PackedScratch compact{
      reinterpret_cast<uint16_t*>(compact_base), nullptr, compact_base + packed_key_i32};
  const auto check_compact_guards = [&](const std::vector<int32_t> &words) {
    require(std::all_of(words.begin(),words.begin()+16,[&](int32_t x) {return x==bad_marker;}) &&
            std::all_of(words.end()-16,words.end(),[&](int32_t x) {return x==bad_marker;}),
            "compact Q8 scratch guards");
  };
  const auto q8_value = [&](const QsaBf16PackedScratch &storage, PrefillQ8ValueScratch mode,
                           int live, int retained_pages) {
    return prefill_qsa_ordered_exp_q8_value_suffix(dq.data(),pools,di.data(),ds.data(),cap,shape,
        out.data()+16,queries,{pages,pages},live,storage,retained_pages,mode,&rt->compute());
  };
  if (queries<100) {
    const std::vector<uint16_t> initial_k(pk.memory.size()/sizeof(uint16_t),marker);
    const std::vector<int32_t> initial_flags(size_t(rows)+32,bad_marker);
    const auto reject_before_write = [&](const QsaBf16PackedScratch &storage, PrefillQ8ValueScratch mode) {
      out.put(blank);
      bool rejected = false;
      try {
        (void)q8_value(storage,mode,cells,0);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      rt->wait();
      require(rejected && out.get()==blank && compact_scratch.get()==compact_blank &&
              pk.get()==initial_k && pb.get()==initial_flags && pv.get()==untouched,
              "invalid Q8 layout must be rejected before any write");
    };
    reject_before_write(scratch,PrefillQ8ValueScratch::Compact);
    reject_before_write(compact,PrefillQ8ValueScratch::Padded);
    reject_before_write({compact.k,nullptr,compact_base},PrefillQ8ValueScratch::Compact);
  }
  const auto submit_value = [&](int arm, int live, int retained_pages) {
    out.put(blank);
    const auto start=std::chrono::steady_clock::now();
    bool admitted;
    if (arm==0) {
      admitted=prefill_qsa_bf16_ordered_exp_suffix(dq.data(),pools,di.data(),ds.data(),cap,shape,
          out.data()+16,queries,{pages,pages},live,scratch,retained_pages,&rt->compute());
    } else if (arm==1) {
      admitted=q8_value(scratch,PrefillQ8ValueScratch::Padded,live,retained_pages);
    } else {
      admitted=q8_value(compact,PrefillQ8ValueScratch::Compact,live,retained_pages);
    }
    require(admitted,"ordered Q8 V admission");
    rt->wait();
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  };
  submit_value(0,cells,0);
  const auto reference=out.get();
  require(std::all_of(reference.begin()+16,reference.end()-16,[=](uint16_t x) {
    return x!=marker && std::isfinite(std::bit_cast<float>(uint32_t(x)<<16));
  }),"incomplete finite baseline");
  for (int arm=1;arm<arm_count;++arm) {
    pv.put(untouched);
    submit_value(arm,cells,0);
    guards();
    require(out.get()==reference && pv.get()==untouched,"unexpanded V buffer or output changed");
    if (arm==2) check_compact_guards(compact_scratch.get());
  }
  if (queries<100) {
    const auto saved=vs;
    const size_t physical=size_t(table[0])*KV*Page;
    vs[physical*4+1]=0x7c00;
    dvs.put(vs);
    submit_value(0,cells,0);
    const auto invalid=out.get();
    for (size_t i=0;i<q.size();++i)
      require(invalid[i+16]==(i/Dim%Heads<12 ? uint16_t(0x7fc0) : reference[i+16]),
              "selected V scale changed the wrong head");
    for (int arm=1;arm<arm_count;++arm) {
      submit_value(arm,cells,0);
      guards();
      require(out.get()==invalid,"Q8 V diagnostic bit mismatch");
      if (arm==2) check_compact_guards(compact_scratch.get());
    }
    vs=saved;
    dvs.put(vs);
    if (identity) {
      std::vector<bool> selected(cells,false);
      for (const int cell : ids) if (cell>=0 && cell<cells) selected[cell]=true;
      const auto missing=std::find(selected.begin(),selected.end(),false);
      require(missing!=selected.end(),"identity fixture needs an unselected active cell");
      const auto cell=static_cast<int>(missing-selected.begin());
      const size_t row=(size_t(cell/Page)*KV+1)*Page+cell%Page;
      vs[row*4+2]=0x7c00;
      dvs.put(vs);
      for (int arm=0;arm<arm_count;++arm) {
        submit_value(arm,cells,0);
        guards();
        const auto &flags = arm==2 ? compact_scratch.get() : pb.get();
        const auto offset = 16 + (arm==2 ? packed_key_i32 : 0);
        require(flags[offset+row]==1 && out.get()==reference,
                "unselected V scale must be flagged with unchanged output");
      }
      vs=saved;
      dvs.put(vs);
      auto prefix_steps=steps;
      for (int b=0;b<queries;++b) {
        prefix_steps[size_t(b)*kStepCount+kStepPos]=Page-1;
        prefix_steps[size_t(b)*kStepCount+kStepNKv]=Page;
      }
      for (int arm=0;arm<arm_count;++arm) {
        pv.put(untouched);
        ds.put(prefix_steps);
        submit_value(arm,Page,0);
        ds.put(steps);
        submit_value(arm,cells,1);
        guards();
        require(out.get()==reference,"retained-page output differs from the fresh pack");
        if (arm!=0)
          require(pv.get()==untouched,"retained-page Q8 pack changed expanded V");
        if (arm==2) check_compact_guards(compact_scratch.get());
      }
    }
  }
  constexpr std::array<std::array<int,arm_count>,6> order{{
      {0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}}};
  const int rounds=queries<100 ? 0 : int(order.size());
  for (int round=0;round<rounds;++round) for (int slot=0;slot<arm_count;++slot) {
    const int arm=order[(round+process_id)%order.size()][slot];
    const double ms=submit_value(arm,cells,0);
    guards();
    require(out.get()==reference,"timed Q8 V output bits differ");
    check_compact_guards(compact_scratch.get());
    std::cout<<"q8_v_sample cells="<<cells<<" queries="<<queries<<" cap="<<cap
        <<" identity="<<identity<<" clustered="<<clustered<<" selected_pages="<<selected_pages
        <<" round="<<round<<" slot="<<slot<<" arm="<<arm<<" ms="<<std::setprecision(12)<<ms<<'\n';
  }
  std::cout<<"q8_v_checked cells="<<cells<<" queries="<<queries<<" cap="<<cap
      <<" page_size="<<Page<<" identity="<<identity<<" clustered="<<clustered<<" selected_pages="<<selected_pages
      <<" compact_payload_bytes="<<compact_payload_i32*sizeof(int32_t)
      <<" compact_allocation_bytes="<<compact_scratch.memory.size()
      <<" expanded_untouched=1 finite_bits=1 invalid_layout_checked="<<(queries<100)
      <<" invalid_scale_checked="<<(queries<100)
      <<" unselected_invalid_checked="<<(queries<100 && identity)
      <<" retained_page_checked="<<(queries<100 && identity)<<'\n';
  const int sample_count=rounds*arm_count;
#elif defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP)
  auto submit_ordered = [&] {
    require(qsa_bf16_prefix_ordered_exp_batch(dq.data(),pools,di.data(),ds.data(),cap,shape,
        out.data()+16,queries,{pages,pages},cells,scratch,&rt->compute()),"matrix admission");
  };
  submit_ordered();
  rt->wait();
  guards();
  const auto reference = out.get();
  for(size_t i=16;i<reference.size()-16;++i)
    require(std::isfinite(std::bit_cast<float>(uint32_t(reference[i])<<16)),"reference all finite");
  const std::vector<uint16_t> poison(reference.size(), marker);
  const int sample_count = bench::fullfit_overlap::compare(
    rt,queries!=8192,process_id,[&] { out.put(poison); },submit_ordered,[&](bool submitted) {
      guards();
      require(out.get() == (submitted ? reference : poison),"fullfit overlap changed QSA output");
    });
#else
  invoke(0);guards();
  std::array<std::vector<uint16_t>,2> reference{out.get(),out.get()};
#if defined(STRATA_QSA_COMPARE_EXACT_BITS)
  require(std::find(reference[0].begin()+16, reference[0].end()-16, marker) == reference[0].end()-16,
          "ordered-exp reference left output unwritten");
#endif
#if defined(STRATA_QSA_BENCH_CACHED_SUBGROUP)
  // Independent existing subgroup export is the candidate's reference; never
  // bless a candidate by saving its own first output. Kept outside timing.
  invoke(2);guards();reference[1]=out.get();
  size_t differing=0;double max_abs=0;
  for (size_t i=16;i<reference[0].size()-16;++i) {
    differing+=reference[0][i]!=reference[1][i];
    const float a=std::bit_cast<float>(uint32_t(reference[0][i])<<16);
    const float b=std::bit_cast<float>(uint32_t(reference[1][i])<<16);
    max_abs=std::max(max_abs,std::fabs(double(a)-b));
  }
  std::cout<<"reference baseline=ordered_exp candidate=uncached_subgroup differing="<<differing
      <<" compared="<<q.size()<<" max_absolute="<<std::setprecision(12)<<max_abs
      <<" comparison=diagnostic_not_model_quality\n";
#endif
  for (const auto &ref:reference) for (size_t i=16;i<ref.size()-16;++i)
    require(std::isfinite(std::bit_cast<float>(uint32_t(ref[i])<<16)),"reference all finite");
  const std::array<int,2> variants{0,1};
  for (int variant:variants) {
    invoke(variant);guards();require(out.get()==reference[variant],"warm full-output reference bit comparison");
  }
  for (int round=0;round<6;++round) for (int index=0;index<2;++index) {
    const int variant=variants[(process_id+round+index)%2];const double ms=invoke(variant);
    guards();require(out.get()==reference[variant],"timed full-output reference bit comparison");
    std::cout<<"sample process="<<process_id<<" cells="<<cells<<" queries="<<queries<<" cap="<<cap
        <<" pattern="<<pattern<<" round="<<round
        <<" order="<<index<<" variant="<<variant<<" implementation="<<(variant ? candidate_name : baseline_name)
        <<" milliseconds="<<std::setprecision(12)<<ms
        <<" compared="<<q.size()<<" exact_bits=PASS guards=PASS status=PASS\n";
  }
  constexpr int sample_count=12;
#endif
  require(dq.get()==q && dk.get()==k && dv.get()==v && dks.get()==ks && dvs.get()==vs &&
      dt.get()==table && di.get()==ids && ds.get()==steps,"all inputs immutable");
  std::cout<<"case cells="<<cells<<" queries="<<queries<<" cap="<<cap
#if defined(STRATA_QSA_PREFILL_PAGE4_FIXTURE)
      <<" page_size="<<Page
#endif
      <<" pattern="<<pattern<<" samples="<<sample_count
      <<" full_bits=PASS guards=PASS inputs=PASS status=PASS\n";
}
}
int main(int argc,char **argv) {
  try {
    std::cout.setf(std::ios::unitbuf);
#if defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP)
    if (argc == 2 && std::string_view(argv[1]) == "--arena-backing") {
      const bench::fullfit_overlap::FullArena arena;
      arena.probe_backing();
      return 0;
    }
    const bool source_admission = argc == 2 && std::string(argv[1]) == "--source-admission";
#else
    constexpr bool source_admission = false;
#endif
#if defined(STRATA_QSA_PREFILL_KEY_PAGE_COMPONENT) || defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
    const bool boundary = argc == 2 && std::string(argv[1]) == "--boundary";
#else
    constexpr bool boundary = false;
#endif
    const std::string_view mode = argc >= 2 ? argv[1] : "";
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT) && defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST)
    const bool prepare_q8_jit = argc == 2 && mode == "--prepare-q8-jit";
#else
    constexpr bool prepare_q8_jit = false;
#endif
    require(source_admission || boundary || prepare_q8_jit ||
        ((argc == 2 || argc == 3) && (mode == "--smoke" || mode == "--component")),
        "explicit fixture mode required");
    if (argc==3) { process_id=std::stoi(argv[2]);require(process_id>=0 && process_id<3,"process ordinal"); }
    const char *g=std::getenv("STRATA_TEST_MAIN_GATES");const bool gated=g && std::string(g)=="1";
    gate(gated,"before-runtime");rt=sycl_backend::runtime_for();
    std::cout<<"device="<<rt->device().get_info<sycl::info::device::name>()
        <<" driver="<<rt->device().get_info<sycl::info::device::driver_version>()<<'\n';
    gate(gated,"runtime-ready");
#if defined(STRATA_QSA_COMPARE_EXACT_BITS)
    check_timer();
#endif
#if defined(STRATA_QSA_PREFILL_Q8_V_COMPONENT)
#if defined(STRATA_QSA_PREFILL_JIT_PREPARE_TEST)
    if (prepare_q8_jit) {
      const auto start = std::chrono::steady_clock::now();
      require(prefill_qsa_bf16_ordered_exp_prepare_jit(&rt->compute(), /*direct_q8_value=*/true),
              "ordered-exp direct Q8 V JIT bundle preparation");
      const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
      std::cout << "QSA_Q8_JIT_PREPARED kernels=3 seconds=" << elapsed.count() << '\n';
    }
    if (prepare_q8_jit || mode == "--smoke") gate(gated, "before-q8-smoke");
#endif
    if (boundary) {
      run(262143,3,33,true,false,true);
      run(262144,3,33,true,false,true);
    } else if (prepare_q8_jit || mode == "--smoke") {
      run(97,3,33,false);
      run(97,3,33,false,false,true);
    } else {
      run(39260,6491,2051,false);
      run(39260,6491,2051,false,false,true);
      run(39260,6491,2051,true,false,true);
      run(39260,6491,2051,false,false,true,true);
    }
#elif defined(STRATA_QSA_BENCH_FULLFIT_OVERLAP)
    if (source_admission) bench::fullfit_overlap::source_admission(rt);
    else if (std::string(argv[1])=="--smoke") run(97,3,33,false);
    else run(65536,8192,2051,false);
#else
    if (boundary) {
      run(262143,3,33,true);
      run(262144,3,33,true);
    } else if (std::string(argv[1])=="--smoke") run(97,3,33,false);
    else {
      run(78453,8192,33,false);run(78453,8192,2051,false);run(78453,8192,2051,true);
#if defined(STRATA_QSA_PREFILL_PAGE4_FIXTURE)
      run(78453,8192,2051,false,true);
#endif
    }
#endif
    rt->wait();rt.reset();gate(gated,"after-cleanup");
    std::cout<<"fixture_status=PASS model_quality=UNRUN model_PP=UNRUN physical262144_model=UNRUN faults=EXTERNAL_REQUIRED\n";
    return 0;
  } catch (const std::exception &e) { drain();std::cerr<<e.what()<<'\n';return 1; }
}
