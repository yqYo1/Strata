// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in a captured window, and the head's argmax is produced for every one of them. CUDA/HIP use one graph;
// SYCL uses event-completed segments so CPU expert work never depends on device-side host-flag polling.
// Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <cstdio>
#include "strata/core/watchdog_lifecycle.hpp"
#include "strata/core/verify_window_policy.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
class ExpertCache;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
#ifdef STRATA_ENABLE_SYCL
    const ExpertCache* cache_owner = nullptr; ///< explicit parent admission; default path unchanged
#endif
};

class NativeDense;
class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    bool release_active_gpu_waits(int timeout_ms, bool& active);

    /// #267: raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU
    /// cannot finish drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the
    /// paths that give up on the engine (a timed-out window, the serve watchdog): the window then ran on whatever
    /// the flags guarded, so this verifier refuses every later window.  True when the streams finished.
    bool release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyMaxT.  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

#ifdef STRATA_ENABLE_SYCL
    /// Optional target-layer outputs for DFlash2. Configure only before init;
    /// run() completes [T][layers.size()][n_embd] on this verifier's device.
    /// The view remains live until the next run or owner retirement. No tap
    /// storage or launches are added to the default MTP path.
    bool set_taps(const std::vector<int>& layers, std::string& err);
    const float* tap_dev() const { return released_.load() ? nullptr : tap_dev_; }
#endif

    // Head-only retirement. Own the serialized request boundary; this preserves
    // all arenas, commit graph, session/KV/GDN/PLE and sampling state.
    // Dedicated native projection retirement. Individual methods reject a
    // head lease; the explicit joint transaction below owns both reader sets.
    bool can_retire_prefill_dense(std::string& err) const;
    bool retire_prefill_dense(std::string& err);
    bool resume_prefill_dense(const NativeDense& native, std::string& err);
    // Canonical extension: commit graph captures GDN/indexer canonical norms.
    // Called only inside the existing dense-retired lease, after wait_commit.
    bool retire_prefill_canonical_commit(std::string& err);
    bool can_release_prefill_head(const NativeHead& head,std::string& err) const;
    bool retire_prefill_head(const NativeHead& head,std::string& err);
    bool resume_prefill_head(const NativeHead& head,std::string& err);
    // One exclusive lease over the union of dense/head graph readers. All
    // owners must be intact at retirement and fully restored before resume.
    // Existing individual APIs continue to reject the other detached owner.
    bool retire_prefill_dense_and_head(const NativeHead& head,std::string& err);
    bool has_prefill_dense_head_lease(const NativeHead& head) const noexcept;
    bool resume_prefill_dense_and_head(const NativeDense& native,const NativeHead& head,std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens. SYCL
    /// captures independent prompt/decode graphs per T; sampling is independent.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
             std::string& err, VerifyInput input = VerifyInput::decode);
    /// Diagnostics: row `t` of the last window's head logits (n_vocab floats) to the host. Valid after run().
    bool copy_logits(int t, float* host) const;
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        if (next_) next_->set_sampling(sp);
    }

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.  STRATA_COMMIT_SYNC=1 keeps the wait.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);

    /// Measurement hook (STRATA_LOGPOS): after run(), write one line per row t of the last window's head -
    /// "pos target logprob top top_logprob hit extra_logprob target_logprob_without_extra" - where row t is the
    /// distribution at pos0 + t, targets[t] is the token at pos0 + t + 1, extra_logprob is the log-probability of
    /// `extra_id` in the same row, and the last column is the target's log-probability in that row renormalized
    /// over every token but `extra_id` (both nan when they do not apply).  A layer split's earlier stage forwards
    /// to the stage that holds the head.
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const {
        return released_.load() ? nullptr : next_ ? next_->final_R_all() : R_;
    }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
#ifdef STRATA_ENABLE_SYCL
    bool configure_decode_t4_dispatch(bool local_plan_without_pcie, std::string& err);
    // Called at the serving request boundary after resolving the actual expert
    // planner. A changed policy retires all cached decode widths together.
    bool configure_decode_empty_pcie(bool local_plan_without_pcie, std::string& err);
    bool decode_empty_pcie_enabled() const { return decode_empty_pcie_enabled_; }
    uint64_t decode_empty_pcie_windows() const { return decode_empty_pcie_windows_; }
    bool decode_t4_accepts_pcie_share(double fraction) const noexcept {
        // A share smaller than half of one 1/256 unit rounds to zero.
        return !decode_t4_dispatch_ || (fraction >= 0.0 && fraction < 0.5 / 256.0);
    }
#endif
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) {
#ifdef STRATA_ENABLE_SYCL
        (void) mode;
        sink_.pcie_mode = 0; // Ordinary host expert storage needs explicit DMA.
#else
        sink_.pcie_mode = mode;
#endif
    }
    /// the pool never plans a PCIe share (--pcie-frac 0): the window skips that path.  Before the first run.

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
#ifdef STRATA_ENABLE_SYCL
    int64_t work_ready_at_pool_return = 0, work_pending_at_pool_return = 0;
    struct ExpertCopyStats {
        uint64_t submitted_blobs = 0, submitted_bytes = 0;
        uint64_t completed_blobs = 0, completed_bytes = 0;
    };
    // Read at a serialized request boundary; counters include rejected drafts.
    ExpertCopyStats expert_copy_stats() const { return copy_stats_; }
    struct EarlyPcieStats {
        uint64_t launches = 0, groups = 0, ready_at_pool_return = 0, pending_at_pool_return = 0;
    };
    bool early_pcie_enabled() const { return early_pcie_; }
    EarlyPcieStats early_pcie_stats() const { return early_pcie_stats_; }
    enum class QueryPoint : size_t { resident_launch, resident_pool_return, pcie_launch, pcie_pool_return, count };
    struct QueryStats {
        uint64_t calls = 0, ready = 0, pending = 0, errors = 0, clock_errors = 0;
        uint64_t wall_ns = 0, max_wall_ns = 0;
    };
    using QueryProfile = std::array<QueryStats, static_cast<size_t>(QueryPoint::count)>;
    // Host-only wrapper wall time, read/reset at serialized request boundaries.
    // Includes runtime checks, event-state locking and the completed-event wait; it is
    // neither device service time nor CPU arithmetic time.
    bool query_profile_enabled() const { return query_profile_enabled_; }
    QueryProfile query_profile() const { return query_profile_; }
    void reset_query_profile() { query_profile_ = {}; }
    // Optional Q6 route/capture/replay snapshot;owner only,after request drain.
    bool report_q6_routes(std::FILE* file, uint64_t request) const;
#endif
    int64_t windows = 0;
    /// STRATA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();

private:
    void signal_gpu_waits();
    bool drain_gpu_waits(int timeout_ms);
    bool capture(int T, std::string& err, VerifyInput input);
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    int hist_len_ = 0;
    bool dense_retired_=false;
    bool head_detached_=false,head_recapture_checked_=false;
    uint64_t release_head_bytes_=0;
    bool release_head_decode_dpas_=false;
    bool release_head_primary_packed_=false;
    size_t release_head_row_=0;
    int release_head_type_=-1;
    bool head_sampling_ = true;          ///< set_head_sampling
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    std::atomic<bool> released_{false};  ///< #267: release_gpu_waits ran (maybe on the watchdog thread): no more windows
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (STRATA_VERIFY_DEVICE_PLAN)
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err, VerifyInput input);
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
#ifdef STRATA_ENABLE_SYCL
    std::vector<int> tap_req_, tap_slot_;
    float* tap_dev_ = nullptr; // part of arena_; same reader retirement lifetime
#endif
    VerifyWindowSnapshot diag_window_;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaGraphExec_t exec_[9] = {};
#ifdef STRATA_ENABLE_SYCL
    // Segment k completes the routed host payload for step k. Segment k+1
    // consumes its completed CPU results, after the queued shared/hit work.
    // Shared experts, activation quantization and VRAM hits are submitted when
    // the CPU publishes its plan, before it computes the missed experts.
    // Enqueued after DMA submission, on cs_ after shared/resident work. The
    // runtime barrier snapshots a freshly recorded copy event outside capture.
    VerifyWindowGraphCache<cudaGraphExec_t> window_graphs_;
    VerifyInput last_input_ = VerifyInput::decode;
    bool decode_qsa_score_grid_ = false;
    bool decode_kv_coalesced_ = false; // immutable opt-in; qualified INT8/C2,C4 only
    bool decode_q6_columns_ = false; // immutable after init; opt-in model candidate
    bool decode_q6_centering_ = false; // independent opt-in;18 measured column shapes only
    bool decode_q6_native_half_ = false; // immutable;26-cell incumbent intersection
    bool decode_q6_dpas_dense_ = false; // immutable;four measured non-head C4 shapes
    bool decode_q6_dpas_dense_c5_ = false;
    bool q6_route_audit_ = false;
    uint64_t q6_capture_sequence_ = 0;
    cudaEvent_t pcie_copy_ready_ = nullptr, pcie_done_ = nullptr;
    bool early_pcie_ = false, early_pcie_audit_ = false, pcie_launched_ = false, pcie_copy_recorded_ = false;
    bool decode_empty_pcie_enabled_ = false, decode_empty_pcie_ = false;
    uint64_t decode_empty_pcie_windows_ = 0;
    cudaError_t pcie_status_ = cudaSuccess;
    EarlyPcieStats early_pcie_stats_;
    cudaEvent_t layer_done_ = nullptr;
    cudaEvent_t work_done_ = nullptr;
    bool overlap_gpu_ = true, work_launched_ = false;
    cudaError_t work_status_ = cudaSuccess;
    cudaError_t copy_submit_status_ = cudaSuccess;
    size_t staging_blob_bytes_ = 0;
    ExpertCopyStats copy_stats_;
    bool query_profile_enabled_ = false;
    QueryProfile query_profile_{};
    cudaError_t query_event(cudaEvent_t event, QueryPoint point);
    uint64_t pending_copy_blobs_ = 0, pending_copy_bytes_ = 0;
    bool finish_expert_copies(std::string& err);
    friend struct VerifierRetirementTestAccess;
    std::atomic<uint32_t> reached_{0};
    enum class SegmentKind { layer, resident, pcie, first_pair };
    bool end_segment(int T, std::string& err, VerifyInput input, SegmentKind kind = SegmentKind::layer);
    void launch_work();
    void launch_pcie(int groups);
    enum class DecodeT4Schedule { stock, after_cpu, early };
    DecodeT4Schedule decode_t4_schedule_ = DecodeT4Schedule::stock;
    bool decode_t4_dispatch_ = false;
    bool decode_t4_audit_ = false;
    bool decode_t4_prefix_help_ = false;
    bool decode_t4_window(VerifyInput input, int width) const noexcept {
        return decode_t4_dispatch_ && input == VerifyInput::decode && width == 4;
    }
    static constexpr size_t decode_t4_half_floats = 2 * 10 * 2560;
    float* decode_t4_cpu_[2]{};
    float* decode_t4_device_[2]{};
#endif
    cudaGraphExec_t commit_exec_ = nullptr;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};                          // host-function arguments, one per (layer, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    std::atomic<uint32_t> cur_layer_{0};
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
