#include "strata/core/native_dense.hpp"
// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/core/verify.hpp"
#if defined(_WIN32)
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#ifdef STRATA_ENABLE_SYCL
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/decode_segment_clocks.hpp"
#include "strata/sycl/decode_service_profile.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_stream_copy_groups.hpp"
#include "../kernels/sycl/q6_dpas_component.hpp"
#include <optional>
#endif
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <exception>
#include <immintrin.h>
#include <limits>

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
#ifdef STRATA_ENABLE_SYCL
namespace segment_clocks = strata::sycl_backend::decode_segment_clocks;

bool decode_q6_c5_head_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_DECODE_Q6_DPAS_C5_HEAD");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool decode_clock_geometry(VerifyInput input, int width, bool split, int64_t first, int64_t end, int64_t layers) {
    return input == VerifyInput::decode && !split && first == 0 && end == layers &&
           layers == segment_clocks::layers && width == segment_clocks::configuration().width;
}

// Diagnostic handoff for one ordinary DFlash2 decode window. Capture the
// completed doorbell payload before the CPU pool or a later layer can reuse it.
struct DecodeRouteSnapshot {
    static constexpr int layer = 18, width = 4, embedding = 2560, top_k = 10, experts = 512;
    std::array<float, width * embedding> activations;
    std::array<int32_t, width * top_k> ids;
    std::array<float, width * top_k> weights;
    bool captured = false;

    void copy_payload(const float* x, const int32_t* indices, const float* w) {
        std::copy_n(x, activations.size(), activations.begin());
        std::copy_n(indices, ids.size(), ids.begin());
        std::copy_n(w, weights.size(), weights.begin());
        captured = true;
    }

    bool write(const char* path, std::uint64_t request, std::uint64_t position,
               const int32_t* tokens, const int32_t* output) const {
        if (!captured || !std::all_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 0 && id < experts; }) ||
            !std::all_of(activations.begin(), activations.end(), [](float x) { return std::isfinite(x); }) ||
            !std::all_of(weights.begin(), weights.end(), [](float w) { return std::isfinite(w); })) return false;
        const std::array<std::uint64_t, 8> header{
            request, position, segment_clocks::first_sampled_window, layer, width, embedding, top_k, experts};
        auto* file = std::fopen(path, "wbx");
        if (!file) return false;
        const auto put = [file](const auto* values, std::size_t count) {
            return std::fwrite(values, sizeof(*values), count, file) == count;
        };
        const bool written = put("STRATAR1", 8) && put(header.data(), header.size()) &&
            put(tokens, width) && put(output, width) && put(activations.data(), activations.size()) &&
            put(ids.data(), ids.size()) && put(weights.data(), weights.size());
        const bool closed = std::fclose(file) == 0;
        if (!written || !closed) std::remove(path);
        return written && closed;
    }
};

using CacheReader = std::optional<detail::CacheScratchState::Reader>;
bool enter_cache_reader(const VerifyHits& hits, CacheReader& guard, std::string& err) {
    if (!hits.cache_owner) return true;
    try { guard.emplace(hits.cache_owner->scratch_reader()); return true; }
    catch (const std::exception& e) { err = e.what(); return false; }
}
#endif
cudaError_t begin_verify_capture(cudaStream_t stream, int window_size) {
#ifdef STRATA_ENABLE_SYCL
    // Short windows save recording storage. Keep larger windows and the
    // commit graph on the normal path; native recording of every verifier
    // graph did not improve the repeated code-generation measurements.
    const char* native = std::getenv("STRATA_SYCL_VERIFY_NATIVE_CAPTURE");
    if (!native) native = "small";
    if (std::strcmp(native, "1") == 0 ||
        (std::strcmp(native, "small") == 0 && window_size > 0 && window_size < 4))
        return strata::sycl_backend::compat::stream_begin_capture_native(stream);
#else
    (void) window_size;
#endif
    return cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
}

const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
// Both watchdog and pool timeout callbacks hold leases through the device calls.
CallbackRegistry<Verifier, 16> g_verifiers;
void diag_active_verifier(std::FILE* f) {
    g_verifiers.visit([&](Verifier& v) { v.diag(f); });
}
void release_live_verifiers(std::FILE* f) {
    bool any = false;
    g_verifiers.visit([&](Verifier& v) {
        const Clock::time_point t0 = Clock::now();
        bool active = false;
        const bool done = v.release_active_gpu_waits(5000, active);
        if (!active) return;
        any = true;
        if (f) std::fprintf(f, "strata: released active verify stage GPU waits (#267): its verify/copy streams %s\n",
                           done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                : "did not finish within 5 s");
    });
    if (f) {
        if (!any) std::fprintf(f, "strata: no active verify spin waits to release; prefill/device drain not assessed\n");
        std::fflush(f);
    }
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and its verify/copy streams finished (#267)"
                   : "; its GPU waits were released but its verify/copy streams did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

void Verifier::signal_gpu_waits() {
    released_.store(true);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) host_flag_raise(p, UINT32_MAX);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
}

bool Verifier::drain_gpu_waits(int timeout_ms) {
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        for (;;) {
            const cudaError_t status = cudaStreamQuery(s);
            if (status == cudaSuccess) break;
            if (status != cudaErrorNotReady) return false;
            if (ms_since(t0) > timeout_ms) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    signal_gpu_waits();
    return drain_gpu_waits(timeout_ms);
}

bool Verifier::release_active_gpu_waits(int timeout_ms, bool& active) {
    active = diag_window_.if_running([this] { signal_gpu_waits(); });
    return active && drain_gpu_waits(timeout_ms);
}

void Verifier::diag(std::FILE* f) const {
    const VerifyWindowView window = diag_window_.read();
    const char* phase = "inactive";
    switch (window.phase) {
        case VerifyPhase::preparing: phase = "preparing (no spin rescue yet)"; break;
        case VerifyPhase::running: phase = "active"; break;
        case VerifyPhase::finishing: phase = "finishing (spin streams completed)"; break;
        case VerifyPhase::completed: phase = "completed (historical)"; break;
        case VerifyPhase::failed: phase = "failed (not completed)"; break;
        default: break;
    }
    auto flag = [](uint32_t* p) { return p ? host_flag_load(p) : 0u; };
#ifdef STRATA_ENABLE_SYCL
    const uint32_t reached = reached_.load();
#else
    // Do not read a device-written mapped word concurrently with staging.
    // This backend has no completed-event host mirror of the sequence.
    const uint32_t reached = 0;
#endif
    std::fprintf(f, "  verify window %llu (%s): %d tokens at position %lld; host layer step %u; "
                    "GPU sequence host mirror %u (0 if unavailable); host flags served %u, plan (A) %u, copies (B) %u\n",
                 (unsigned long long) window.generation, phase, window.tokens, (long long) window.position,
                 cur_layer_.load() + 1, reached, flag(h_flag_), flag(h_flagA_), flag(h_flagB_));
}

#ifdef STRATA_ENABLE_SYCL
bool Verifier::report_q6_routes(std::FILE* file, uint64_t request) const {
    if (!q6_route_audit_) return true;
    if (!file) return false;
    const bool dense_enabled = decode_q6_dpas_dense_ != VerifyQ6DenseDpasMode::off;
    bool valid = true;
    for (VerifyInput input : {VerifyInput::prompt, VerifyInput::decode}) for (int T = 1; T <= 8; ++T) {
        const auto& window = window_graphs_.at(input, T);
        if (!window.ready) continue;
        std::array<uint64_t, 4> total{};
        for (const auto& shape : window.q6_shapes)
            for (size_t arm = 0; arm < total.size(); ++arm) total[arm] += shape.calls[arm];
        bool dense_complete = true;
        for (size_t i = 0; i < window.q6_dpas_dense_calls.size(); ++i) {
            const auto& shape = verify_q6_dense_dpas_shapes[i];
            if (window.q6_dpas_dense_calls[i] && !verify_q6_dpas_dense(dense_enabled,
                input, strata::kernels::native_mmvq_multi_exact(), 14, shape[0], shape[1], 4))
                dense_complete = false;
        }
        const auto [c5_in, c5_out] = verify_q6_dense_c5_shape;
        const bool dense_c5_allowed = verify_q6_dpas_dense_c5(decode_q6_dpas_dense_c5_, input,
            strata::kernels::native_mmvq_multi_exact(), 14, c5_in, c5_out, T, 5);
        const bool complete = window.q6_routes_complete && window.q6_capture_id != 0 &&
            dense_complete && (window.q6_dpas_dense_c5_calls == 0 || dense_c5_allowed) &&
            window.q6_replay_started == window.q6_replay_completed &&
            total[0] == window.q6_reference_calls &&
            total[1] + total[2] + total[3] == window.q6_columns_calls &&
            total[2] == window.q6_centered_calls && total[3] == window.q6_native_half_calls &&
            (window.q6_dpas_head_calls == 0 || (window.q6_dpas_head_calls == 1 && head_ &&
             verify_q6_dpas_head(head_->decode_dpas_ready(), input, strata::kernels::native_mmvq_multi_exact(),
                 head_->type(), int(g_->n_embd), int(n_vocab_), T, T == 5 && decode_q6_c5_head_enabled()))) &&
            (window.q6_packed_head_calls==0 || (T<=4 && window.q6_packed_head_calls==1 &&
             head_ && head_->primary_packed() && head_->loaded() && !head_->head_detached()));
        valid = valid && complete;
        const char* phase = input == VerifyInput::prompt ? "prompt" : "decode";
        valid = std::fprintf(file, "strata Q6_ROUTE request=%llu device=%d phase=%s tokens=%d "
            "capture_id=%llu scope=live_capture_cumulative native_half_enabled=%d complete=%d "
            "shapes=%zu cache_hits=%llu replay_started=%llu replay_completed=%llu\n",
            (unsigned long long)request, device_, phase, T, (unsigned long long)window.q6_capture_id,
            int(decode_q6_native_half_), int(complete), window.q6_shapes.size(),
            (unsigned long long)window.q6_cache_hits, (unsigned long long)window.q6_replay_started,
            (unsigned long long)window.q6_replay_completed) >= 0 && valid;
        for (const auto& shape : window.q6_shapes)
            valid = std::fprintf(file, "strata Q6_SHAPE request=%llu device=%d phase=%s tokens=%d "
                "capture_id=%llu ni=%d no=%d nc=%d reference_calls=%llu columns_calls=%llu "
                "centered_calls=%llu native_half_calls=%llu\n",
                (unsigned long long)request, device_, phase, T, (unsigned long long)window.q6_capture_id,
                shape.n_in, shape.n_out, shape.columns, (unsigned long long)shape.calls[0],
                (unsigned long long)shape.calls[1], (unsigned long long)shape.calls[2],
                (unsigned long long)shape.calls[3]) >= 0 && valid;
        if(head_ && head_->decode_dpas_enabled())
            valid=std::fprintf(file,"strata Q6_DPAS_HEAD request=%llu device=%d phase=%s tokens=%d "
                "capture_id=%llu layout=canonical extra_weight_bytes=0 canonical_table_excludes_dpas=1 calls=%llu complete=%d\n",
                (unsigned long long)request,device_,phase,T,(unsigned long long)window.q6_capture_id,
                (unsigned long long)window.q6_dpas_head_calls,int(complete))>=0 && valid;
        if(head_ && head_->primary_packed())
            valid=std::fprintf(file,"strata Q6_PACKED_HEAD request=%llu device=%d phase=%s tokens=%d capture_id=%llu layout=sole-packed extra_weight_bytes=0 calls=%llu complete=%d\n",
                (unsigned long long)request,device_,phase,T,(unsigned long long)window.q6_capture_id,
                (unsigned long long)window.q6_packed_head_calls,int(complete))>=0 && valid;
        if (dense_enabled) for (size_t i = 0; i < window.q6_dpas_dense_calls.size(); ++i) {
            const auto& shape = verify_q6_dense_dpas_shapes[i];
            valid = std::fprintf(file, "strata Q6_DPAS_DENSE request=%llu device=%d phase=%s tokens=%d "
                "capture_id=%llu ni=%d no=%d nc=4 layout=canonical extra_weight_bytes=0 "
                "canonical_table_excludes_dpas=1 calls=%llu complete=%d\n",
                (unsigned long long)request, device_, phase, T, (unsigned long long)window.q6_capture_id,
                shape[0], shape[1], (unsigned long long)window.q6_dpas_dense_calls[i], int(complete)) >= 0 && valid;
        }
        if (dense_c5_allowed)
            valid = std::fprintf(file, "strata Q6_DPAS_DENSE request=%llu device=%d phase=%s tokens=%d "
                "capture_id=%llu ni=%d no=%d nc=5 layout=canonical extra_weight_bytes=0 "
                "canonical_table_excludes_dpas=1 calls=%llu complete=%d\n",
                (unsigned long long)request, device_, phase, T, (unsigned long long)window.q6_capture_id,
                c5_in, c5_out, (unsigned long long)window.q6_dpas_dense_c5_calls, int(complete)) >= 0 && valid;
    }
    return std::fflush(file) == 0 && valid;
}
#endif

bool Verifier::can_retire_prefill_dense(std::string& err) const {
#ifndef STRATA_ENABLE_SYCL
    err="verify: dense bank requires SYCL"; return false;
#else
    const auto phase=diag_window_.read().phase;
    if(dense_retired_ || head_detached_ || released_.load() || !g_ || !wt_ ||
       !cs_ || !copy_ || next_ || lb_!=0 || le_!=g_->n_layers ||
       (phase!=VerifyPhase::inactive && phase!=VerifyPhase::completed)) {
        err="verify: dense retirement requires idle full single-device owner"; return false;
    }
    return true;
#endif
}
bool Verifier::retire_prefill_dense(std::string& err) {
#ifndef STRATA_ENABLE_SYCL
    err="verify: dense bank requires SYCL"; return false;
#else
    using strata::sycl_backend::cleanup_fail_stop;
    const OnDevice on_device(device_);
    if(!can_retire_prefill_dense(err)) return false;
    int current=-1;
    if(cudaGetDevice(&current)!=cudaSuccess || current!=device_)
        cleanup_fail_stop("verify dense retirement device");
    if(!wait_commit(err)) cleanup_fail_stop("verify dense commit drain");
    if(cudaStreamSynchronize(cs_)!=cudaSuccess) cleanup_fail_stop("verify dense compute drain");
    if(cudaStreamSynchronize(copy_)!=cudaSuccess) cleanup_fail_stop("verify dense copy/callback drain");
    dense_retired_=true;head_recapture_checked_=true;
    auto destroy=[](cudaGraphExec_t& e) { if(e) {
        if(cudaGraphExecDestroy(e)!=cudaSuccess) cleanup_fail_stop("verify dense graph retirement");
        e=nullptr;
    }};
    for(auto& e:exec_) destroy(e);
    window_graphs_.clear(destroy);
    pcie_launched_=false;pcie_copy_recorded_=false;pcie_status_=cudaSuccess;
    work_launched_=false; work_status_=cudaSuccess; reached_.store(0);
    // wait_commit completed. commit_exec_ contains state copies only.
    return true;
#endif
}
bool Verifier::retire_prefill_canonical_commit(std::string& err) {
#ifndef STRATA_ENABLE_SYCL
    err="canonical commit retirement requires SYCL";return false;
#else
    if(!dense_retired_ || commit_pending_ || next_ || released_.load()) {
        err="canonical commit retirement requires drained exclusive dense lease";return false;
    }
    using strata::sycl_backend::cleanup_fail_stop;
    const OnDevice on_device(device_);
    if(cudaStreamSynchronize(cs_)!=cudaSuccess) cleanup_fail_stop("canonical commit owner drain");
    if(commit_exec_) {
        if(cudaGraphExecDestroy(commit_exec_)!=cudaSuccess) cleanup_fail_stop("canonical norm-bearing commit graph retirement");
        commit_exec_=nullptr;
    }
    // State snapshots, commit event, KV/GDN/QSA/PLE storage stay alive. Normal
    // capture_commit rebuilds this graph against restored canonical norm refs.
    return true;
#endif
}

bool Verifier::resume_prefill_dense(const NativeDense& native, std::string& err) {
    if(!dense_retired_ || head_detached_ || released_.load() || !wt_ ||
       native.residency()!=NativeDense::Residency::Full || native.packed_sources().empty()) {
        err="verify: dense resume requires complete restored native owner"; return false;
    }
    for(const auto& source:native.packed_sources()) {
        const auto* ref=wt_->find(source.name);
        if(!ref || ref->native_data!=source.original.native_data ||
           ref->native_q8_1!=source.original.native_q8_1 || ref->native_type!=source.original.native_type ||
           !ref->native_data || !ref->native_q8_1) {
            err="verify: dense resume publication mismatch"; return false;
        }
    }
    dense_retired_=false; return true; // weight graphs recapture lazily
}

bool Verifier::can_release_prefill_head(const NativeHead& head,std::string& err) const {
#ifndef STRATA_ENABLE_SYCL
    (void)head;err="head release requires SYCL";return false;
#else
    const auto phase=diag_window_.read().phase;
    if(dense_retired_ || head_detached_ || released_.load() || head_!=&head || !head.loaded() || head.head_detached() ||
       !g_ || !cs_ || !copy_ || max_t_!=4 || next_ || lb_!=0 || le_!=g_->n_layers ||
       (phase!=VerifyPhase::inactive && phase!=VerifyPhase::completed)) {
        err="verify: head release requires idle intact single-device native spec4 window";return false;
    }
    return true;
#endif
}
bool Verifier::retire_prefill_head(const NativeHead& head,std::string& err) {
#ifndef STRATA_ENABLE_SYCL
    (void)head;err="head release requires SYCL";return false;
#else
    using strata::sycl_backend::cleanup_fail_stop;
    const OnDevice on_device(device_);
    if(!can_release_prefill_head(head,err))return false;
    int current=-1;
    if(cudaGetDevice(&current)!=cudaSuccess || current!=device_)cleanup_fail_stop("verify head retirement owner device");
    if(!wait_commit(err))cleanup_fail_stop("verify outstanding commit completion before head detach");
    if(cudaStreamSynchronize(cs_)!=cudaSuccess)cleanup_fail_stop("verify compute drain before head detach");
    if(cudaStreamSynchronize(copy_)!=cudaSuccess)cleanup_fail_stop("verify copy/callback drain before head detach");
    head_detached_=true;head_recapture_checked_=true;
    release_head_bytes_=head.weight_bytes();release_head_row_=head.row_bytes();release_head_type_=head.type();
    release_head_decode_dpas_=head.decode_dpas_enabled();
    release_head_primary_packed_=head.primary_packed();
    auto destroy=[](cudaGraphExec_t& e){if(e){
        if(cudaGraphExecDestroy(e)!=cudaSuccess)cleanup_fail_stop("verify head graph retirement");
        e=nullptr;
    }};
    for(auto& e:exec_)destroy(e);
    window_graphs_.clear(destroy);
    pcie_launched_=false;pcie_copy_recorded_=false;pcie_status_=cudaSuccess;
    work_launched_=false;work_status_=cudaSuccess;reached_.store(0);
    // commit_exec_ contains only state commit operations, no output head. Its
    // event has completed; keeping it avoids destroying session-owned storage.
    return true;
#endif
}
bool Verifier::resume_prefill_head(const NativeHead& head,std::string& err) {
    if(dense_retired_ || !head_detached_ || released_.load() || head_!=&head || !head.loaded() || head.head_detached() ||
       head.weight_bytes()!=release_head_bytes_ || head.row_bytes()!=release_head_row_ || head.type()!=release_head_type_ ||
       head.decode_dpas_enabled()!=release_head_decode_dpas_ ||
       head.primary_packed()!=release_head_primary_packed_ ||
       (release_head_decode_dpas_ && !head.decode_dpas_ready())) {
        err="verify: head resume owner/format/state mismatch";return false;
    }
    head_detached_=false;return true; // windows recapture lazily; arenas remain unchanged
}

bool Verifier::retire_prefill_dense_and_head(const NativeHead& head,std::string& err) {
    // Both original entry contracts must pass while both owners are intact.
    // Head retirement drains the same compute/copy/commit readers and destroys
    // the same exec/segment/work/PCIe graphs as dense retirement. Publishing
    // the second lease flag adds no fallible operation or unretired reader.
    // Canonical norm-bearing commit retirement remains the caller's next step.
    if(!can_retire_prefill_dense(err) || !can_release_prefill_head(head,err))return false;
    if(!retire_prefill_head(head,err))return false;
    dense_retired_=true;
    return true;
}

bool Verifier::has_prefill_dense_head_lease(const NativeHead& head) const noexcept {
    return dense_retired_ && head_detached_ && head_==&head && !released_.load();
}

bool Verifier::resume_prefill_dense_and_head(const NativeDense& native,const NativeHead& head,std::string& err) {
    // Validate the union before either inference guard becomes readable. Never
    // temporarily clear one flag to enter an individual resume API.
    if(!has_prefill_dense_head_lease(head) || !wt_ || !head.loaded() || head.head_detached() ||
       head.weight_bytes()!=release_head_bytes_ || head.row_bytes()!=release_head_row_ ||
       head.decode_dpas_enabled()!=release_head_decode_dpas_ ||
       head.primary_packed()!=release_head_primary_packed_ ||
       (release_head_decode_dpas_ && !head.decode_dpas_ready()) ||
       head.type()!=release_head_type_ || native.residency()!=NativeDense::Residency::Full ||
       native.packed_sources().empty()) {
        err="verify: joint dense/head resume requires complete restored owners";return false;
    }
    for(const auto& source:native.packed_sources()) {
        const auto* ref=wt_->find(source.name);
        if(!ref || ref->native_data!=source.original.native_data ||
           ref->native_q8_1!=source.original.native_q8_1 || ref->native_type!=source.original.native_type ||
           !ref->native_data || !ref->native_q8_1) {
            err="verify: joint dense/head resume publication mismatch";return false;
        }
    }
    dense_retired_=false;
    head_detached_=false;
    return true; // both graph families recapture lazily against restored owners
}

Verifier::~Verifier() {
    g_verifiers.remove(this); // Wait for acquired callbacks before freeing any member.
#ifdef STRATA_ENABLE_SYCL
    if(dense_retired_ || head_detached_)strata::sycl_backend::cleanup_fail_stop("verify teardown while head detached");
    {
        // Every verifier owns borrowed graph/copy operands, including ordinary
        // windows. A sticky runtime error can refuse synchronization; it does
        // not authorize releasing those owners or returning from destruction.
        if(cs_ && cudaStreamSynchronize(cs_)!=cudaSuccess)strata::sycl_backend::cleanup_fail_stop("verify teardown compute drain");
        if(copy_ && cudaStreamSynchronize(copy_)!=cudaSuccess)strata::sycl_backend::cleanup_fail_stop("verify teardown copy drain");
        auto checked=[](cudaError_t status){if(status!=cudaSuccess)strata::sycl_backend::cleanup_fail_stop("verify checked owner teardown");};
        for(auto e:exec_)if(e)checked(cudaGraphExecDestroy(e));
        window_graphs_.clear([&](cudaGraphExec_t e){checked(cudaGraphExecDestroy(e));});
        if(pcie_copy_ready_)checked(cudaEventDestroy(pcie_copy_ready_));
        if(pcie_done_)checked(cudaEventDestroy(pcie_done_));
        if(commit_exec_)checked(cudaGraphExecDestroy(commit_exec_));
        if(layer_done_)checked(cudaEventDestroy(layer_done_));
        if(work_done_)checked(cudaEventDestroy(work_done_));
        if(commit_done_)checked(cudaEventDestroy(commit_done_));
        if(cs_)checked(cudaStreamDestroy(cs_));
        if(copy_)checked(cudaStreamDestroy(copy_));
        if(arena_)checked(cudaFree(arena_));
        void* hosts[]={h_tok_,h_step_,h_pos_,h_commit_,h_ple_,h_out_,h_x_,h_ids_,h_w_,h_seq_,h_flag_,h_ymiss_,h_flagA_,h_plan_,h_flagB_};
        for(auto h:hosts)if(h)checked(cudaFreeHost(h));
        for (auto* h : decode_t4_cpu_) if (h) checked(cudaFreeHost(h));
        return;
    }
#endif
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
#ifdef STRATA_ENABLE_SYCL
    window_graphs_.clear([](cudaGraphExec_t e){cudaGraphExecDestroy(e);});
    if (pcie_copy_ready_) cudaEventDestroy(pcie_copy_ready_);
    if (pcie_done_) cudaEventDestroy(pcie_done_);
    if (layer_done_) cudaEventDestroy(layer_done_);
    if (work_done_) cudaEventDestroy(work_done_);
#endif
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    if (cs_) cudaStreamDestroy(cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (arena_) cudaFree(arena_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

#ifdef STRATA_ENABLE_SYCL
bool Verifier::set_taps(const std::vector<int>& layers, std::string& err) {
    if (released_.load() || wt_ || g_ || arena_ || cs_ || copy_) {
        err = "verify taps: configure a fresh owner before init"; return false;
    }
    std::vector<int> seen;
    for (int layer : layers) {
        if (layer < 0 || std::find(seen.begin(), seen.end(), layer) != seen.end()) {
            err = "verify taps: negative or duplicate layer"; return false;
        }
        seen.push_back(layer);
    }
    tap_req_ = layers;
    return true;
}
#endif

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    if(released_.load()){err="verify: failed or released verifier; restart the engine";return false;}
    if(dense_retired_ || head_detached_){err="verify: init while head detached";return false;}
    if(head && head->primary_packed() && max_t!=4){err="verify: experimental sole-packed head requires spec4";return false;}
#ifdef STRATA_ENABLE_SYCL
    if (wt_ || g_ || cs_ || copy_) {
        err = "verify: init requires a fresh owner"; return false;
    }
    if (!tap_req_.empty()) {
        if (g.n_layers <= 0 || g.n_embd <= 0 || lb_ != 0 || (le_ >= 0 && le_ != g.n_layers)) {
            err = "verify taps: require the complete target on one device"; return false;
        }
        // The DFlash2 drafter is the only owner that requests target taps.
        const char* score_grid = std::getenv("STRATA_SYCL_DECODE_QSA_SCORE_GRID");
        if (score_grid && std::strcmp(score_grid, "0") != 0 && std::strcmp(score_grid, "1") != 0) {
            err = "verify: STRATA_SYCL_DECODE_QSA_SCORE_GRID must be 0 or 1"; return false;
        }
        decode_qsa_score_grid_ = score_grid && score_grid[0] == '1';
        tap_slot_.assign(size_t(g.n_layers), -1);
        for (size_t slot = 0; slot < tap_req_.size(); ++slot) {
            const int layer = tap_req_[slot];
            if (layer >= g.n_layers) { err = "verify taps: layer outside target"; return false; }
            tap_slot_[size_t(layer)] = int(slot);
        }
        const char* pack_queries = std::getenv("STRATA_SYCL_DECODE_QSA_PACK_QUERIES");
        if (pack_queries && std::strcmp(pack_queries, "0") != 0 && std::strcmp(pack_queries, "1") != 0) {
            err = "verify: STRATA_SYCL_DECODE_QSA_PACK_QUERIES must be 0 or 1"; return false;
        }
        decode_qsa_pack_queries_ = pack_queries && pack_queries[0] == '1';
    }
    if (hits.cache_owner && (!hits.cache_owner->scratch_tracking_enabled() || !hits.cache_owner->decode_ready() ||
        hits.cache_base != hits.cache_owner->device_slot(0) || hits.n_slots != hits.cache_owner->slots() ||
        hits.slot_off != hits.cache_owner->slot_offsets())) {
        err = "verify: tracked cache owner/base/offsets/admission mismatch"; return false;
    }
#endif
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
#ifdef STRATA_ENABLE_SYCL
    const char* kv_coalesced = std::getenv("STRATA_SYCL_DECODE_KV_COALESCED");
    if (kv_coalesced && std::strcmp(kv_coalesced, "0") != 0 && std::strcmp(kv_coalesced, "1") != 0) {
        err = "verify: STRATA_SYCL_DECODE_KV_COALESCED must be 0 or 1"; return false;
    }
    decode_kv_coalesced_ = kv_coalesced && std::strcmp(kv_coalesced, "1") == 0;
    const char* kv_compact = std::getenv("STRATA_SYCL_DECODE_KV_COMPACT");
    decode_kv_compact_ = VerifyCompactKvMode::off;
    if (kv_compact && std::strcmp(kv_compact, "0") != 0) {
        if (std::strcmp(kv_compact, "1") == 0) decode_kv_compact_ = VerifyCompactKvMode::all;
        else if (std::strcmp(kv_compact, "long") == 0) decode_kv_compact_ = VerifyCompactKvMode::long_context;
        else { err = "verify: STRATA_SYCL_DECODE_KV_COMPACT must be 0, 1 or long"; return false; }
    }
    const bool compact_kv_enabled = decode_kv_compact_ != VerifyCompactKvMode::off;
    if (compact_kv_enabled && (decode_kv_coalesced_ || tap_req_.empty() || max_t != 4)) {
        err = "verify: compact KV requires DFlash2 spec4 with the cooperative KV opt-in disabled"; return false;
    }
    if (decode_kv_coalesced_ || compact_kv_enabled) {
        try {
            if (strata::kernels::kv_stream_copy_group_cap_from_text(
                    std::getenv("STRATA_SYCL_KV_COPY_GROUPS")) != 0) {
                err = "verify: decode KV planner requires STRATA_SYCL_KV_COPY_GROUPS=0"; return false;
            }
        } catch (const std::invalid_argument& e) {
            err = std::string("verify: ") + e.what(); return false;
        }
    }
    const char* q6_columns = std::getenv("STRATA_SYCL_DECODE_Q6_COLUMNS");
    if (q6_columns && std::strcmp(q6_columns, "0") != 0 && std::strcmp(q6_columns, "1") != 0) {
        err = "verify: STRATA_SYCL_DECODE_Q6_COLUMNS must be 0 or 1"; return false;
    }
    decode_q6_columns_ = q6_columns && std::strcmp(q6_columns, "1") == 0;
    if (decode_q6_columns_ && !strata::kernels::native_mmvq_multi_exact()) {
        err = "verify: decode Q6 columns requires the exact MMVQ layout"; return false;
    }
    const char* q6_centering = std::getenv("STRATA_SYCL_DECODE_Q6_CENTERING");
    if (q6_centering && std::strcmp(q6_centering, "0") != 0 && std::strcmp(q6_centering, "1") != 0) {
        err = "verify: STRATA_SYCL_DECODE_Q6_CENTERING must be 0 or 1"; return false;
    }
    decode_q6_centering_ = q6_centering && std::strcmp(q6_centering, "1") == 0;
    if (decode_q6_centering_ && !decode_q6_columns_) {
        err = "verify: decode Q6 centering requires decode Q6 columns"; return false;
    }
    const char* q6_half = std::getenv("STRATA_SYCL_DECODE_Q6_NATIVE_HALF");
    if (q6_half && std::strcmp(q6_half, "0") != 0 && std::strcmp(q6_half, "1") != 0) {
        err = "verify: STRATA_SYCL_DECODE_Q6_NATIVE_HALF must be 0 or 1"; return false;
    }
    decode_q6_native_half_ = q6_half && std::strcmp(q6_half, "1") == 0;
    if (decode_q6_native_half_ && (!decode_q6_columns_ || decode_q6_centering_)) {
        err = "verify: decode Q6 native-half requires columns=1 and centering=0"; return false;
    }
    decode_q6_dpas_dense_ = parse_verify_q6_dense_dpas_mode(std::getenv("STRATA_SYCL_DECODE_Q6_DPAS_DENSE"));
    if (decode_q6_dpas_dense_ == VerifyQ6DenseDpasMode::invalid) {
        err = "verify: STRATA_SYCL_DECODE_Q6_DPAS_DENSE must be 0, 1 or reuse-high"; return false;
    }
    if (decode_q6_dpas_dense_ != VerifyQ6DenseDpasMode::off &&
        (!decode_q6_columns_ || decode_q6_centering_ || decode_q6_native_half_)) {
        err = "verify: decode Q6 dense-DPAS requires columns=1,centering=0,native-half=0"; return false;
    }
    const char* q6_dense_c5 = std::getenv("STRATA_SYCL_DECODE_Q6_DPAS_C5_10240");
    if (q6_dense_c5 && std::strcmp(q6_dense_c5, "0") != 0 && std::strcmp(q6_dense_c5, "1") != 0) {
        err = "verify: STRATA_SYCL_DECODE_Q6_DPAS_C5_10240 must be 0 or 1"; return false;
    }
    decode_q6_dpas_dense_c5_ = q6_dense_c5 && std::strcmp(q6_dense_c5, "1") == 0;
    if (decode_q6_dpas_dense_c5_ && !strata::kernels::native_mmvq_multi_exact()) {
        err = "verify: decode Q6 width-five DPAS requires the exact MMVQ layout"; return false;
    }
    const char* q6_audit = std::getenv("STRATA_SYCL_Q6_ROUTE_AUDIT");
    if (q6_audit && std::strcmp(q6_audit, "0") != 0 && std::strcmp(q6_audit, "1") != 0) {
        err = "verify: STRATA_SYCL_Q6_ROUTE_AUDIT must be 0 or 1"; return false;
    }
    q6_route_audit_ = q6_audit && std::strcmp(q6_audit, "1") == 0;
    const char* query_profile = std::getenv("STRATA_SYCL_QUERY_PROFILE");
    query_profile_enabled_ = query_profile && std::strcmp(query_profile, "1") == 0;
    reset_query_profile();
    const auto blob_bytes = strata::kernels::cpu::expert_layout().max_blob;
    if (!blob_bytes || blob_bytes > std::numeric_limits<size_t>::max() / kStagingBlobs) {
        err = "verify: invalid expert staging size";
        return false;
    }
    staging_blob_bytes_ = static_cast<size_t>(blob_bytes);
    const char* host_copy = std::getenv("STRATA_SYCL_VERIFY_ARENA_COPY");
    sink_.host_layer_copy = host_copy && std::strcmp(host_copy, "1") == 0;
#endif
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT || max_t > strata::kernels::cpu::MAXT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != 10 || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    for (uint32_t* flag : {h_flag_, h_flagA_, h_flagB_}) {
        if (reinterpret_cast<std::uintptr_t>(flag) % std::atomic_ref<uint32_t>::required_alignment != 0) {
            err = "verify: mapped host flag does not meet atomic_ref alignment";
            return false;
        }
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        hist_snap_ = b.take<float>(T * HS);
#ifdef STRATA_ENABLE_SYCL
        if (!tap_req_.empty()) tap_dev_ = b.take<float>(T * tap_req_.size() * N);
#endif
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
#ifdef STRATA_ENABLE_SYCL
    // The CUDA global-timer stamps have no SYCL counterpart.
    prof_on_ = false;
#endif
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
#ifdef STRATA_ENABLE_SYCL
    if (sink_.host_layer_copy)
        std::fprintf(stderr, "strata verify: ordinary-Arena copy enabled mode=0 staging_bytes=%zu arena_bytes=%llu\n",
                     staging_blob_bytes_ * kStagingBlobs, (unsigned long long)count.used);
#endif
    (void) TS;
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
#ifdef STRATA_ENABLE_SYCL
    const char* overlap = std::getenv("STRATA_SYCL_VERIFY_OVERLAP");
    overlap_gpu_ = overlap == nullptr || std::strcmp(overlap, "0") != 0;
    if (const char* text = std::getenv("STRATA_SYCL_DECODE_T4_SCHEDULE")) {
        const std::string_view mode(text);
        if (mode == "after-cpu") decode_t4_schedule_ = DecodeT4Schedule::after_cpu;
        else if (mode == "early") decode_t4_schedule_ = DecodeT4Schedule::early;
        else if (mode != "stock") {
            err = "verify: STRATA_SYCL_DECODE_T4_SCHEDULE must be stock, after-cpu or early";
            return false;
        }
    }
    const char* t4_audit = std::getenv("STRATA_SYCL_DECODE_T4_AUDIT");
    decode_t4_audit_ = t4_audit && std::strcmp(t4_audit, "1") == 0;
    if (const char* text = std::getenv("STRATA_SYCL_DECODE_T4_PREFIX_HELP")) {
        const std::string_view help(text);
        if (help == "1" && decode_t4_schedule_ == DecodeT4Schedule::early) {
            decode_t4_prefix_help_ = true;
        } else if (help != "0") {
            err = "verify: STRATA_SYCL_DECODE_T4_PREFIX_HELP needs 0 or 1 with the early T4 schedule";
            return false;
        }
    }
    const char* early = std::getenv("STRATA_SYCL_VERIFY_PCIE_EARLY");
    early_pcie_ = early && std::strcmp(early, "1") == 0;
    const char* audit = std::getenv("STRATA_SYCL_VERIFY_PCIE_EARLY_AUDIT");
    early_pcie_audit_ = audit && std::strcmp(audit, "1") == 0;
    if (early_pcie_) {
        if (!overlap_gpu_ || !sink_.host_layer_copy || !strata::kernels::cpu::expert_layout().native ||
            sink_.pcie_mode != 0) {
            err = "verify: early PCIe requires native ordinary-Arena copies and shared/hit overlap";
            return false;
        }
        if (cudaEventCreateWithFlags(&pcie_copy_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pcie_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: early PCIe event create failed";
            return false;
        }
        std::fprintf(stderr, "strata verify: early PCIe expert graph enabled mode=0 audit=%d\n",
                     int(early_pcie_audit_));
    }
    if (cudaEventCreateWithFlags(&layer_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&work_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: layer completion event create failed";
        return false;
    }
#endif
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        device_plan_ = v != nullptr && std::atoi(v) != 0;
#ifdef STRATA_ENABLE_SYCL
        device_plan_ = false; // Plans cross completed events; no mapped flag waits.
#endif
    }
    if (device_plan_) {
        bool ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); device_plan_ = false; }
    }
    if (!g_verifiers.add(this)) {
        err = "verify: watchdog callback registry capacity (16) exhausted";
        return false;
    }
    diag_verify_fn().store(&diag_active_verifier);
    release_gpu_fn().store(&release_live_verifiers);
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t,
                 (double) count.used / 1048576.0);
    return true;
}

#ifdef STRATA_ENABLE_SYCL
bool Verifier::configure_decode_t4_dispatch(bool local_plan_without_pcie, std::string& err) {
    if (decode_t4_schedule_ == DecodeT4Schedule::stock) return true;
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    if (local_plan_without_pcie && g_ && !tap_req_.empty() && max_t_ >= 4 && g_->n_embd == 2560 && ss_->k == 10 &&
        lb_ == 0 && le_ == g_->n_layers && !split_ && overlap_gpu_ && !early_pcie_ &&
        strata::kernels::cpu::expert_layout().native) {
        if (decode_t4_dispatch_) return true;
        for (int half = 0; half < 2; ++half) {
            if (!decode_t4_cpu_[half] &&
                !mapped(decode_t4_half_floats * sizeof(float), (void**) &decode_t4_cpu_[half],
                        (void**) &decode_t4_device_[half])) {
                err = "verify: decode T4 result allocation failed";
                return false;
            }
            if (!decode_t4_device_[half]) {
                err = "verify: incomplete decode T4 result allocation";
                return false;
            }
        }
        decode_t4_dispatch_ = true;
        return true;
    }
#endif
    (void) local_plan_without_pcie;
    err = "verify: decode T4 schedule requires a full native verifier, local expert plan and no PCIe share";
    return false;
}
#endif

const float* Verifier::final_R(int t) const {
    return released_.load() ? nullptr : R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd);
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err, VerifyInput input) {
    if(dense_retired_ || head_detached_){err="verify: head is detached for prompt";return false;}
    using namespace strata::kernels;
#ifdef STRATA_ENABLE_SYCL
    const char* gr_down4 = std::getenv("STRATA_SYCL_VERIFY_GR_DOWN4");
    const bool audit_gr_down4 = gr_down4 && input == VerifyInput::decode && T == 4;
    const bool use_gr_down4 = audit_gr_down4 && std::strcmp(gr_down4, "1") == 0;
    int gr_reads = 0, gr_down4_reads = 0;
    auto& graph_window = window_graphs_.at(input, T);
    graph_window.kv_scalar_calls = graph_window.kv_coalesced_calls = 0;
    graph_window.qsa_reference_calls = graph_window.qsa_grid_calls = 0;
    const bool qsa_score_grid = decode_verify_qsa_score_grid(decode_qsa_score_grid_, input, T, max_blocks_);
    graph_window.q6_reference_calls = graph_window.q6_columns_calls =
        graph_window.q6_centered_calls = graph_window.q6_native_half_calls = 0;
    graph_window.q6_dpas_head_calls = 0;
    graph_window.q6_packed_head_calls = 0;
    graph_window.q6_dpas_dense_calls.fill(0);
    graph_window.q6_dpas_dense_c5_calls = 0;
    graph_window.qsa_query_pack_calls = 0;
#endif
    auto window_mmvq = [&](int type, const void* weights, const void* x, float* y,
                           int n_in, int n_out, int columns, void* stream) {
#ifdef STRATA_ENABLE_SYCL
        const bool exact = native_mmvq_multi_exact();
        if (verify_q6_dpas_dense(decode_q6_dpas_dense_ != VerifyQ6DenseDpasMode::off,
                                 input, exact, type, n_in, n_out, columns)) {
            if (decode_q6_dpas_dense_ == VerifyQ6DenseDpasMode::reuse_high)
                component::q6_dpas_c4_canonical_reuse_high(weights, x, y, n_in, n_out, columns, stream);
            else
                component::q6_dpas_c4_canonical(weights, x, y, n_in, n_out, columns, stream);
            ++graph_window.q6_dpas_dense_calls[verify_q6_dense_dpas_index(n_in, n_out)];
            return;
        }
        if (verify_q6_dpas_dense_c5(decode_q6_dpas_dense_c5_, input, exact, type, n_in, n_out, T, columns)) {
            component::q6_dpas_c5_canonical(weights, x, y, n_in, n_out, columns, stream);
            ++graph_window.q6_dpas_dense_c5_calls;
            return;
        }
        if (verify_q6_columns(decode_q6_columns_, input, exact, type, n_in, n_out, columns)) {
            // The outer policy already established the exact Q81 layout.
            VerifyQ6Route route = VerifyQ6Route::columns;
            if (verify_q6_native_half(decode_q6_native_half_, input, true,
                                      type, n_in, n_out, columns)) {
                native_q6_k_native_half_columns_mmvq(weights, x, y, n_in, n_out, columns, stream);
                ++graph_window.q6_native_half_calls;
                route = VerifyQ6Route::native_half;
            } else if (verify_q6_centering(decode_q6_centering_, input, true,
                                    type, n_in, n_out, columns)) {
                native_q6_k_centered_columns_mmvq(weights, x, y, n_in, n_out, columns, stream);
                ++graph_window.q6_centered_calls;
                route = VerifyQ6Route::centered;
            } else {
                native_q6_k_columns_mmvq(weights, x, y, n_in, n_out, columns, stream);
            }
            ++graph_window.q6_columns_calls;
            if (q6_route_audit_) graph_window.record_q6(n_in, n_out, columns, route);
            return;
        }
        if (type == 14) {
            ++graph_window.q6_reference_calls;
            if (q6_route_audit_)
                graph_window.record_q6(n_in, n_out, columns, VerifyQ6Route::reference);
        }
#endif
        native_mmvq(type, weights, x, y, n_in, n_out, columns, stream);
    };
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2) ? 2 : 1;
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
#ifdef STRATA_ENABLE_SYCL
    static const bool decode_combine_mapped_rows = [] {
        const char* value = std::getenv("STRATA_SYCL_DECODE_MOE_COMBINE_MAPPED");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool decode_combine = decode_combine_mapped_rows && input == VerifyInput::decode &&
        T == 4 && G == 1 && N == 2560 && K == 10 && dec_batch &&
        native_moe_combine_enabled() && !device_plan_;
    const bool decode_t4 = decode_t4_window(input, T);
    if (decode_t4 && (G != 1 || !dec_batch || !native_moe_combine_enabled())) {
        err = "verify: decode T4 schedule requires batched native combine";
        return false;
    }
#endif
    auto stamp = [&](int64_t l, int i, int grp) { if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs); };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    groups_[T] = G;

    // ---- the window's inputs, from mapped staging
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, cs);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    if (ple_on) copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(Rt(t), hand_in_ + (size_t) t * HB, HC * N, cs);
            copy_from_mapped(bo_ + (size_t) t * N, hand_in_ + (size_t) t * HB + HC * N, N, cs);
            copy_from_mapped(inj2_ + (size_t) t * HC, hand_in_ + (size_t) t * HB + HC * N + N, HC, cs);
        }
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // Shared work reads only device activation rows. Host routing payloads
    // have already been copied by pre(), so the CPU may consume those copies.
    auto shared = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const float* xm = mixed_ + (size_t) tb * N;
        const LayerView v(wt, l);
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = xq_;
            if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, cs);   // contiguous rows
            else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, cs);
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, cs);
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
        }
        if (strata::kernels::cpu::expert_layout().native)
            quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
        else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    auto publish_rows = [&](int tb, int n) {
        doorbell_publish(mixed_ + tb * N, ids_ + tb * K, w_ + tb * K, (int64_t) n * N,
                         (int64_t) n * K, m_x_ + tb * N, m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
    };

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp, int tb, int te, bool publish) -> bool {
        const int n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            for (int t = tb; t < te; ++t) {
                gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                try {
                    ple_block(ple_ + t * N, Rt(t), ss.ple.hist, ss.ple.w, po, ss.ple.scratch, cs);
                    ple_history_advance(ss.ple.hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, ss.ple.hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
            }
            float* workspace = xn_ + (size_t) tb * HC * N;
            auto* stamps = (prof_on_ && grp == 0) ? prof_ : nullptr;
#ifdef STRATA_ENABLE_SYCL
            if (audit_gr_down4) ++gr_reads;
            if (use_gr_down4 && n == 4 && !stamps) {
                fused_gr_read_decode4_down(fa, workspace, cs);
                ++gr_down4_reads;
                return;
            }
#endif
            fused_gr_read_multi(fa, n, workspace, cs, stamps, (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        gr_read_group(0, pending, inj2_, inj_);
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                window_mmvq(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C, n, cs);
                stamp(l, 2, grp);
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb);
                stamp(l, 3, grp);
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                window_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, cs);
                stamp(l, 5, grp);
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, nullptr, cs, tb);
                stamp(l, 6, grp);
                native_quantize_q8_1(y_ + (size_t) tb * ZV, xq_, (int) ZV, n, cs);
                window_mmvq(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n, cs);
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, cs);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, cs);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && !st.kv_q4;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, cs);
                else for (int t = tb; t < te; ++t)
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
                window_mmvq(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                window_mmvq(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n, cs);
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
                for (int t = tb; t < te; ++t) {
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int t = tb; t < te; ++t)
                    native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              rope_scaling(), cs);
                stamp(l, 9, grp);
                window_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD),
                            n, cs);
                if (qb) {
#ifdef STRATA_ENABLE_SYCL
                    if (decode_qsa_pack_queries_ && input == VerifyInput::decode &&
                        T == 4 && n == 4 && NH == 24 && HD == 256) {
                        decode_qsa_pack_queries(qfull_ + tb * NH * 2 * HD, qcur_ + tb * NH * HD, (int) (n * NH), cs);
                        ++graph_window.qsa_query_pack_calls;
                    } else
#endif
                    if (cudaMemcpy2DAsync(qcur_ + tb * NH * HD, (size_t) HD * 4, qfull_ + tb * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) (n * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);   // <Hq, Hk> = <q, k>
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                              N, IQ * ID, n, cs);
                    norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
                } else {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    if (st.kv_rot) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
                }
                for (int t = tb; t < te; ++t) {
                    float* qx = qidx_ + t * IQ * ID;
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                }
                }
                stamp(l, 10, grp);
#ifdef STRATA_ENABLE_SYCL
                if (qsa_score_grid) {
                    qsa_block_scores_decode_grid(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID,
                        step_ + tb * kStepCount, n, max_blocks_, s, scores_ + (size_t) tb * max_blocks_, cs);
                    ++graph_window.qsa_grid_calls;
                } else
#endif
                {
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount,
                                     n, max_blocks_, s, scores_ + (size_t) tb * max_blocks_, cs);
#ifdef STRATA_ENABLE_SYCL
                    ++graph_window.qsa_reference_calls;
#endif
                }
                qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                               sel_ + (size_t) tb * cap_, cs);
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
#ifdef STRATA_ENABLE_SYCL
                const VerifyKvShape kv_shape{n, st.map.n_blocks, st.map.n_slots,
                    s.page_size, s.n_head_kv, s.head_dim, cap_,
                    st.kv_mode == 1 && qsa_kv_format(st) == kKvInt8};
                if (decode_verify_compact_kv(graph_window.compact_kv, input, T, kv_shape)) {
                    decode_kv_stream_resolve_compact_misses(st.map, qsa_attn_pools(st), st.host,
                        kKvInt8, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                        n, cap_, s, cs, 0);
                    ++graph_window.kv_compact_calls;
                } else if (decode_verify_coalesced_kv(decode_kv_coalesced_, input, kv_shape)) {
                    decode_kv_stream_resolve_coalesced(st.map, qsa_attn_pools(st), st.host,
                        kKvInt8, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                        n, cap_, s, cs, 0);
                    ++graph_window.kv_coalesced_calls;
                } else {
                    qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                    if (st.kv_mode == 1) ++graph_window.kv_scalar_calls;
                }
#else
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
#endif
                stamp(l, 12, grp);
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                native_quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, cs);
                window_mmvq(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n, cs);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        gr_read_group(1, true, inj_, inj2_);
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                          (uint32_t) ((l - lb_) * G + grp + 1), cs);
        if (publish) publish_rows(tb, n);
        stamp(l, 17, grp);
#ifdef STRATA_ENABLE_SYCL
        if (overlap_gpu_) return true;
#endif
        return shared(l, grp);
    };

    auto post_state = [&](int64_t l, int grp, int tb, int te) {
        const int n = te - tb;
        stamp(l, 24, grp);
        if (l == g.n_layers - 1) {
            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
#ifdef STRATA_ENABLE_SYCL
        if (tap_dev_ && tap_slot_[size_t(l)] >= 0) {
            const int64_t stride = int64_t(tap_req_.size()) * N;
            float* destination = tap_dev_ + int64_t(tb) * stride + int64_t(tap_slot_[size_t(l)]) * N;
            if (l == g.n_layers - 1)
                df2_tap_rows(Rt(tb), destination, stride, N, int(HC), n, cs);
            else
                df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC,
                           destination, stride, n, N, int(HC), cs);
        }
#endif
    };

    auto project_group = [&](int64_t l, int grp, const unsigned long long* gp,
                             const int32_t* gs, const int32_t* gn, int64_t gy = 0) {
        const int tb = tb_[grp], n = te_[grp] - tb;
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        const int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_dst = pl + 4 + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                  nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out, cs, gy);
        } else {
            moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                           hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, hit_out, cs);
        }
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
#ifdef STRATA_ENABLE_SYCL
        if (!overlap_gpu_) {
#endif
        if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
            wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
            copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
        } else {
#ifndef STRATA_ENABLE_SYCL
            wait_flag_ge(m_flagA_, ring, cs);                  // the pool published this group's GPU plan
#endif
            copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        }
#ifdef STRATA_ENABLE_SYCL
        }
#endif
        stamp(l, 19, grp);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // The VRAM groups now; the PCIe groups once the copy engine has landed them.
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy) {
            project_group(l, grp, gp, gs, gn, gy);
        };
#ifdef STRATA_ENABLE_SYCL
        if (!overlap_gpu_)
#endif
            grouped(p_ptr, p_start, p_counts, 0);
        stamp(l, 20, grp);
        if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
        else {
#ifndef STRATA_ENABLE_SYCL
            wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
#endif
        }
#ifdef STRATA_ENABLE_SYCL
        if (!early_pcie_) {
#endif
        if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
            const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
            uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
            fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
        }
        stamp(l, 21, grp);
        // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
        // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
        grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows);
        stamp(l, 22, grp);
#ifdef STRATA_ENABLE_SYCL
        }
#endif
#ifdef STRATA_ENABLE_SYCL
        if (decode_combine) {
            // The original layer boundary has already joined the CPU callback,
            // staged copies and resident expert projections before this post.
            try {
                decode_moe_combine_mapped_rows(m_ymiss_ + (size_t) tb * K * N, hit_out,
                    p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, cs);
            } catch (const std::exception& e) {
                err = "verify decode mapped MoE combine: " + std::string(e.what());
                return false;
            }
        } else
#endif
        {
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
#ifndef STRATA_ENABLE_SYCL
                wait_flag_ge(m_flag_, ring, cs);               // the CPU's share is in the mapped rows
#endif
                stamp(l, 23, grp);
                if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            moe_hit_add(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, cap, N, cs);
            if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
                try {
                    native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else
            for (int t = tb; t < te; ++t) {
                MoEBuffers mb = ss.moe;
                mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
                if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
            }
        }
        post_state(l, grp, tb, te);
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp, tb_[grp], te_[grp], true)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
#ifdef STRATA_ENABLE_SYCL
            // Nothing submitted here may read the host plan/results before the
            // caller completes the preceding segment and serves this group.
            if (!end_segment(T, err, input)) return false;
            if (overlap_gpu_) {
                if (begin_verify_capture(cs, T) != cudaSuccess) {
                    err = "verify: begin shared/hit capture failed";
                    return false;
                }
                if (!shared(l, grp)) return false;
                int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                const int64_t capx = (int64_t) max_t_ * K;
                const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
                project_group(l, grp, (const unsigned long long*) (pl + ptr_off), pl + 4, pl);
                if (!end_segment(T, err, input, SegmentKind::resident)) return false;
                if (early_pcie_) {
                    if (begin_verify_capture(cs, T) != cudaSuccess) {
                        err = "verify: begin PCIe expert capture failed";
                        return false;
                    }
                    // The same projection and scratch as post(), serialized
                    // behind resident work on cs_. Only its enqueue moves.
                    project_group(l, grp, (const unsigned long long*) (pl + ptr_off) + capx,
                                  pl + ptr_off + 4 * capx, pl + 2, kPcieGroupRows);
                    if (!end_segment(T, err, input, SegmentKind::pcie)) return false;
                }
            }
            if (begin_verify_capture(cs, T) != cudaSuccess) {
                err = "verify: begin layer segment capture failed";
                return false;
            }
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
            const auto& formats = strata::kernels::cpu::expert_layout().fmt;
            const bool split_layer = decode_t4 && static_cast<size_t>(l) < formats.size() &&
                strata::kernels::cpu::ExpertPool::supports_decode_native_by_expert(formats[size_t(l)]);
            if (split_layer) {
                auto pair = [&](int half) {
                    const int tb = half * 2;
                    try {
                        decode_moe_combine_mapped_half(tb, decode_t4_device_[half], hit_out_,
                            plan_ + 4 + max_t_ * K + 1, plan_ + 1,
                            w_ + tb * K, shared_ + tb * N, bo_ + tb * N, cs);
                    } catch (const std::exception& e) {
                        err = std::string("verify decode T4 combine: ") + e.what();
                        return false;
                    }
                    post_state(l, half, tb, tb + 2);
                    return l + 1 >= le_ || pre(l + 1, half, tb, tb + 2, false);
                };
                if (!pair(0) || !end_segment(T, err, input, SegmentKind::first_pair)) return false;
                if (begin_verify_capture(cs, T) != cudaSuccess) {
                    err = "verify: begin second decode T4 segment failed";
                    return false;
                }
                if (!pair(1)) return false;
                if (l + 1 < le_) publish_rows(0, T);
                continue;
            }
            // The sparse graph family is indexed by dispatch step. Stock
            // steps keep their full-width post and next-layer pre-mixer.
            if (decode_t4) graph_window.first_pair.push_back(nullptr);
#endif
#endif
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp, tb_[grp], te_[grp], true)) return false;
        }
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(hand_out_ + (size_t) t * HB, Rt(t), HC * N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N, bo_ + (size_t) t * N, N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N + N, inj2_ + (size_t) t * HC, HC, cs);
        }
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        for (int t = 0; t < T; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = head_mixed_ + t * N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(wt, g, bb, cs, err)) return false;
            } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                return false;
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
#ifdef STRATA_ENABLE_SYCL
                if(head_->primary_packed()) {
                    head_->run_packed_columns(xq_,head_logits_,T,cs);
                    ++graph_window.q6_packed_head_calls;
                } else if (verify_q6_dpas_head(head_->decode_dpas_ready(), input, native_mmvq_multi_exact(),
                    head_->type(), int(N), int(n_vocab_), T, T == 5 && decode_q6_c5_head_enabled())) {
                    if (T == 4) {
                        head_->run_decode_c4(xq_, head_logits_, cs);
                    } else {
                        component::q6_dpas_c5_canonical(head_->weights(), xq_, head_logits_, int(N), int(n_vocab_), T, cs);
                    }
                    ++graph_window.q6_dpas_head_calls;
                } else
#endif
                window_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
    }
    stamp(g.n_layers, 1, 0);
#ifdef STRATA_ENABLE_SYCL
    if (audit_gr_down4)
        std::fprintf(stderr, "strata verify decode GR: T=4 batched_down=%d reads=%d\n", gr_down4_reads, gr_reads);
    if (input == VerifyInput::decode && T == 4 && std::getenv("STRATA_TRACE"))
        std::fprintf(stderr, "strata verify decode MoE combine: T=4 fused=%lld layers=%lld\n",
                     static_cast<long long>(decode_combine ? le_ - lb_ : 0),
                     static_cast<long long>(le_ - lb_));
#endif
    return true;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "", "", ""};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

#ifdef STRATA_ENABLE_SYCL
bool Verifier::end_segment(int T, std::string& err, VerifyInput input, SegmentKind kind) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (ce != cudaSuccess) {
        if(head_recapture_checked_)strata::sycl_backend::cleanup_fail_stop("verify head recapture end segment");
        err = std::string("verify: end segment capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const auto clock_config = segment_clocks::configuration();
    const bool timed_graph = kind == SegmentKind::layer || (kind == SegmentKind::resident && clock_config.resident);
    const bool profile = timed_graph && !decode_t4_window(input, T) &&
        decode_clock_geometry(input, T, split_, lb_, le_, g_->n_layers) && clock_config.device;
    const cudaError_t ie = profile ? strata::sycl_backend::compat::graph_instantiate_profiled(&exec, graph)
                                   : cudaGraphInstantiate(&exec, graph, 0);
    if(head_recapture_checked_ && ie!=cudaSuccess)strata::sycl_backend::cleanup_fail_stop("verify head segment instantiate");
    const auto destroyed=cudaGraphDestroy(graph);
    if(head_recapture_checked_ && destroyed!=cudaSuccess)strata::sycl_backend::cleanup_fail_stop("verify head source graph destroy");
    if (ie != cudaSuccess) {
        err = std::string("verify: instantiate segment: ") + cudaGetErrorString(ie);
        return false;
    }
    auto& window = window_graphs_.at(input, T);
    auto& target = kind == SegmentKind::pcie ? window.pcie :
                   kind == SegmentKind::resident ? window.resident :
                   kind == SegmentKind::first_pair ? window.first_pair : window.layer;
    try { target.push_back(exec); }
    catch (...) {
        if (cudaGraphExecDestroy(exec) != cudaSuccess)
            strata::sycl_backend::cleanup_fail_stop("verify unowned phase segment retirement");
        throw;
    }
    return true;
}
#endif

bool Verifier::capture(int T, std::string& err, VerifyInput input, bool compact_kv) try {
    if(dense_retired_ || head_detached_){err="verify: head is detached for prompt";return false;}
#ifdef STRATA_ENABLE_SYCL
    auto& window = window_graphs_.at(input, T);
    if (window.reusable_for_kv(compact_kv)) {
        if (q6_route_audit_) ++window.q6_cache_hits;
        return true;
    }
    if (window.ready) {
        // A context can grow past residency, or a new request can go back
        // below it. Replace only this window after its readers have drained.
        using strata::sycl_backend::cleanup_fail_stop;
        if (!wait_commit(err)) cleanup_fail_stop("verify KV route commit drain");
        if (cudaStreamSynchronize(cs_) != cudaSuccess) cleanup_fail_stop("verify KV route compute drain");
        if (cudaStreamSynchronize(copy_) != cudaSuccess) cleanup_fail_stop("verify KV route copy drain");
        if (released_.load()) { err = "verify: released during KV route drain"; return false; }
        const bool previous_compact_kv = window.compact_kv;
        window.clear([](cudaGraphExec_t exec) {
            if (cudaGraphExecDestroy(exec) != cudaSuccess) cleanup_fail_stop("verify KV route graph retirement");
        });
        std::fprintf(stderr, "strata verify KV_COMPACT_SWITCH: tokens=%d old=%d new=%d\n",
                     T, int(previous_compact_kv), int(compact_kv));
    }
    if (q6_route_audit_ && q6_capture_sequence_ == std::numeric_limits<uint64_t>::max()) {
        err = "verify: Q6 capture identity exhausted"; return false;
    }
    if (!window.layer.empty() || !window.resident.empty() || !window.pcie.empty() || !window.first_pair.empty()) {
        err = "verify: incomplete phase graph cache"; return false;
    }
    const auto capture_start = Clock::now();
    if (begin_verify_capture(cs_, T) != cudaSuccess) {
        if(head_recapture_checked_)strata::sycl_backend::cleanup_fail_stop("verify head recapture begin");
        err = "verify: begin capture failed";
        return false;
    }
    window.compact_kv = compact_kv;
    const bool recorded = record_window(T, cs_, err, input) && end_segment(T, err, input);
    const size_t steps = static_cast<size_t>(le_ - lb_) * static_cast<size_t>(groups_[T]);
    if (!recorded || window.layer.size() != steps + 1 ||
        window.resident.size() != (overlap_gpu_ ? steps : 0) ||
        window.pcie.size() != (overlap_gpu_ && early_pcie_ ? steps : 0) ||
        window.first_pair.size() != (decode_t4_window(input, T) ? steps : 0)) {
        if (recorded) err = "verify: incomplete phase graph families";
        if(head_recapture_checked_)strata::sycl_backend::cleanup_fail_stop("verify head window recapture incomplete");
        // A failed kernel may leave the current segment recording. Close it
        // before releasing already finalized segments; a later call can retry.
        cudaGraph_t unfinished = nullptr;
        cudaStreamEndCapture(cs_, &unfinished);
        if (unfinished && cudaGraphDestroy(unfinished) != cudaSuccess)
            strata::sycl_backend::cleanup_fail_stop("verify incomplete source phase graph retirement");
        cudaGetLastError();
        window.clear([](cudaGraphExec_t e) {
            if (cudaGraphExecDestroy(e) != cudaSuccess)
                strata::sycl_backend::cleanup_fail_stop("verify incomplete phase capture retirement");
        });
        return false;
    }
    window.ready = true;
    if (q6_route_audit_) window.q6_capture_id = ++q6_capture_sequence_;
    std::fprintf(stderr, "strata verify: captured the %d-token window in %zu event-completed segments\n",
                 T, window.layer.size());
    if (!tap_req_.empty())
        std::fprintf(stderr, "strata verify QSA_SCORE: phase=%s tokens=%d reference_calls=%llu grid_calls=%llu\n",
                     input == VerifyInput::prompt ? "prompt" : "decode", T,
                     static_cast<unsigned long long>(window.qsa_reference_calls),
                     static_cast<unsigned long long>(window.qsa_grid_calls));
    std::fprintf(stderr, "strata verify: phase=%s tokens=%d q6_reference_calls=%llu q6_columns_calls=%llu\n",
                 input == VerifyInput::prompt ? "prompt" : "decode", T,
                 static_cast<unsigned long long>(window.q6_reference_calls),
                 static_cast<unsigned long long>(window.q6_columns_calls));
    if (input == VerifyInput::decode && T == 4 && decode_q6_dpas_dense_ != VerifyQ6DenseDpasMode::off) {
        // Capture-time dispatch evidence for clean serving comparisons.
        const auto& calls = window.q6_dpas_dense_calls;
        const char* kernel = decode_q6_dpas_dense_ == VerifyQ6DenseDpasMode::reuse_high ? "reuse-high" : "canonical";
        std::fprintf(stderr, "strata verify Q6_DPAS_C4: implementation=%s calls=%llu,%llu,%llu,%llu\n",
                     kernel, static_cast<unsigned long long>(calls[0]), static_cast<unsigned long long>(calls[1]),
                     static_cast<unsigned long long>(calls[2]), static_cast<unsigned long long>(calls[3]));
    }
    if (!tap_req_.empty() && input == VerifyInput::decode && T == 4)
        std::fprintf(stderr, "strata verify QSA_QUERY_PACK: phase=decode tokens=4 calls=%llu\n",
                     static_cast<unsigned long long>(window.qsa_query_pack_calls));
    std::fprintf(stderr, "strata verify KV_PLAN: phase=%s tokens=%d enabled=%d scalar_calls=%llu coalesced_calls=%llu\n",
                 input == VerifyInput::prompt ? "prompt" : "decode", T, int(decode_kv_coalesced_),
                 static_cast<unsigned long long>(window.kv_scalar_calls),
                 static_cast<unsigned long long>(window.kv_coalesced_calls));
    if (!tap_req_.empty())
        std::fprintf(stderr, "strata verify KV_COMPACT: phase=%s tokens=%d enabled=%d calls=%llu\n",
                     input == VerifyInput::prompt ? "prompt" : "decode", T, int(decode_kv_compact_ != VerifyCompactKvMode::off),
                     static_cast<unsigned long long>(window.kv_compact_calls));
    std::fprintf(stderr, "strata verify centering: phase=%s tokens=%d enabled=%d centered_calls=%llu columns_calls=%llu\n",
                 input == VerifyInput::prompt ? "prompt" : "decode", T, decode_q6_centering_ ? 1 : 0,
                 static_cast<unsigned long long>(window.q6_centered_calls),
                 static_cast<unsigned long long>(window.q6_columns_calls));
    std::fprintf(stderr, "strata verify native-half: phase=%s tokens=%d enabled=%d native_half_calls=%llu columns_calls=%llu\n",
                 input == VerifyInput::prompt ? "prompt" : "decode", T, decode_q6_native_half_ ? 1 : 0,
                 static_cast<unsigned long long>(window.q6_native_half_calls),
                 static_cast<unsigned long long>(window.q6_columns_calls));
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
        std::fprintf(stderr, "strata verify: capture %d tokens %.3f ms, free VRAM %.1f MiB\n",
                     T, ms_since(capture_start), double(free_bytes) / (1024 * 1024));
    if (overlap_gpu_)
        std::fprintf(stderr, "strata verify: %zu shared/hit graphs can overlap CPU experts\n", window.resident.size());
    return true;
#else
    (void) compact_kv;
    if (exec_[T] != nullptr) return true;
    if (begin_verify_capture(cs_, T) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr, input);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if !defined(STRATA_USE_HIP)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
    }
#endif
    const cudaError_t ie = cudaGraphInstantiate(&exec_[T], graph, 0);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_[T], cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s)\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
#endif
} catch (...) {
#ifdef STRATA_ENABLE_SYCL
    if(head_recapture_checked_)strata::sycl_backend::cleanup_fail_stop("verify head recapture exception");
    // No captured operation has been submitted yet. Close a possibly active
    // recording and retire all finalized segments; a partial cache cannot
    // become a successful cache hit on a later request.
    cudaGraph_t unfinished = nullptr;
    cudaStreamEndCapture(cs_, &unfinished);
    if (unfinished && cudaGraphDestroy(unfinished) != cudaSuccess)
        strata::sycl_backend::cleanup_fail_stop("verify exceptional source phase graph retirement");
    cudaGetLastError();
    window_graphs_.at(input, T).clear([](cudaGraphExec_t e) {
        if (cudaGraphExecDestroy(e) != cudaSuccess)
            strata::sycl_backend::cleanup_fail_stop("verify exceptional phase capture retirement");
    });
#endif
    throw;
}


bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (begin_verify_capture(cs_, 0) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_);
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int64_t t = 0; t < MT; ++t)
                    native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              rope_scaling(), cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err, VerifyInput input) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    if(dense_retired_ || head_detached_){err="verify: run while head detached";return false;}
#ifdef STRATA_ENABLE_SYCL
    CacheReader cache_reader;
    if (!enter_cache_reader(hits_, cache_reader, err)) return false;
#endif
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (!valid_verify_input(input)) { err = "verify: input phase out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window failed or was released; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // Publish the participating chain before capture. Later stages are preparing,
    // not rescue targets until their own flags have been staged and work can spin.
    for (Verifier* v = this; v; v = v->next_) {
        const auto prior = v->diag_window_.read();
        if (prior.phase != VerifyPhase::preparing || prior.tokens != T || prior.position != pos0)
            v->diag_window_.begin(T, pos0);
    }
    struct WindowScope {
        Verifier* first;
        ~WindowScope() {
            for (Verifier* v = first; v; v = v->next_) {
                const auto phase = v->diag_window_.read().phase;
                if (phase == VerifyPhase::preparing || phase == VerifyPhase::running || phase == VerifyPhase::finishing)
                    v->diag_window_.phase(VerifyPhase::failed);
            }
        }
        void drained() { first->diag_window_.phase(VerifyPhase::finishing); }
        void finish() { first->diag_window_.phase(VerifyPhase::completed); }
    } window_scope{this};
#ifdef STRATA_ENABLE_SYCL
    namespace service = strata::sycl_backend::decode_service_profile;
    const bool decode_t4 = decode_t4_window(input, T);
    auto* segment_request = segment_clocks::active;
    const bool sample_window = segment_request && !decode_t4 &&
        decode_clock_geometry(input, T, split_, lb_, le_, g.n_layers) && segment_request->sample_next_window();
    const bool sample_segments = sample_window && segment_clocks::configuration().device;
    const bool sample_resident = sample_segments && segment_clocks::configuration().resident;
    const auto window_start = sample_window ? Clock::now() : Clock::time_point{};
    const char* route_snapshot_path = sample_window ? segment_request->route_snapshot_path() : nullptr;
    std::unique_ptr<DecodeRouteSnapshot> route_snapshot;
    if (route_snapshot_path) {
        constexpr int layer = DecodeRouteSnapshot::layer;
        const char* native_capture = std::getenv("STRATA_SYCL_VERIFY_NATIVE_CAPTURE");
        if (!native_capture || std::strcmp(native_capture, "0") != 0 || pos0 < 0 ||
            T != DecodeRouteSnapshot::width || g.n_embd != DecodeRouteSnapshot::embedding ||
            ss.k != DecodeRouteSnapshot::top_k || g.n_expert != DecodeRouteSnapshot::experts ||
            tap_req_.empty() || std::find(tap_req_.begin(), tap_req_.end(), layer) != tap_req_.end() ||
            strata::kernels::cvec().loaded() || is_qsa_layer(g, layer) || !is_qsa_layer(g, layer + 1) ||
            next_ || !pool || !overlap_gpu_ || early_pcie_ || !h_x_ || !h_ids_ || !h_w_) {
            err = "verify: decode route snapshot needs the ordinary four-token DFlash2 handoff";
            return false;
        }
        route_snapshot.reset(new DecodeRouteSnapshot);
    }
    const bool compact_kv = select_verify_compact_kv(decode_kv_compact_, input, T, pos0);
    if (!service::measure(service::capture_setup, [&] {
            return capture(T, err, input, compact_kv) && capture_commit(err);
        })) return false;
    service::Part stage_service(service::staging);
#else
    if (!capture(T, err, input, false) || !capture_commit(err)) return false;
#endif
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) (pos0 + t);
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) (pos0 + t);
    }
    if (ss.ple.ready() && ple_stage()) {
        uint32_t rows[kVerifyMaxT * PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!ss.ple.table->gather_batch(rows, (size_t) T, h_ple_, err)) return false;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    host_flag_store(h_flag_, 0);
    host_flag_store(h_flagA_, 0);
    host_flag_store(h_flagB_, 0);
#ifdef STRATA_ENABLE_SYCL
    reached_.store(0);
#endif
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
#ifdef STRATA_ENABLE_SYCL
    last_input_ = input; // Fixed until all callbacks and this window have drained.
#endif
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
#ifdef STRATA_ENABLE_SYCL
    stage_service.finish();
#endif
    VDBG("staged; launching\n");
    diag_window_.phase(VerifyPhase::running); // Rescuable before the potentially blocking launch.
#ifdef STRATA_ENABLE_SYCL
    const cudaError_t le = service::measure(service::graph_submission, [&] {
        return strata::sycl_backend::compat::graph_launch_with_completion(
            window_graphs_.at(input, T).layer[0], cs_, layer_done_);
    });
#else
    const cudaError_t le = cudaGraphLaunch(exec_[T], cs_);
#endif
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#ifdef STRATA_ENABLE_SYCL
    if (q6_route_audit_) ++window_graphs_.at(input, T).q6_replay_started;
#endif
    (void) cudaStreamQuery(cs_);
    VDBG("launched\n");
#ifndef STRATA_ENABLE_SYCL
    volatile uint32_t* const seq = h_seq_;
#endif
    uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = (le_ - lb_) * G;
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    struct DecodeT4Pair {
        Verifier* verifier;
        cudaGraphExec_t first = nullptr;
        cudaError_t status = cudaSuccess;
        bool pool_ready = false, submitted = false, dispatch_completed = false;
        int caller_prefix_jobs = 0;

        void submit_first() noexcept {
            if (submitted || !verifier->work_launched_ ||
                verifier->work_status_ != cudaSuccess ||
                verifier->released_.load()) {
                status = cudaErrorInvalidValue;
                return;
            }
            std::memcpy(verifier->decode_t4_cpu_[0], verifier->h_ymiss_,
                        decode_t4_half_floats * sizeof(float));
            submitted = true;
            status = cudaGraphLaunch(first, verifier->cs_);
        }
        static void ready(void* context) noexcept {
            auto& pair = *static_cast<DecodeT4Pair*>(context);
            pair.pool_ready = true;
            if (pair.verifier->decode_t4_schedule_ == DecodeT4Schedule::early)
                pair.submit_first();
        }
    };
    const auto* t4_pairs = decode_t4 ? &window_graphs_.at(input, T).first_pair : nullptr;
    int t4_split_layers = 0, t4_pool_ready_layers = 0, t4_early_layers = 0, t4_caller_prefix_jobs = 0;
#endif
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        progress_at("verify window: waiting for the GPU to reach layer", l);
#ifdef STRATA_ENABLE_SYCL
        // The graph submission's event covers all payload stores; the host
        // never races a device-written mapped sequence word.
        const cudaError_t es = service::measure(service::layer_completion, [&] {
            return cudaEventSynchronize(layer_done_);
        });
        if (es != cudaSuccess) {
            err = std::string("verify: layer completion: ") + cudaGetErrorString(es);
            return false;
        }
        if (released_.load()) { err = "verify: the window was released"; return false; }
        reached_.store(want);
        if (route_snapshot && l == DecodeRouteSnapshot::layer)
            route_snapshot->copy_payload(h_x_, h_ids_, h_w_);
#else
        auto last_flush = a;
        uint32_t spins = 0;
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                // #267: the caller ends the engine; no spin kernel may outlive it
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
#endif
        const Clock::time_point b = Clock::now();
#ifdef STRATA_ENABLE_SYCL
        if (sample_segments) {
            // On this queue, the incoming layer event retires the preceding
            // resident graph before launch_work can overwrite work_done_.
            if (sample_resident && k > 0 && work_launched_)
                segment_request->record_completed_resident(static_cast<unsigned>(k - 1), work_done_);
            segment_request->record(static_cast<unsigned>(k), layer_done_,
                std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
        }
#endif
        VDBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
#ifdef STRATA_ENABLE_SYCL
        work_launched_ = false;
        work_status_ = cudaSuccess;
        copy_submit_status_ = cudaSuccess;
        pending_copy_blobs_ = pending_copy_bytes_ = 0;
        pcie_launched_ = false;
        pcie_copy_recorded_ = false;
        pcie_status_ = cudaSuccess;
#endif
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
        DecodeT4Pair pair{this};
        const GpuPlanSink::DecodeT4Publication publication{
            DecodeT4Pair::ready, &pair, decode_t4_schedule_ == DecodeT4Schedule::after_cpu,
            &pair.dispatch_completed, decode_t4_prefix_help_, decode_t4_audit_ ? &pair.caller_prefix_jobs : nullptr};
        if (t4_pairs) pair.first = (*t4_pairs)[size_t(k)];
#endif
        progress_at("verify window: the CPU experts of layer", l);
        if (pool != nullptr) {
#ifdef STRATA_ENABLE_SYCL
            service::Part pool_service(service::cpu_pool);
            const auto pool_start = sample_segments ? Clock::now() : Clock::time_point{};
#endif
            {
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
                struct ClearPublication {
                    GpuPlanSink* sink;
                    ~ClearPublication() { if (sink) sink->decode_t4_publication = nullptr; }
                } clear{pair.first ? &sink_ : nullptr};
                if (pair.first) sink_.decode_t4_publication = &publication;
#endif
                pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                     h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
            }
#ifdef STRATA_ENABLE_SYCL
            if (sample_segments) {
                segment_request->record_pool(static_cast<unsigned>(k),
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - pool_start).count());
            }
#endif
        }
#ifdef STRATA_ENABLE_SYCL
        if (overlap_gpu_ && work_launched_ && work_status_ == cudaSuccess) {
            const auto status = query_event(work_done_, QueryPoint::resident_pool_return);
            if (sample_resident)
                segment_request->record_resident_pool_return(static_cast<unsigned>(k), status);
            if (status == cudaSuccess) ++work_ready_at_pool_return;
            else if (status == cudaErrorNotReady) ++work_pending_at_pool_return;
            else work_status_ = status;
        }
        if (early_pcie_audit_ && pcie_launched_ && pcie_status_ == cudaSuccess) {
            const auto status = query_event(pcie_done_, QueryPoint::pcie_pool_return);
            if (status == cudaSuccess) ++early_pcie_stats_.ready_at_pool_return;
            else if (status == cudaErrorNotReady) ++early_pcie_stats_.pending_at_pool_return;
            else pcie_status_ = status;
        }
#endif
        VDBG("layer %lld served\n", (long long) l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (host_flag_load(h_flagA_) != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            host_flag_raise(h_flagA_, want);
#ifndef STRATA_ENABLE_SYCL
            raise_flag(h_flagB_, want);
#endif
        }
#ifdef STRATA_ENABLE_SYCL
        // A pool without a publish callback still needs shared work and an
        // empty GPU plan. Its graph starts here, after the CPU callback.
        if (overlap_gpu_ && !work_launched_ && work_status_ == cudaSuccess) launch_work();
#endif
        if (!(test_stall && k + 1 == steps)) host_flag_raise(flag, want);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
#ifdef STRATA_ENABLE_SYCL
        // DMA callbacks and staging sources must finish before the next graph
        // consumes them or the next CPU layer can reuse its transient storage.
        if (!service::measure(service::expert_retirement, [&] { return finish_expert_copies(err); })) return false;
        if (early_pcie_ && sink_.counts[2] > 0 && !pcie_launched_ && pcie_status_ == cudaSuccess)
            pcie_status_ = cudaErrorInvalidValue;
        if (pcie_status_ != cudaSuccess) {
            err = std::string("verify: early PCIe launch: ") + cudaGetErrorString(pcie_status_) +
                  released_note(release_gpu_waits(5000));
            return false;
        }
        if (work_status_ != cudaSuccess) {
            err = std::string("verify: shared/hit launch: ") + cudaGetErrorString(work_status_) +
                  released_note(release_gpu_waits(5000));
            return false;
        }
        if (released_.load() || (test_stall && k + 1 == steps)) {
            err = "verify: host results withheld" + released_note(release_gpu_waits(5000));
            return false;
        }
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
        if (pair.first) {
            ++t4_split_layers;
            t4_pool_ready_layers += pair.pool_ready;
            t4_early_layers += pair.submitted;
            t4_caller_prefix_jobs += pair.caller_prefix_jobs;
            if (sink_.counts[2] != 0 || !pair.dispatch_completed)
                pair.status = cudaErrorInvalidValue;
            if (pair.status == cudaSuccess && !pair.submitted)
                pair.submit_first();
            if (pair.status != cudaSuccess) {
                err = std::string("verify: decode T4 publication: ") + cudaGetErrorString(pair.status) +
                      released_note(release_gpu_waits(5000));
                return false;
            }
            std::memcpy(decode_t4_cpu_[1], h_ymiss_ + decode_t4_half_floats,
                        decode_t4_half_floats * sizeof(float));
        }
#endif
        const cudaError_t next = service::measure(service::graph_submission, [&] {
            return strata::sycl_backend::compat::graph_launch_with_completion(
                window_graphs_.at(input, T).layer[size_t(k + 1)], cs_, layer_done_);
        });
        if (next != cudaSuccess) {
            err = std::string("verify: next segment launch: ") + cudaGetErrorString(next);
            return false;
        }
#endif
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#ifdef STRATA_ENABLE_SYCL
    const auto final_wait_start = sample_segments ? Clock::now() : Clock::time_point{};
    const cudaError_t se = service::measure(service::final_compute_wait, [&] { return cudaStreamSynchronize(cs_); });
    if (sample_segments && se == cudaSuccess) {
        if (sample_resident && work_launched_)
            segment_request->record_completed_resident(segment_clocks::layers - 1, work_done_);
        segment_request->record(segment_clocks::layers, layer_done_,
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - final_wait_start).count());
    }
#else
    const cudaError_t se = cudaStreamSynchronize(cs_);
#endif
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
#ifdef STRATA_ENABLE_SYCL
    const cudaError_t copy_status = service::measure(service::final_copy_wait, [&] { return cudaStreamSynchronize(copy_); });
#else
    const cudaError_t copy_status = cudaStreamSynchronize(copy_); // Host callbacks cannot reach the next window.
#endif
    if (copy_status != cudaSuccess) { err = std::string("verify: copies: ") + cudaGetErrorString(copy_status); return false; }
#ifdef STRATA_ENABLE_SYCL
    if (sample_segments) segment_request->emit(pos0, g.qsa_interval);
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    if (decode_t4 && decode_t4_audit_) {
        std::fprintf(stderr, "DECODE_T4 mode=%s position=%lld layers=%lld split=%d pool_ready=%d early=%d\n",
                     decode_t4_schedule_ == DecodeT4Schedule::early ? "early" : "after-cpu",
                     (long long) pos0, (long long) steps, t4_split_layers, t4_pool_ready_layers, t4_early_layers);
        std::fprintf(stderr, "DECODE_T4_CALLER_HELP position=%lld jobs=%d\n",
                     (long long) pos0, t4_caller_prefix_jobs);
    }
#endif
#endif
    window_scope.drained(); // Both stage streams completed; sampling below has no mapped spin waits.
    if (prof_on_ && G == 1) {       // the window's GPU stage stamps
        cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
        const int64_t L = g.n_layers;
        auto at = [&](int64_t l, int i) { return prof_h_[(size_t) (l * kProfPer + i)]; };
        // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
        // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
        // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
        // contributes nothing.
        const auto gap = [](unsigned long long to, unsigned long long from) {
            return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
        };
        for (int64_t l = 0; l < L; ++l) {
            const int kind = is_qsa_layer(g, l) ? 1 : 0;
            unsigned long long prev = at(l, 0);
            for (int i = 1; i <= 24; ++i) {
                const unsigned long long x = at(l, i);
                if (x == 0 || x < prev) continue;
                prof_sum_[kind][i] += (double) (x - prev);
                prev = x;
            }
            if (l + 1 < L) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
            const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
            if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
                prof_sum_[kind][27] += dn;      // hc-read0: norm
                prof_sum_[kind][28] += dd;      //           down
                prof_sum_[kind][29] += du;      //           up (through both halves, as before)
                prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
            }
        }
        prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
        ++prof_windows_;
    }
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        const bool ok = next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err, input);
        if (ok) {
            window_scope.finish();
#ifdef STRATA_ENABLE_SYCL
            if (q6_route_audit_) ++window_graphs_.at(input, T).q6_replay_completed;
#endif
        }
        return ok;
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr)) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
#ifdef STRATA_ENABLE_SYCL
        const cudaError_t sample_status = service::measure(service::sampling_wait, [&] { return cudaStreamSynchronize(cs_); });
#else
        const cudaError_t sample_status = cudaStreamSynchronize(cs_);
#endif
        if (sample_status != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
#ifdef STRATA_ENABLE_SYCL
    if (route_snapshot && !route_snapshot->write(route_snapshot_path, segment_request->id(), pos0, tokens, out)) {
        err = "verify: writing completed decode route snapshot failed";
        return false;
    }
    // Optional complete-window diagnostic. It includes rejected draft rows;
    // the ordinary emitted-token dump cannot check those. No reads when unset.
    static const char* window_dump = std::getenv("STRATA_SYCL_VERIFY_LOGITS");
    if (window_dump != nullptr && *window_dump) {
        std::vector<float> values((size_t) T * (size_t) n_vocab_);
        if (cudaMemcpy(values.data(), head_logits_, values.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "verify: copying diagnostic window logits failed";
            return false;
        }
        std::FILE* file = std::fopen(window_dump, "ab");
        if (file == nullptr) { err = "verify: opening diagnostic window logits failed"; return false; }
        const int32_t shape[2] = {T, (int32_t) n_vocab_};
        const bool written = std::fwrite(&pos0, sizeof(pos0), 1, file) == 1 &&
            std::fwrite(shape, sizeof(int32_t), 2, file) == 2 &&
            std::fwrite(tokens, sizeof(int32_t), T, file) == size_t(T) &&
            std::fwrite(values.data(), sizeof(float), values.size(), file) == values.size();
        const bool closed = std::fclose(file) == 0;
        if (!written || !closed) { err = "verify: writing diagnostic window logits failed"; return false; }
    }
#endif
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    window_scope.finish();
#ifdef STRATA_ENABLE_SYCL
    if (q6_route_audit_) ++window_graphs_.at(input, T).q6_replay_completed;
#endif
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
#ifdef STRATA_ENABLE_SYCL
    if (sample_window) {
        segment_request->emit_window(pos0,
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - window_start).count(), T);
    }
#endif
    return true;
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = groups_[last_t_] > 0 ? groups_[last_t_] : 1;
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    host_flag_raise(flag, value);
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
#ifdef STRATA_ENABLE_SYCL
    if (v->copy_submit_status_ != cudaSuccess) return;
    auto invalid = [&] { v->copy_submit_status_ = cudaErrorInvalidValue; };
    if (n < 0 || n > v->sink_.staging_cap || n > kStagingBlobs) { invalid(); return; }
    if (v->early_pcie_ && (!v->sink_.counts || n != v->sink_.counts[2] || v->pcie_launched_)) {
        invalid(); return;
    }
    if (n == 0) return; // Even an empty batch publishes only after a checked drain.
    if (!src || !bytes || !v->copy_ || !v->staging_ || !v->staging_blob_bytes_ ||
        v->staging_blob_bytes_ > std::numeric_limits<size_t>::max() / kStagingBlobs ||
        bytes > v->staging_blob_bytes_) { invalid(); return; }
    const size_t capacity = kStagingBlobs * v->staging_blob_bytes_;
    const auto base = reinterpret_cast<uintptr_t>(v->staging_);
    const auto stage = static_cast<uintptr_t>(v->sink_.staging);
    const auto offset = stage - base;
    // bytes<=slot size and n<=slot count make the product bounded by capacity.
    const size_t copied = static_cast<size_t>(n) * bytes;
    if (offset > capacity || copied > capacity - offset) { invalid(); return; }
    for (int i = 0; i < n; ++i) if (!src[i]) { invalid(); return; }
    for (int i = 0; i < n; ++i) {
        const auto status = cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage) + size_t(i) * bytes,
                                             src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
        if (status != cudaSuccess) { v->copy_submit_status_ = status; return; }
        ++v->copy_stats_.submitted_blobs;
        v->copy_stats_.submitted_bytes += bytes;
        ++v->pending_copy_blobs_;
        v->pending_copy_bytes_ += bytes;
    }
    if (v->early_pcie_) {
        v->pcie_status_ = cudaEventRecord(v->pcie_copy_ready_, v->copy_);
        v->pcie_copy_recorded_ = v->pcie_status_ == cudaSuccess;
        if (v->pcie_copy_recorded_) v->launch_pcie(n);
    }
    // SYCL's next segment is gated by finish_expert_copies(), not a GPU spin
    // on flag B. Do not queue a host task borrowing an embedded FlagSet.
#else
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(v->h_flagB_, want); return; }
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->h_flagB_;
    fs.value = want;
    cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
#endif
}

#ifdef STRATA_ENABLE_SYCL
bool Verifier::finish_expert_copies(std::string& err) {
    // Drain even after an immediate submit error: earlier copies may still
    // borrow provider memory. If a sticky error prevents proof, retain owners.
    if (cudaStreamSynchronize(copy_) != cudaSuccess)
        strata::sycl_backend::cleanup_fail_stop("verify expert copy retirement");
    copy_stats_.completed_blobs += pending_copy_blobs_;
    copy_stats_.completed_bytes += pending_copy_bytes_;
    pending_copy_blobs_ = pending_copy_bytes_ = 0;
    if (copy_submit_status_ != cudaSuccess) {
        // The window may already have modified session storage. Refuse reuse,
        // commits and old output even when the caller ignores run()'s error.
        released_.store(true);
        err = std::string("verify: expert copy submission: ") + cudaGetErrorString(copy_submit_status_);
        return false;
    }
    raise_flag(h_flagB_, cur_layer_ + 1);
    return true;
}
#endif

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    _mm_sfence();
    host_flag_raise(v->h_flagA_, v->cur_layer_ + 1);
#ifdef STRATA_ENABLE_SYCL
    if (v->overlap_gpu_) v->launch_work();
#endif
}

#ifdef STRATA_ENABLE_SYCL
cudaError_t Verifier::query_event(cudaEvent_t event, QueryPoint point) {
    // Preserve the existing call and status handling. Disabled observation
    // reads no clock and writes no counters; it does not change queue policy.
    if (!query_profile_enabled_) return cudaEventQuery(event);
    const auto begin = std::chrono::steady_clock::now();
    const auto status = cudaEventQuery(event);
    const auto end = std::chrono::steady_clock::now();
    auto& stats = query_profile_[static_cast<size_t>(point)];
    ++stats.calls;
    if (status == cudaSuccess) ++stats.ready;
    else if (status == cudaErrorNotReady) ++stats.pending;
    else ++stats.errors;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
    if (ns < 0) ++stats.clock_errors;
    else {
        stats.wall_ns += static_cast<uint64_t>(ns);
        stats.max_wall_ns = std::max(stats.max_wall_ns, static_cast<uint64_t>(ns));
    }
    return status;
}

void Verifier::launch_pcie(int groups) {
    const size_t index = cur_layer_.load();
    if (!early_pcie_ || released_.load() || pcie_launched_ || !pcie_copy_recorded_ ||
        !pcie_copy_ready_ || !pcie_done_ || !sink_.counts || groups <= 0 ||
        groups > sink_.staging_cap || groups != sink_.counts[2] ||
        last_t_ < 1 || last_t_ > max_t_ || last_t_ > strata::kernels::kVerifyMaxT ||
        index >= window_graphs_.at(last_input_, last_t_).pcie.size() ||
        !work_launched_ || work_status_ != cudaSuccess) {
        pcie_status_ = cudaErrorInvalidValue;
        return;
    }
    // Record on copy_ precedes this call. Snapshot that event outside capture:
    // no future event, host-task wait or device spin is added to either graph.
    // cs_ orders resident then copied expert kernels sharing hit_scratch_.
    pcie_status_ = cudaStreamWaitEvent(cs_, pcie_copy_ready_);
    if (pcie_status_ != cudaSuccess) return;
    pcie_status_ = strata::sycl_backend::compat::graph_launch_with_completion(
        window_graphs_.at(last_input_, last_t_).pcie[index], cs_, pcie_done_);
    if (pcie_status_ == cudaSuccess) {
        pcie_launched_ = true;
        ++early_pcie_stats_.launches;
        early_pcie_stats_.groups += static_cast<uint64_t>(groups);
        const auto status = query_event(pcie_done_, QueryPoint::pcie_launch);
        if (status != cudaSuccess && status != cudaErrorNotReady) pcie_status_ = status;
    }
}

void Verifier::launch_work() {
    const size_t index = cur_layer_.load();
    if (released_.load() || work_launched_ || last_t_ < 1 || last_t_ > max_t_ ||
        last_t_ > strata::kernels::kVerifyMaxT || index >= window_graphs_.at(last_input_, last_t_).resident.size()) {
        work_status_ = cudaErrorInvalidValue;
        return;
    }
    // pre() completed before the CPU read its payload. The published plan is
    // now stable until the next completed layer; CPU workers write y_miss only.
    work_status_ = strata::sycl_backend::compat::graph_launch_with_completion(
        window_graphs_.at(last_input_, last_t_).resident[index], cs_, work_done_);
    if (work_status_ == cudaSuccess) {
        work_launched_ = true;
        const auto status = query_event(work_done_, QueryPoint::resident_launch);
        if (status != cudaSuccess && status != cudaErrorNotReady) work_status_ = status;
    }
}
#endif

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if(released_.load()){err="verify: failed or released verifier has no valid output";return false;}
    if(dense_retired_ || head_detached_){err="verify: logits while head detached";return false;}
#ifdef STRATA_ENABLE_SYCL
    CacheReader cache_reader;
    if (!enter_cache_reader(hits_, cache_reader, err)) return false;
#endif
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

bool Verifier::commit(int n_keep, std::string& err) {
    if(released_.load()){err="verify: failed or released verifier cannot commit";return false;}
    if(dense_retired_ || head_detached_){err="verify: commit while head detached";return false;}
#ifdef STRATA_ENABLE_SYCL
    CacheReader cache_reader;
    if (!enter_cache_reader(hits_, cache_reader, err)) return false;
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#ifdef STRATA_ENABLE_SYCL
    const cudaError_t le = strata::sycl_backend::compat::graph_launch_with_completion(
        commit_exec_, cs_, commit_done_);
#else
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
#endif
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
    // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
    // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
    if (!g_commit_async || next_ != nullptr) {
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    } else {
#ifndef STRATA_ENABLE_SYCL
        const cudaError_t re = cudaEventRecord(commit_done_, cs_);
        if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
#endif
        commit_pending_ = true;
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::wait_commit(std::string& err) {
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}

bool Verifier::copy_logits(int t, float* host) const {
    if(released_.load())return false;
    if(dense_retired_ || head_detached_)return false;
#ifdef STRATA_ENABLE_SYCL
    CacheReader cache_reader;
    std::string cache_error;
    if (!enter_cache_reader(hits_, cache_reader, cache_error)) return false;
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace strata::core
