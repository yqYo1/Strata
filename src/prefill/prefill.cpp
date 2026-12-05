// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/prefill/prefill.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/scratch_allocation.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/draft_uploads.hpp"
#include "strata/prefill/layer_major_plan.hpp"
#include "strata/prefill/layer_major_boundary_audit.hpp"
#include "strata/prefill/layer26_phase_audit.hpp"
#include "strata/prefill/layermajor_shape_census.hpp"
#include <new>
#include <stdexcept>
#if defined(STRATA_ENABLE_SYCL)
#include "strata/sycl/launch.hpp"
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/cpu_wait_profile.hpp"
#include "cold_host_phases.hpp"
#include "strata/prefill/native16.hpp"
#include "strata/prefill/dflash2_taps.hpp"
#include "strata/prefill/moe_window_routes.hpp"
#include "strata/prefill/moe_accum_plan.hpp"
#include "strata/prefill/expert_bank_upload.hpp"
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
#include "strata/prefill/expert_rolling_upload.hpp"
#endif
#include "strata/prefill/moe_upload_census.hpp"
#include "strata/core/pinned.hpp"
#include "strata/prefill/qsa_native16.hpp"
#include "strata/prefill/qsa_score_gemm.hpp"
#include "strata/prefill/gdn_chunk64.hpp"
#include "strata/sycl/command_profile.hpp"
#include "strata/kernels/qsa_bf16_attention_late_flags.hpp"
#include "strata/kernels/qsa_bf16_prefix.hpp"
#include "strata/kernels/qsa_prefill_groups.hpp"
#include "strata/kernels/qsa_topk_prefill_early.hpp"
#include "strata/kernels/mrope.hpp"
#endif
#include "strata/core/conversation_memory.hpp"
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
#include "strata/ngram/prefill_record_plan.hpp"
#endif

#include <cuda_runtime.h>
#include "strata/prefill/layermajor_coarse_profile.hpp"
#include "strata/prefill/layermajor_qsa_profile.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void iota(int32_t*, int64_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
}  // namespace strata::prefill::fused
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t N = 2560, HC = 4, D = N * HC, LR = 320, K = 10, NE = 512;
constexpr int64_t C = 10240, ZV = 6144, HV = 48;
#if defined(STRATA_ENABLE_SYCL)
bool gdn_fp16_storage_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_GDN_FP16");
        if (!value || std::strcmp(value,"0") == 0) return false;
        if (std::strcmp(value,"1") != 0)
            throw std::invalid_argument("STRATA_SYCL_PREFILL_GDN_FP16 must be0 or1");
        if (strata::gdn_chunk64::requested())
            throw std::invalid_argument("FP16 GDN3 storage and chunk64 are independent alternatives");
        return true;
    }();
    return enabled;
}
bool gdn_three_barriers() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_GDN_BARRIERS3");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_GDN_BARRIERS3 must be0 or1");
    }();
    return enabled;
}
int gdn_column_partitions() {
    static const int partitions = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_GDN_COLUMNS");
        if (!value || std::strcmp(value, "0") == 0) return 0;
        for (int n : {1, 2, 4, 8})
            if (value[0] == char('0' + n) && value[1] == '\0') return n;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_GDN_COLUMNS must be0,1,2,4 or8");
    }();
    return partitions;
}
#endif
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).
inline int64_t stream_all_min() {
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) 1024; }();
    return v;
}
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring() {
    if (!fused::enabled()) return false;
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring() && !strata::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
inline int ring_slots(size_t T) {
    const char* v = std::getenv("STRATA_PREFILL_RING");
#if defined(STRATA_USE_HIP)
    // S6: with the opt-in RDNA4 matrix-core attention (STRATA_HIP_WMMA=1) a 96-slot ring: measured with it, 9070 XT
    // 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    static const bool wmma = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        return e != nullptr && e[0] == '1';
    }();
    if (!v && g_ring_override <= 0 && wmma) return (int64_t) T >= stream_all_min() ? 96 : STAGE;
#endif
    const int pinned_ring = fused_ring() ? 1024 : 384;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : (g_pinned_share >= 0.9 ? pinned_ring : 96);
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
inline int bf16x2_mode() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return v;
}
inline bool bf16x2() { return bf16x2_mode() != 0; }
inline bool bf16x2_hc() { return bf16x2_mode() == 1; }

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        if (!ok) return nullptr;
        detail::ScratchReservation reservation;
        try {
            reservation = detail::reserve_scratch(used, n, sizeof(T), base ? cap : UINT64_MAX);
        } catch (const std::exception&) {
            ok = false;
            if (count_only) throw; // never return an undercounted layout
            return nullptr;
        }
        const uint64_t bytes = reservation.bytes;
        if (count_only) { used = reservation.next; return nullptr; }
        if (base != nullptr) {
            T* p = (T*) (base + used);
            used = reservation.next;
            return p;
        }
        if (!owned) { ok = false; return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        try { owned->push_back(p); }
        catch (...) { (void) cudaFree(p); throw; }
        used = reservation.next;
        return (T*) p;
    }
};

#if defined(STRATA_ENABLE_SYCL)
using GdnChunkBuffers=strata::gdn_chunk64::Arena;
GdnChunkBuffers take_gdn_chunk(Alloc& a,size_t T,bool& ok) {
    namespace gc=strata::gdn_chunk64;
    if(T==0 || T>8192)throw std::invalid_argument("prefill chunk64 GDN chunk capacity");
    const size_t bytes=gc::arena_bytes(int(T));
    auto *base=a.take<uint8_t>(bytes,ok);
    return base?gc::bind_arena(base,bytes,int(T)):GdnChunkBuffers{};
}
struct GdnHalfBuffers {
    uint16_t *qkv=nullptr,*z=nullptr,*h=nullptr,*output=nullptr;
    float *ab=nullptr,*gate=nullptr,*beta=nullptr,*raw=nullptr;
};
GdnHalfBuffers take_gdn_half(Alloc& a,size_t T,bool& ok) {
    // Reservation also serves the inactive FP32/TTFT layout. Execution's
    // <=8192-row limit belongs to the typed kernels, not this shared capacity.
    if(T==0 || T>SIZE_MAX/(size_t(C)*sizeof(float)))
        throw std::invalid_argument("FP16 GDN3 scratch capacity overflow");
    GdnHalfBuffers b;
    b.qkv=a.take<uint16_t>(T*C,ok);b.z=a.take<uint16_t>(T*ZV,ok);
    b.ab=a.take<float>(T*2*HV,ok);b.gate=a.take<float>(T*HV,ok);b.beta=a.take<float>(T*HV,ok);
    b.h=a.take<uint16_t>(T*C,ok);b.raw=a.take<float>(T*ZV,ok);b.output=a.take<uint16_t>(T*ZV,ok);
    return b;
}
#endif

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued
                    while (issued.load(std::memory_order_acquire) <= j - kRing) std::this_thread::yield();
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                cudaEventSynchronize(dma_done[b]);
                const Job& jb = jobs[(size_t) j];
                if (jb.from == nullptr) std::memcpy(buf[b], jb.src, jb.bytes);
                else if (!jb.from->copy_blob(jb.l, jb.e, buf[b])) {
                    std::fprintf(stderr, "prefill: the expert source could not copy expert %d of layer %d\n", jb.e, jb.l);
                    std::abort();
                }
                ready[(size_t) j].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = NE / 16 + 2;
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    std::vector<int32_t> bounds_host;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        if (s) cudaStreamSynchronize(s);
        ctx.reset();
        for (void* p : owned) cudaFree(p);
        if (ev_done) cudaEventDestroy(ev_done);
        if (s_out) cudaStreamSynchronize(s_out);
        for (cudaEvent_t e : ev_grp) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_dm) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamSynchronize(s_cp);
        for (cudaEvent_t e : pcopied) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : pused) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamDestroy(s_cp);
        if (s_out) cudaStreamDestroy(s_out);
        if (s) cudaStreamDestroy(s);
        cudaSetDevice(prev);
        if (ev_in) cudaEventDestroy(ev_in);
    }
};

#if defined(STRATA_ENABLE_SYCL)
enum class PrefillMoePrefixRouter { off, late, early };

PrefillMoePrefixRouter prefill_moe_prefix_router_requested() {
    static const auto mode = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_PREFIX_ROUTER");
        if (!value || std::strcmp(value, "off") == 0) return PrefillMoePrefixRouter::off;
        if (std::strcmp(value, "late") == 0) return PrefillMoePrefixRouter::late;
        if (std::strcmp(value, "early") == 0) return PrefillMoePrefixRouter::early;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_PREFIX_ROUTER requires off, late or early");
    }();
    return mode;
}

const char* prefill_moe_prefix_router_name(PrefillMoePrefixRouter mode) {
    if (mode == PrefillMoePrefixRouter::early) return "early";
    if (mode == PrefillMoePrefixRouter::late) return "late";
    return "off";
}

enum class PrefillPrefixExpertUpload { off, ffn, prefix };

PrefillPrefixExpertUpload prefill_prefix_expert_upload_requested() {
    static const auto mode = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PREFIX_EXPERT_UPLOAD");
        if (!value || std::strcmp(value, "off") == 0) return PrefillPrefixExpertUpload::off;
        if (std::strcmp(value, "ffn") == 0) return PrefillPrefixExpertUpload::ffn;
        if (std::strcmp(value, "prefix") == 0) return PrefillPrefixExpertUpload::prefix;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_PREFIX_EXPERT_UPLOAD requires off, ffn or prefix");
    }();
    return mode;
}

const char* prefill_prefix_expert_upload_name(PrefillPrefixExpertUpload mode) {
    if (mode == PrefillPrefixExpertUpload::ffn) return "ffn";
    if (mode == PrefillPrefixExpertUpload::prefix) return "prefix";
    return "off";
}

bool prefill_prefix_expert_host_usm_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PREFIX_EXPERT_HOST_USM");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_PREFIX_EXPERT_HOST_USM must be 0 or 1");
    }();
    return enabled;
}

detail::PrefillHostStageOrder prefill_prefix_expert_stage_order_requested() {
    static const auto selected = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PREFIX_EXPERT_STAGE_ORDER");
        if (!value || std::strcmp(value, "all") == 0)
            return detail::PrefillHostStageOrder::all_before_copy;
        if (std::strcmp(value, "per-span") == 0)
            return detail::PrefillHostStageOrder::span_before_copy;
        throw std::invalid_argument("prefill expert stage order requires all or per-span");
    }();
    return selected;
}

enum class PrefillPrefixCopy { sycl, sycl_wait, native0, native1 };

bool prefill_prefix_expert_defer_completion_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PREFIX_EXPERT_DEFER_COMPLETION");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_PREFIX_EXPERT_DEFER_COMPLETION must be 0 or 1");
    }();
    return enabled;
}

PrefillPrefixCopy prefill_prefix_copy_requested() {
    static const auto selected = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PREFIX_EXPERT_COPY");
        if (!value || std::strcmp(value, "sycl") == 0) return PrefillPrefixCopy::sycl;
        if (std::strcmp(value, "sycl-wait") == 0) return PrefillPrefixCopy::sycl_wait;
        if (std::strcmp(value, "native0") == 0) return PrefillPrefixCopy::native0;
        if (std::strcmp(value, "native1") == 0) return PrefillPrefixCopy::native1;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_PREFIX_EXPERT_COPY requires sycl, sycl-wait, native0 or native1");
    }();
    return selected;
}

const char* prefill_prefix_copy_name(PrefillPrefixCopy copy) {
    switch (copy) {
    case PrefillPrefixCopy::sycl: return "sycl";
    case PrefillPrefixCopy::sycl_wait: return "sycl-wait";
    case PrefillPrefixCopy::native0: return "native0";
    case PrefillPrefixCopy::native1: return "native1";
    }
    throw std::logic_error("invalid prefill prefix copy mode");
}

struct PrefillMoeRouterPiece {
    uint16_t* mixed;
    float* injection;
    int32_t* ids;
    float* weights;
    float* shared_gate;
    float* logits;
};

// All planes are multiples of 256 bytes. Only the first piece survives across
// attention chunks, in storage owned by the layer-major queue lease.
struct PrefillMoePrefixStorage {
    static constexpr size_t rows = detail::MoeAccumPlan::chunk;
    static constexpr size_t mixed_bytes = rows * N * sizeof(uint16_t);
    static constexpr size_t injection_bytes = rows * HC * sizeof(float);
    static constexpr size_t id_bytes = rows * K * sizeof(int32_t);
    static constexpr size_t weight_bytes = rows * K * sizeof(float);
    static constexpr size_t shared_gate_bytes = rows * sizeof(float);
    static constexpr size_t logits_bytes = rows * NE * sizeof(float);
    static constexpr size_t bytes = mixed_bytes + injection_bytes + id_bytes +
        weight_bytes + shared_gate_bytes + logits_bytes;

    static PrefillMoeRouterPiece view(uint8_t* base) {
        auto* injection = base + mixed_bytes;
        auto* ids = injection + injection_bytes;
        auto* weights = ids + id_bytes;
        auto* shared_gate = weights + weight_bytes;
        return {reinterpret_cast<uint16_t*>(base), reinterpret_cast<float*>(injection),
            reinterpret_cast<int32_t*>(ids), reinterpret_cast<float*>(weights),
            reinterpret_cast<float*>(shared_gate), reinterpret_cast<float*>(shared_gate + shared_gate_bytes)};
    }
};

// Request owner, declared before the outer checked lease. A failed drain aborts
// while this object and all raw upload pointers remain alive.
struct MoeWindowContext {
    std::unique_ptr<detail::ExpertBankSlots> expert_slots;
    std::unique_ptr<detail::PrivateExpertBank> private_expert_bank;
    std::unique_ptr<detail::ExpertUploadStaging> expert_upload_staging;
    core::ExpertCache* expert_cache = nullptr; // outer-owned mutable upload target
    const uint8_t* expert_slab = nullptr;
    uint64_t expert_slab_bytes = 0, expert_stride = 0, expert_source_stride = 0;
    uint64_t staged_uploads = 0, staged_upload_bytes = 0, staged_hits = 0;
    uint64_t batched_upload_windows = 0, batched_upload_experts = 0, batched_upload_commands = 0;
    uint16_t* bank = nullptr;
    uint64_t bank_bytes = 0;
    uint16_t* mixed = nullptr;
    uint64_t mixed_bytes = 0;
    uint16_t* mixed_tail = nullptr;
    uint64_t mixed_tail_bytes = 0, mixed_tail_offset = 0;
    float* accumulator_tail = nullptr;
    uint64_t accumulator_tail_bytes = 0;
    uint8_t* extra_workspace = nullptr; // separately owned FP32 tail + optional job planes
    uint64_t extra_workspace_bytes = 0;
    bool relocated_job_buffers = false;
    bool split_upload_eligible = false;
    int64_t accumulator_primary_rows = 0; // zero retains the ordinary route
    bool scratch_mixed = false;
    int64_t maximum_rows = 16384;
    int64_t pass_start = 0;
    bool accumulation = false;
    bool direct_attention_bank = false;
    uint64_t attention_bank_pieces = 0, attention_direct_pieces = 0, attention_copy_bytes = 0;
    bool read_attention_bank = false;
    uint64_t attention_input_pieces = 0, attention_borrowed_pieces = 0;
    uint64_t attention_input_copy_bytes = 0, attention_borrowed_bytes = 0;
    uint32_t status_observed = 0;
    std::vector<int32_t> ids;
    std::vector<float> prefix_weight_audit;
    PrefillMoePrefixRouter prefix_router = PrefillMoePrefixRouter::off;
    uint8_t* prefix_router_storage = nullptr;
    int64_t prefix_router_layer = -1;
    uint64_t prefix_router_completed = 0;
    PrefillPrefixExpertUpload prefix_expert_upload = PrefillPrefixExpertUpload::off;
    sycl_backend::Allocation prefix_upload_host_storage;
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
    std::unique_ptr<sycl_backend::native_copy::NativeCopyList> prefix_native_copy;
    std::unique_ptr<detail::PrefillRollingUpload> rolling_upload;
    uint64_t rolling_uploads = 0;
#endif
    PrefillPrefixCopy prefix_copy = PrefillPrefixCopy::sycl;
    detail::PrefillHostStageOrder prefix_stage_order = detail::PrefillHostStageOrder::all_before_copy;
    bool defer_prefix_completion = false;
    std::optional<detail::PrefillFullfitUploadPlan> pending_prefix_upload;
    std::vector<int32_t> prefix_experts;
    detail::PrefillFullfitUploadReceipt prefix_upload;
    uint64_t prefix_upload_layers = 0, prefix_upload_experts = 0, prefix_upload_bytes = 0;
    uint64_t prefix_upload_host_bytes = 0;
    std::shared_ptr<const detail::MoeWindowRoutes> routes;
    std::function<bool(int64_t, int64_t, std::string&)> complete_piece;
    uint64_t windows = 0, dequants = 0, jobs = 0, source_bytes = 0;
    uint64_t gu_fused_jobs = 0, gu_fused_rows = 0;
    uint64_t down_fused_jobs = 0, down_fused_rows = 0;
    uint64_t vec8_gather_jobs = 0, vec8_gather_rows = 0;
    uint64_t shared_gate_windows = 0, shared_gate_chunks = 0, shared_gate_expansions = 0;
    std::unique_ptr<sycl_backend::command_profile::Trace> command_trace;
};
bool prefill_moe_large_vec8_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_GATHER_VEC8");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_GATHER_VEC8 requires 0 or 1");
    }();
    return enabled;
}
int moe_window_requested() {
    static const int enabled = [] {
        const char* v = std::getenv("STRATA_SYCL_PREFILL_MOE_WINDOW");
        if (!v || std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "2") == 0) return 2;
        if (std::strcmp(v, "8") == 0) return 8;
        if (std::strcmp(v, "10") == 0) return 10;
        if (std::strcmp(v, "16") == 0) return 16;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_WINDOW must be 0, 2, 8, 10 or 16");
    }();
    return enabled;
}
bool moe_split_accumulator_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_SPLIT_ACCUMULATOR");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_SPLIT_ACCUMULATOR must be0 or1");
    }();
    return enabled;
}
bool moe_relocated_job_buffers_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MOE_RELOCATE_JOB_BUFFERS");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MOE_RELOCATE_JOB_BUFFERS must be0 or1");
    }();
    return enabled;
}
bool expert_upload_staging_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_EXPERT_UPLOAD_STAGING");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_EXPERT_UPLOAD_STAGING must be0 or1");
    }();
    return enabled;
}
bool moe_scratch_mixed_requested() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_MIXED_SCRATCH");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_MIXED_SCRATCH must be0 or1");
    }();
    return enabled;
}
#endif

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::LayerView::Overlay* native_dense_overlay = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false;
    detail::ScratchLayoutState scratch_layout;
#ifdef STRATA_ENABLE_SYCL
    // The layer-major pass replaces cache with its private execution bank.
    // The original allocation owner stays fixed from init until reset.
    const core::ExpertCache* cache_scratch_parent = nullptr;
    core::CacheScratchLease cache_scratch_lease;
    void* borrowed_base = nullptr;
    uint64_t borrowed_capacity = 0, borrowed_used = 0, borrowed_layout_generation = 0;
    uint64_t lease_layout_generation = 0;
    bool cache_scratch_layout_covered(const core::CacheScratchLease& lease, bool exclusive) const {
        if (!borrowed || !scratch_layout.ready() || !scratch_alias || !cs || copy!=cs || T<=0 ||
            !borrowed_used || borrowed_used>borrowed_capacity ||
            borrowed_layout_generation!=scratch_layout.generation() ||
            uint64_t(T)>std::numeric_limits<uint64_t>::max()/(D*4) ||
            !cache_scratch_parent ||
            !lease.contains(cache_scratch_parent,borrowed_base,borrowed_capacity,exclusive)) return false;
        const auto r_bytes=uint64_t(T)*D*4, emb_bytes=uint64_t(T)*N*4;
        const auto covered=[&](const void* pointer,uint64_t bytes) {
            return detail::scratch_span_inside(borrowed_base,borrowed_used,pointer,bytes) &&
                lease.contains(cache_scratch_parent,pointer,bytes,exclusive);
        };
        return covered(R,r_bytes) && covered(region,region_bytes) && covered(emb,emb_bytes) &&
            detail::scratch_spans_disjoint(R,r_bytes,region,region_bytes) &&
            detail::scratch_spans_disjoint(R,r_bytes,emb,emb_bytes) &&
            detail::scratch_spans_disjoint(region,region_bytes,emb,emb_bytes);
    }
    bool cache_scratch_authorized() const {
        return lease_layout_generation==scratch_layout.generation() &&
            cache_scratch_layout_covered(cache_scratch_lease,true);
    }
    bool mixed_scratch_owners_ready() const {
        if (borrowed) return cache_scratch_authorized();
        const auto owns=[&](const void* pointer) {
            return std::find(owned.begin(),owned.end(),pointer)!=owned.end();
        };
        return owns(R) && owns(region) && owns(emb);
    }
    bool cache_scratch_entry(std::string& error) const {
        if (cache_scratch_lease && !cache_scratch_authorized()) {
            error = "prefill: stale/inactive cache scratch loan or changed layout generation"; return false;
        }
        if (borrowed && cache_scratch_parent && cache_scratch_parent->scratch_tracking_enabled() &&
            !cache_scratch_lease) {
            error = "prefill: tracked cache scratch requires an explicit parent lease"; return false;
        }
        return true;
    }
#endif
    bool scratch_alias = false; // fixed at init, independent of request geometry
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    bool compact_moe_fp16 = false;
    // Opt-in layer-major lease; normal chunk-major execution leaves these empty.
    bool layer_major_active = false;
    detail::LayerMajorShapeCensus* layer_major_census = nullptr;
    detail::LayerMajorCoarseProfile* layer_major_profile = nullptr;
    detail::LayerMajorQsaProfile* layer_major_qsa_profile = nullptr;
    detail::Layer26PhaseAudit* layer26_phase_audit = nullptr;
    detail::LayerMajorBoundaryAudit* layer_major_audit = nullptr;
    detail::LayerMajorBoundaryAudit::Copy layer_major_audit_copy;
    const void* layer_major_gpu_input = nullptr;
    const void* layer_major_host_input = nullptr;
    uint16_t* layer_major_fp16_stage = nullptr;
    detail::LayerMajorResidualPlan layer_major_residual;
#if defined(STRATA_ENABLE_SYCL)
    MoeWindowContext* moe_window = nullptr; // borrowed through checked layer-major lease
    bool native16_active = false;
    GdnChunkBuffers gdn_chunk;
    GdnHalfBuffers gdn_half; // alternate views, used only by the long native16 lease
    strata::kernels::QsaBf16PackedScratch qsa_prefix; // borrowed only during the long-prefill lease
    qsa_score_gemm::Scratch score_gemm; // attn_h arena + independent sticky status, long lease only
    // Disjoint typed subviews of existing QSA reservations; no new allocation.
    uint16_t *qsa_Kraw16 = nullptr, *qsa_Krope16 = nullptr, *qsa_V16 = nullptr,
             *qsa_Qfull16 = nullptr, *qsa_q16 = nullptr, *qsa_attn16 = nullptr;
    // Mutually exclusive with the FP32 operations of run_impl. These views
    // borrow untyped USM arena ranges; a short request still uses FP32 views.
    uint16_t *R16 = nullptr, *lo_b16 = nullptr, *gated_b16 = nullptr, *bo_b16 = nullptr;
    uint16_t *GU_b16 = nullptr, *Dm_b16 = nullptr, *sgate_b16 = nullptr,
             *sup_b16 = nullptr, *shared_b16 = nullptr;
    std::function<bool(const uint16_t*, int64_t, int64_t, std::string&)> on_chunk16;
#endif
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    void prefill_ple_row_ids(const strata::kernels::PleConsts& consts, const int64_t* tokens,
                             int64_t first, int64_t rows, const int32_t (&initial_prev)[2],
                             uint32_t* output_rows) {
        auto previous = [&](int64_t i) {
            return i < 2 ? initial_prev[i] : static_cast<int32_t>(tokens[i - 2]);
        };
        int32_t prev[2] = {previous(first), previous(first + 1)};
        for (int64_t row = 0; row < rows; ++row) {
            const int32_t token = static_cast<int32_t>(tokens[first + row]);
            strata::kernels::ngram_rows(&token, prev, 1, consts,
                                        output_rows + row * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = token;
        }
    }
    bool gather_ple_chunk(strata::kernels::PleTable& table, const strata::kernels::PleConsts& consts,
                          const int64_t* tokens, int64_t n, int64_t first, int buffer,
                          const int32_t (&initial_prev)[2], std::string& err) {
        const auto rows = std::min(T, n - first);
        auto* output_rows = ple_rows[buffer].data();
        prefill_ple_row_ids(consts, tokens, first, rows, initial_prev, output_rows);
        if (layer_major_active)
            return table.gather_long_prefill_batch(output_rows, static_cast<size_t>(rows),
                                                   ple_emb_host[buffer], first == 0, err);
        return table.gather_batch(output_rows, static_cast<size_t>(rows), ple_emb_host[buffer], err);
    }
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
};

#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
namespace {

class PrefillPleRecordWindow {
public:
    PrefillPleRecordWindow(strata::kernels::PleTable& table, size_t row_count, uint32_t chunk_rows,
                           bool first_window, float* const (&host_buffers)[2], int first_buffer,
                           bool observe,
                           std::function<std::vector<uint32_t>()> make_ids)
        : table_(table), row_count_(row_count), chunk_rows_(chunk_rows), first_buffer_(first_buffer),
          host_buffers_{host_buffers[0], host_buffers[1]}, observe_(observe),
          expansion_ms_(1 + (row_count - 1) / chunk_rows),
          worker_([this, first_window, make_ids = std::move(make_ids)](std::stop_token stop) {
              run(first_window, make_ids, stop);
          }) {}

    bool wait_for_upload(size_t chunk, size_t tokens, const std::function<bool()>& should_stop,
                         double* expansion_ms, std::string& error) {
        if (chunk >= expansion_ms_.size() ||
            std::min<size_t>(chunk_rows_, row_count_ - chunk * chunk_rows_) !=
                tokens * strata::kernels::PLE_N_HEADS) {
            error = "prefill PLE: record window consumer extent differs";
            return false;
        }
        std::unique_lock<std::mutex> lock(mu_);
        const auto ready = [&] { return ready_ > chunk || done_; };
        if (!should_stop) {
            cv_.wait(lock, ready);
        } else {
            while (!cv_.wait_for(lock, std::chrono::milliseconds(50), ready)) {
                lock.unlock();
                if (should_stop()) {
                    worker_.request_stop();
                    error = "prefill PLE: record window cancelled while waiting";
                    return false;
                }
                lock.lock();
            }
            lock.unlock();
            if (should_stop()) {
                worker_.request_stop();
                error = "cancelled";
                return false;
            }
            lock.lock();
        }
        if (ready_ <= chunk || !error_.empty()) {
            error = error_.empty() ? "prefill PLE: record chunk is incomplete" : error_;
            return false;
        }
        if (expansion_ms) *expansion_ms = expansion_ms_[chunk];
        return true;
    }

    // The calling thread must retire the previous upload into this host slot
    // before granting the worker permission to overwrite it.
    bool allow_next_chunk(size_t chunk, std::string& error) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (chunk >= expansion_ms_.size() || ready_ != chunk || allowed_ != chunk || done_) {
                error = error_.empty() ? "prefill PLE: record window buffer reuse differs" : error_;
                return false;
            }
            ++allowed_;
        }
        cv_.notify_all();
        return true;
    }

private:
    void run(bool first_window, const std::function<std::vector<uint32_t>()>& make_ids,
             std::stop_token stop) {
        std::string error;
        bool ok = false;
        try {
            if (!stop.stop_requested()) {
                const auto ids = make_ids();
                std::vector<uint8_t> packed(row_count_ * strata::kernels::PLE_ROW_BYTES);
                if (ids.size() != row_count_) {
                    error = "prefill PLE: record window row count differs";
                } else {
                    ok = table_.read_prefill_record_window(ids, chunk_rows_, first_window, packed,
                        [this, &packed, stop](size_t chunk) { return expand(chunk, packed, stop); },
                        [stop] { return stop.stop_requested(); }, error);
                }
            }
        } catch (const std::exception& failure) {
            error = failure.what();
        } catch (...) {
            error = "prefill PLE: record window worker failed";
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!ok) error_ = error.empty() ? "prefill PLE: record window did not complete" : std::move(error);
            done_ = true;
        }
        cv_.notify_all();
    }

    bool expand(size_t chunk, const std::vector<uint8_t>& packed, std::stop_token stop) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (chunk >= expansion_ms_.size() || chunk != ready_ ||
                !cv_.wait(lock, stop, [&] { return allowed_ > chunk; }) || stop.stop_requested())
                return false;
        }
        // Keep the same IQ4_NL expansion as the legacy host worker. Only
        // publish the host buffer after the entire chunk has been written.
        const auto begin = observe_ ? Clock::now() : Clock::time_point{};
        const size_t first = chunk * chunk_rows_;
        const size_t rows = std::min<size_t>(chunk_rows_, row_count_ - first);
        auto* destination = host_buffers_[first_buffer_ ^ (chunk & 1)];
        for (size_t i = 0; i < rows; ++i) {
            strata::kernels::iq4nl_dequant_row(
                packed.data() + (first + i) * strata::kernels::PLE_ROW_BYTES,
                destination + i * strata::kernels::PLE_HEAD_DIM);
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stop.stop_requested()) return false;
            if (observe_) expansion_ms_[chunk] = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            ++ready_;
        }
        cv_.notify_all();
        return true;
    }

    strata::kernels::PleTable& table_;
    const size_t row_count_;
    const uint32_t chunk_rows_;
    const int first_buffer_;
    float* const host_buffers_[2];
    const bool observe_;
    std::vector<double> expansion_ms_;
    std::mutex mu_;
    std::condition_variable_any cv_;
    size_t allowed_ = 1;  // The caller has already retired the first host slot.
    size_t ready_ = 0;
    bool done_ = false;
    std::string error_;
    // Destruction stops the worker, waking buffer admission and joining it
    // before the caller may release its host buffers or request token storage.
    std::jthread worker_;
};

}  // namespace
#endif

struct Prefill::FirstPleRead {
    std::string error;
    // An early return waits for the host gather before releasing its error
    // buffer or the layer-major request's output storage.
    std::future<bool> result;
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
    std::unique_ptr<PrefillPleRecordWindow> record_window;
    int64_t record_window_start = 0;
    int record_window_chunks = 0;

    void start_prefill_record_window(Impl& m, strata::kernels::PleTable& table,
                                     const strata::kernels::PleConsts& consts,
                                     const int64_t* tokens, int64_t n, int64_t first, int buffer,
                                     const int32_t (&initial_prev)[2]) {
        record_window.reset();
        const auto count = std::min(record_window_chunks * m.T, n - first);
        const auto row_count = static_cast<size_t>(count) * strata::kernels::PLE_N_HEADS;
        const auto chunk_rows = static_cast<uint32_t>(m.T * strata::kernels::PLE_N_HEADS);
        const auto make_ids = [&m, consts, tokens, first, count, row_count, initial_prev] {
            std::vector<uint32_t> rows(row_count);
            m.prefill_ple_row_ids(consts, tokens, first, count, initial_prev, rows.data());
            return rows;
        };
        static const bool observe = [] {
            const char* value = std::getenv("STRATA_SYCL_PREFILL_PLE_WAIT_PROFILE");
            return value && std::strcmp(value, "1") == 0;
        }();
        record_window = std::make_unique<PrefillPleRecordWindow>(
            table, row_count, chunk_rows, first == 0, m.ple_emb_host, buffer, observe, make_ids);
        record_window_start = first;
    }
#endif

    bool prefill_read_pending() const {
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
        if (record_window) return true;
#endif
        return result.valid();
    }
};

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
detail::ScratchQsaPlan preflight_qsa(const core::ModelGeometry& g, const core::SessionState& ss) {
    const int64_t primary = detail::scratch_qsa_primary(g.n_layers, g.qsa_interval,
        ss.qsa_states != nullptr, ss.qsa_ord0, ss.qsa_alloc);
    const auto& q = ss.qsa_states[primary];
    const auto s = strata::kernels::qsa_real_shapes();
    if (g.n_head != s.n_head || g.n_head_kv != s.n_head_kv || g.head_dim != s.head_dim ||
        g.idx_q_heads != s.idx_n_head || g.idx_key_dim != s.idx_dim)
        throw std::invalid_argument("prefill scratch: QSA geometry differs from fixed scratch tensors");
    const auto plan = detail::scratch_qsa_plan(ss.max_cells, q.max_cells, q.n_pages, q.n_slots,
        q.kv_mode, g.n_head_kv, g.head_dim, s.page_size, s.idx_block, q.kv_int8, q.kv_q4, q.kv_hybrid);
    if (!q.page_table)
        throw std::invalid_argument("prefill scratch: missing QSA page table");
    const bool device_present = q.kv_hybrid ? q.k_q && q.k_scale && q.v_q4 :
        q.kv_q4 ? q.k_q4 && q.v_q4 :
        q.kv_int8 ? q.k_q && q.v_q && q.k_scale && q.v_scale : q.k_pool && q.v_pool;
    const auto& h = q.host;
    const bool host_present = q.kv_q4 ? h.k_q4 && h.v_q4 :
        q.kv_int8 ? h.k_q && h.v_q && h.k_scale && h.v_scale : h.k_pool && h.v_pool;
    if (!device_present || (q.kv_mode != 0 && !host_present))
        throw std::invalid_argument("prefill scratch: missing QSA storage for its format/mode");
    if (q.kv_mode == 1 && (q.map.page_table != q.page_table || q.map.n_blocks != q.n_pages ||
        q.map.n_slots != q.n_slots || !q.map.slot_block || !q.map.slot_stamp || !q.map.slot_ref ||
        !q.map.miss_block || !q.map.miss_slot || !q.map.ctl))
        throw std::invalid_argument("prefill scratch: incomplete QSA streaming map");
    return plan;
}
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = size_t(detail::scratch_product(detail::scratch_product(
        uint64_t(q0.n_pages), uint64_t(s.n_head_kv)), uint64_t(s.page_size)));
    if (q0.kv_q4) {
        const size_t bytes = size_t(detail::scratch_product(rows, strata::kernels::kv_q4_bytes_per_head((int) s.head_dim)));
        st.k_q4 = o.take<uint8_t>(bytes, ok);
        st.v_q4 = o.take<uint8_t>(bytes, ok);
    } else if (q0.kv_int8) {
        const size_t values = size_t(detail::scratch_product(rows, uint64_t(s.head_dim)));
        const size_t scales = size_t(detail::scratch_product(rows, uint64_t(s.head_dim / 64)));
        st.k_q = o.take<int8_t>(values, ok);
        st.v_q = o.take<int8_t>(values, ok);
        st.k_scale = o.take<uint16_t>(scales, ok);
        st.v_scale = o.take<uint16_t>(scales, ok);
    } else {
        const size_t values = size_t(detail::scratch_product(rows, uint64_t(s.head_dim)));
        st.k_pool = o.take<uint16_t>(values, ok);
        st.v_pool = o.take<uint16_t>(values, ok);
    }
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
#if defined(STRATA_ENABLE_SYCL)
    if (impl_->cache_scratch_lease.pending())
        strata::sycl_backend::cleanup_fail_stop("prefill release before cache loan refill/publication");
    strata::sycl_backend::checked_cleanup([&] {
        const auto drain = [](cudaStream_t queue, const char* role) {
            if (!queue) return;
            const auto status = cudaStreamSynchronize(queue);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "prefill: %s synchronization failed: %s\n", role, cudaGetErrorString(status));
                throw std::runtime_error("prefill scratch retirement failed");
            }
        };
        drain(impl_->cs, "compute");
        if (impl_->copy != impl_->cs) drain(impl_->copy, "copy");
    }, [] {}, "prefill reset/destruction completion uncertain");
#else
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
#endif
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy && impl_->copy != impl_->cs) cudaStreamDestroy(impl_->copy);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    for (void* p : impl_->owned) cudaFree(p);
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
#if defined(STRATA_ENABLE_SYCL)
// The SYCL adapter passes GEMMs to oneMKL without using a caller workspace.
// Skip the take as well: even a zero-sized take consumes an allocator guard.
constexpr size_t GEMM_WS = 0;
#else
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace
#endif

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
#if defined(STRATA_ENABLE_SYCL)
    if(gdn_fp16_storage_requested()) {
        Alloc native;native.count_only=true;
        (void)take_gdn_half(native,T,ok);
        return std::max(a.used,native.used);
    }
    if(strata::gdn_chunk64::requested()) {
        Alloc native;native.count_only=true;
        (void)take_gdn_chunk(native,T,ok);
        return std::max(a.used,native.used);
    }
#endif
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 12288, ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
};
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            if (!mmq::fits(gt, 1280) || !mmq::fits(dt, N)) { p.fallback = true; continue; }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 1280, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, 640));
        }
        return p;
    }();
    return plan;
}
// Opt-in bounded FP16 scratch only: no attention/HC alias or quantized layout changes.
bool compact_moe_fp16() {
    static const bool requested = [] {
        const char* value = std::getenv("STRATA_PREFILL_MOE_COMPACT_FP16");
        return value && std::strcmp(value, "1") == 0;
    }();
    const auto& mp = mmq_plan();
    if (!requested || mp.any || !mp.fallback || std::getenv("STRATA_DBG_NAN") != nullptr) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        if (lay.fmt.empty()) return false;
        for (const auto& f : lay.fmt)
            if (f.n_embd != N || f.n_ff != 640) return false;
    }
    return true;
}
size_t fp16_moe_rows(size_t T) { return T * (compact_moe_fp16() ? 1 : K); }
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused) {
    if (compact_moe_fp16()) return {T * 1280, T * 640, 0, 0};
    if (!fused) return {T * K * 1280, T * K * 640, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), 640)};
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    return {std::max(ts * K * 1280, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max(ts * K * 640, (fused::act_bytes((int64_t) (T * K), 640) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), 640)};
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(fp16_moe_rows(T) * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(fp16_moe_rows(T) * 640, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * 640, ok);
    a.take<float>(T * 640, ok); a.take<uint16_t>(T * 640, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    return a.used;
}
}

namespace {
// Read once from the native child's immutable startup environment. Reject typos;
// never silently select a larger layout after the borrower sized the arena.
int scratch_alias_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_SYCL_PREFILL_SCRATCH_ALIAS");
        if (!v || std::strcmp(v, "0") == 0) return 0;
#if defined(STRATA_ENABLE_SYCL)
        if (std::strcmp(v, "1") == 0) return 1;
#endif
        return -1;
    }();
    return mode;
}
struct ScratchPrefix {
    float *emb, *R, *xn, *grs, *lo, *gated, *inj, *mixed, *bo;
    uint16_t *xn16, *lo16, *mixed_bf, *mixed_h, *xn16_lo = nullptr,
             *lo16_lo = nullptr, *mixed_bf_lo = nullptr;
};
// The actual production planner serves owned, borrowed and alias count-only
// paths. Each omitted take also omits exactly one Alloc guard/alignment unit.
ScratchPrefix take_scratch_prefix(Alloc& o, size_t T, bool alias, bool& ok) {
    ScratchPrefix p;
    p.emb = o.take<float>(T * N, ok); p.R = o.take<float>(T * D, ok);
    p.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;
    p.grs = o.take<float>(T * HC, ok);
    p.xn16 = o.take<uint16_t>(T * D, ok); p.lo = o.take<float>(T * LR, ok);
    p.lo16 = o.take<uint16_t>(T * LR, ok);
    p.gated = o.take<float>(T * D, ok); p.inj = o.take<float>(T * HC, ok);
    p.mixed = alias ? p.emb : o.take<float>(T * N, ok);
    p.mixed_bf = o.take<uint16_t>(T * N, ok);
    p.mixed_h = o.take<uint16_t>(T * N, ok);
    p.bo = alias ? p.emb : o.take<float>(T * N, ok);
    if (bf16x2_hc()) { p.xn16_lo = o.take<uint16_t>(T * D, ok); p.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2()) p.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    return p;
}
int prefill_fallback_attn_layout() {
    static const int layout = [] {
        const char* value = std::getenv("STRATA_PREFILL_ATTN_LAYOUT");
        if (!value) return 0;
#if defined(STRATA_ENABLE_SYCL)
        const int effective = value[0] == '1' && value[1] == '\0' ? 1 : 0;
#else
        const int effective = 0;
#endif
        std::fprintf(stderr, "prefill: STRATA_PREFILL_ATTN_LAYOUT request=%s effective=%d; "
                             "only split fallback attention is affected; prompt matrix dispatch is unchanged\n",
                     value, effective);
        std::fflush(stderr);
        return effective;
    }();
    return layout;
}
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    Impl& m = *impl_;
    detail::ScratchLayoutState::Update layout(m.scratch_layout, true);
    if (!layout.started()) { err = "prefill: init requires reset scratch layout"; return false; }
    try {
        (void) detail::scratch_rows(chunk, g.n_expert, ss.max_cells, K);
        (void) preflight_qsa(g, ss);
    }
    catch (const std::exception& e) { err = e.what(); return false; }
    const int alias_mode = scratch_alias_mode();
    if (alias_mode < 0) {
        err = "prefill: STRATA_SYCL_PREFILL_SCRATCH_ALIAS requires exact 0 or SYCL-only 1";
        return false;
    }
    if (alias_mode && (core::peer_portable() || m.pp || stage_lb_ != 0 || next_ ||
                       (stage_le_ >= 0 && stage_le_ != g.n_layers))) {
        err = "prefill scratch alias: requires one GPU and the full unsplit model";
        return false;
    }
#if defined(STRATA_ENABLE_SYCL)
    {
        if (alias_mode && !stream) { err = "prefill scratch alias: requires an explicit in-order queue"; return false; }
        try {
            auto& q = strata::sycl_backend::queue_for(stream);
            auto runtime = strata::sycl_backend::runtime_for();
            if (q.get_context() != runtime->context() || q.get_device() != runtime->device())
                throw std::invalid_argument("prefill: queue differs from engine runtime domain");
        }
        catch (const std::exception& e) { err = e.what(); return false; }
    }
#endif
    m.scratch_alias = alias_mode == 1;
    (void) prefill_fallback_attn_layout();
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
#ifdef STRATA_ENABLE_SYCL
    m.cache_scratch_parent = cache;
#endif
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
#if defined(STRATA_ENABLE_SYCL)
    if (borrow) try {
        strata::sycl_backend::validate_device_span(borrow, size_t(borrow_bytes),
            strata::sycl_backend::queue_for(m.cs));
    } catch (const std::exception& e) { err = e.what(); return false; }
#endif
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && cudaHostAlloc((void**) &m.hand[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        try { m.owned.push_back(m.tok_dev); }
        catch (...) { (void) cudaFree(m.tok_dev); m.tok_dev = nullptr; throw; }
        m.tok_host.resize((size_t) chunk);
    }
#if defined(STRATA_ENABLE_SYCL)
    // Keep prefill transfers and GEMMs on one in-order queue. On the B570 with
    // oneAPI 2026.1, the two-queue ring stalls at realistic expert matrix sizes.
    // Host staging remains parallel; the compute queue belongs to the caller.
    m.copy = m.cs;
#else
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
#endif
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32) : files ? 32 : std::max(2, std::min(4, hw / 4));
        if (files && std::getenv("STRATA_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess) ok = false;
        else {
            try { m.owned.push_back(m.ident_table); }
            catch (...) { (void) cudaFree(m.ident_table); m.ident_table = nullptr; throw; }
            if (cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                ok = false;
        }
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = GEMM_WS ? o.take<uint8_t>(GEMM_WS, ok) : nullptr;
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
    }
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
#if defined(STRATA_ENABLE_SYCL)
    // The owned KV staging extent follows the session context. Chunk relayout
    // drains the users of these buffers and only changes the borrowed layout.
    if (stage_own()) {
        take_stage(o, ss, strata::kernels::qsa_real_shapes(), m.stage, ok);
        if (!ok) {
            err = "prefill: owned KV staging buffers do not fit";
            return false;
        }
    }
#endif
    layout.commit();
#ifdef STRATA_ENABLE_SYCL
    m.borrowed_base = borrow; m.borrowed_capacity = borrow_bytes; m.borrowed_used = o.used;
    m.borrowed_layout_generation = m.scratch_layout.generation();
#endif
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    const ScratchPrefix p = take_scratch_prefix(o, T, m.scratch_alias, ok);
    if (!ok) return false; // no aliases or null-pointer arithmetic after a failed take
    m.emb = p.emb; m.R = p.R; m.xn = p.xn; m.grs = p.grs;
    m.xn16 = p.xn16; m.lo = p.lo; m.lo16 = p.lo16;
    m.gated = p.gated; m.inj = p.inj; m.mixed = p.mixed;
    m.mixed_bf = p.mixed_bf; m.mixed_h = p.mixed_h; m.bo = p.bo;
    m.xn16_lo = p.xn16_lo; m.lo16_lo = p.lo16_lo; m.mixed_bf_lo = p.mixed_bf_lo;
#if defined(STRATA_ENABLE_SYCL)
    // Reuse the reserved FP32 arena, retaining the original short-input layout.
    // R16 and gated_b16 occupy disjoint halves of the old gated allocation.
    (void)native16::requested(); // validate the immutable startup setting
    (void)native16::qsa::requested();
    (void)native16::qsa::streaming_requested();
    (void)native16::qsa::attention_math(); // immutable startup selector
    m.R16 = reinterpret_cast<uint16_t*>(m.gated);
    m.gated_b16 = m.R16 + T * D;
    m.lo_b16 = reinterpret_cast<uint16_t*>(m.lo);
    m.bo_b16 = reinterpret_cast<uint16_t*>(m.bo);
#endif
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = int64_t(preflight_qsa(g, ss).max_blocks);
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz);
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert, fz)});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        if (!ok || !base) return false; // never reinterpret a failed borrowed region as owned
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * ZV, ok);
#if defined(STRATA_ENABLE_SYCL)
        if(gdn_fp16_storage_requested()) {
            Alloc native;native.base=base;native.cap=region;native.owned=&m.owned;
            m.gdn_half=take_gdn_half(native,T,ok);
        }
        if(strata::gdn_chunk64::requested()) {
            Alloc native;native.base=base;native.cap=region;native.owned=&m.owned;
            m.gdn_chunk=take_gdn_chunk(native,T,ok);
        }
#endif
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * 12288, ok);
        m.q = b.take<float>(T * ZV, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(T * 512, ok);
        m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
#if defined(STRATA_ENABLE_SYCL)
        // K uses both halves of its original float reservation. Raw and
        // normalized/rotated BF16 views must coexist during the fused kernel.
        m.qsa_Kraw16 = reinterpret_cast<uint16_t*>(m.Kc);
        m.qsa_Krope16 = m.qsa_Kraw16 ? m.qsa_Kraw16 + T * 512 : nullptr;
        m.qsa_V16 = reinterpret_cast<uint16_t*>(m.Vc);
        m.qsa_Qfull16 = reinterpret_cast<uint16_t*>(m.Qf);
        m.qsa_q16 = reinterpret_cast<uint16_t*>(m.q);
        m.qsa_attn16 = reinterpret_cast<uint16_t*>(m.attn);
#endif
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.compact_moe_fp16 = compact_moe_fp16();
        m.Xs = mp.fallback ? c.take<uint16_t>(fp16_moe_rows(T) * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(fp16_moe_rows(T) * 640, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * 640, ok); m.sup = c.take<float>(T * 640, ok); m.sh_h = c.take<uint16_t>(T * 640, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
#if defined(STRATA_ENABLE_SYCL)
        m.GU_b16 = reinterpret_cast<uint16_t*>(m.GU);
        m.Dm_b16 = reinterpret_cast<uint16_t*>(m.Dm);
        m.sgate_b16 = reinterpret_cast<uint16_t*>(m.sgate);
        m.sup_b16 = reinterpret_cast<uint16_t*>(m.sup);
        m.shared_b16 = reinterpret_cast<uint16_t*>(m.shared);
#endif
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(1280 * 2560, ok); m.dq_d[i] = o.take<uint16_t>(2560 * 640, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    // PLE lands after layer 0's bo has been consumed; its only device reads
    // are in layer 1, before that layer's first mixed write (also for short runs).
    m.ple_emb = m.scratch_alias ? m.emb : o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
#if defined(STRATA_ENABLE_SYCL)
    if (!stage_own()) take_stage(o, ss, s, m.stage, ok);
#else
    take_stage(o, ss, s, m.stage, ok);
#endif
    m.T = (int64_t) T;
    if (mmq_plan().fallback || std::getenv("STRATA_PREFILL_MOE_COMPACT_FP16") != nullptr) {
        std::fprintf(stderr, "strata prefill: FP16 MoE compact requested=%d effective=%d, chunk=%zu, "
                             "scratch rows=%zu, accounted=%llu, shared region=%llu bytes\n",
                     std::getenv("STRATA_PREFILL_MOE_COMPACT_FP16") != nullptr, m.compact_moe_fp16,
                     T, fp16_moe_rows(T), (unsigned long long) o.used, (unsigned long long) m.region_bytes);
        std::fflush(stderr);
    }
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
#ifdef STRATA_ENABLE_SYCL
    if (m.cache_scratch_lease.pending()) {
        err = "prefill: relayout prohibited until cache loan refill/publication"; return false;
    }
#endif
    if (!m.scratch_layout.ready()) {
        err = "prefill: scratch layout unavailable; reset and initialize again"; return false;
    }
    if (m.scratch_alias && (core::peer_portable() || m.pp || stage_lb_ != 0 ||
                            stage_le_ != m.g->n_layers || next_ || hand_in_ || m.copy != m.cs)) {
        err = "prefill scratch alias: relayout requires the original unsplit topology"; return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    // From the first retirement attempt through every take and GEMM rebind,
    // failure/exception poisons the partially changed layout. Owners survive
    // until checked retirement/reset; no later run may use its mixed fields.
    detail::ScratchLayoutState::Update layout(m.scratch_layout, false);
    if (!layout.started()) { err = "prefill: scratch layout generation unavailable"; return false; }
#if defined(STRATA_ENABLE_SYCL)
    try {
        strata::sycl_backend::validate_device_span(borrow, size_t(borrow_bytes),
            strata::sycl_backend::queue_for(m.cs));
    } catch (const std::exception& e) { err = e.what(); return false; }
#endif
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = GEMM_WS ? o.take<uint8_t>(GEMM_WS, ok) : nullptr;
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    layout.commit();
#ifdef STRATA_ENABLE_SYCL
    m.borrowed_base = borrow; m.borrowed_capacity = borrow_bytes; m.borrowed_used = o.used;
    m.borrowed_layout_generation = m.scratch_layout.generation();
#endif
    return true;
}

int64_t Prefill::chunk() const { return impl_->scratch_layout.ready() ? impl_->T : 0; }

#ifdef STRATA_ENABLE_SYCL
bool Prefill::bind_cache_scratch_lease(const core::CacheScratchLease& lease, std::string& err) {
    Impl& m = *impl_;
    if (m.cache_scratch_lease.pending()) {
        err = "prefill: cannot replace a pending cache scratch loan"; return false;
    }
    if (!m.borrowed || !m.scratch_layout.ready() || !m.cache_scratch_parent ||
        m.cache != m.cache_scratch_parent || !m.cs || m.copy != m.cs ||
        !m.scratch_alias || !m.cache_scratch_layout_covered(lease,false)) {
        err = "prefill: cache lease does not cover the sealed layout/owner/queue"; return false;
    }
    m.cache_scratch_lease = lease;
    m.lease_layout_generation = m.scratch_layout.generation();
    return true;
}
bool Prefill::has_cache_scratch_lease() const { return impl_ && bool(impl_->cache_scratch_lease); }
bool Prefill::activate_cache_scratch_lease(const std::function<bool()>& retire, std::string& err) {
    Impl& m = *impl_;
    if (!m.cache_scratch_parent || !m.scratch_layout.ready() ||
        m.lease_layout_generation != m.scratch_layout.generation() ||
        !m.cache_scratch_layout_covered(m.cache_scratch_lease,false)) {
        err = "prefill: cache scratch activation requires the bound current layout"; return false;
    }
    try { return m.cache_scratch_parent->activate_scratch_loan(m.cache_scratch_lease, retire); }
    catch (const std::exception& e) { err = e.what(); return false; }
}
bool Prefill::retire_cache_scratch_lease(std::string& err) {
    Impl& m = *impl_;
    if (!m.cache_scratch_parent || !m.cache_scratch_lease || !m.cache_scratch_authorized()) {
        err = "prefill: cache scratch retirement requires the active current layout"; return false;
    }
    try {
        return m.cache_scratch_parent->retire_scratch_loan(m.cache_scratch_lease, [&] {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess ||
                (m.copy != m.cs && cudaStreamSynchronize(m.copy) != cudaSuccess))
                strata::sycl_backend::cleanup_fail_stop("cache scratch borrower completion uncertain");
            return true;
        });
    } catch (const std::exception& e) { err = e.what(); return false; }
}
#endif

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err) {
    Impl& m = *impl_;
    if (!m.scratch_layout.ready()) {
        err = "prefill: scratch layout unavailable; reset and initialize again"; return false;
    }
#ifdef STRATA_ENABLE_SYCL
    if (!m.cache_scratch_entry(err)) return false;
#endif
    static const bool off = [] { const char* v = std::getenv("STRATA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] { const char* v = std::getenv("STRATA_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off || n <= 0 || m.g == nullptr || m.region == nullptr || (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok)) ||
        st.kv_hybrid || mtp.device() != m.device)
        return false;
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn) return false;
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return false;
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; STRATA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return false;
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return false;
    static const bool timing = std::getenv("STRATA_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) cudaStreamSynchronize(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    detail::DraftHostUploads uploads(next_tokens, n, r0, B, g.hc, q8);
#ifdef STRATA_ENABLE_SYCL
    cudaError_t upload_drain_status = cudaSuccess;
    detail::DraftUploadGuard upload_guard(
        [&]() noexcept {
            upload_drain_status = cudaStreamSynchronize(m.cs);
            return upload_drain_status == cudaSuccess;
        },
        [&]() noexcept {
            std::fprintf(stderr, "strata prefill: draft host uploads did not drain: %s; aborting with upload storage live\n",
                         cudaGetErrorString(upload_drain_status));
            std::fflush(stderr);
            std::abort();
        });
#endif
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
#ifdef STRATA_ENABLE_SYCL
        upload_guard.arm();
#endif
        if (q8 && cudaMemcpyAsync(bnd, uploads.bounds(b0), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (cudaMemcpyAsync(tok, uploads.tokens(b0), (size_t) nb * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
#ifdef STRATA_ENABLE_SYCL
    upload_guard.retire();
#endif
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
bool Prefill::set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    if (m.scratch_alias || scratch_alias_mode() == 1) {
        err = "prefill scratch alias: peer attachment is unsupported"; return false;
    }
    if (!peer->p2p()) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    if (!mmq_plan().any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    const MmqPlan& mp = mmq_plan();
    if (cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) != cudaSuccess) { err = "prefill peer: event"; return false; }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = peer->device();
    cudaSetDevice(pp->dev);
    bool ok = cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    {
        const char* v = std::getenv("STRATA_PF_PEER_OUT_PIPE");   // =0: one copy after the last group (the A/B)
        pp->out_pipe = (v == nullptr || std::atoi(v) != 0) || pp->compact;   // compact always pipes
    }
    if (ok && pp->out_pipe) {
        ok = cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    }
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        pp->owned.push_back(p);
        return p;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    {
        const char* v = std::getenv("STRATA_PF_PEER_COMPACT");
        pp->compact = v == nullptr || std::atoi(v) != 0;
    }
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;   // no row cap: only the row tables grow with it
        pp->G = m.T_max;              // one expert never has more rows than the chunk has tokens
        const int64_t Gr = pp->G;
        pp->Xq_g = take(mmq::q8_bytes(Gr, N));
        pp->Hq_g = take(mmq::q8_bytes(Gr, 640));
        pp->GU_g = (float*) take((size_t) Gr * 1280 * 4);
        pp->H_g = (float*) take((size_t) Gr * 640 * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
        const char* fs = std::getenv("STRATA_PF_PEER_STREAM");
        pp->ps_frac = fs ? std::atof(fs) : 0.35;   // measured: 0.25-0.5 all ~1950-1970 at 32K, 0.35 best
        if (pp->ps_frac > 0.0 && !mp.fallback && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("STRATA_PF_PEER_RING"); pr != nullptr) pp->RP = std::atoi(pr);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = (uint8_t*) take((size_t) MAXBLOB());
                ok = ok && cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, 640));
        pp->GU = (float*) take((size_t) R * 1280 * 4);
        pp->H = (float*) take((size_t) R * 640 * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    pp->src = (int32_t*) take((size_t) Rt * 4);
    pp->ident = (int32_t*) take((size_t) Rt * 4);
    pp->bounds = (int32_t*) take((size_t) (2 * (NE + NE / MMQ_GROUP + 2)) * 4);
    pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        mmq::iota(pp->ident, pp->cap_rows, pp->s);
        ok = cudaStreamSynchronize(pp->s) == cudaSuccess;
    }
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(prev);
    if (!ok) { err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib or lower --peer-prefill-rows)"; return false; }
    std::fprintf(stderr, "strata prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
double Prefill::pinned_share() { return g_pinned_share; }

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk) {
    (void) detail::scratch_rows(chunk, g.n_expert, ss.max_cells, K);
    const auto qsa_plan = preflight_qsa(g, ss);
    const int alias_mode = scratch_alias_mode();
    if (alias_mode < 0)
        throw std::invalid_argument("prefill: STRATA_SYCL_PREFILL_SCRATCH_ALIAS requires exact 0 or SYCL-only 1");
    if (alias_mode && core::peer_portable())
        throw std::invalid_argument("prefill scratch alias: peer topology is unsupported");
    // the same allocation sequence as `init`, counted
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    if (GEMM_WS) o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    if (alias_mode) {
        (void) take_scratch_prefix(o, T, true, ok);
    } else {
    f(T * N); f(T * D); f(T * D); o.take<uint16_t>(T * D, ok); f(T * LR); o.take<uint16_t>(T * LR, ok);
    f(T * D); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); f(T * N);
    if (bf16x2_hc()) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2()) o.take<uint16_t>(T * N, ok);
    }
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = int64_t(qsa_plan.max_blocks);
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, true))}), ok);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(1280 * 2560, ok); o.take<uint16_t>(2560 * 640, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    if (!alias_mode) f(T * N);
    f((size_t) strata::kernels::NG_HC_DIM);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return detail::scratch_with_slack(o.used, 8u << 20);
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    if (X_lo) gm.bf16(X_lo, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}
#if defined(STRATA_ENABLE_SYCL)
bool native_proj_vendor16(Gemm& gm, const core::WeightRef* w, const uint16_t* x, uint16_t* y,
                          int64_t rows, const std::string& name, std::string& err) {
    if (!w->native_data || w->ne0 <= 0 || w->ne1 <= 0 ||
        !strata::kernels::iq_row_bytes(w->native_type,w->ne0) || gm.scratch_elems() < w->ne0) {
        err="prefill vendor FP16: unsupported native weight "+name;return false;
    }
    const int64_t k=w->ne0,n=w->ne1,block=gm.scratch_elems()/k;
    const size_t bytes=strata::kernels::iq_row_bytes(w->native_type,k);
    for(int64_t r=0;r<n;r+=block) {
        const int64_t count=std::min(block,n-r);
        strata::kernels::iq_dequant_f16(w->native_type,
            static_cast<const uint8_t*>(w->native_data)+size_t(r)*bytes,
            count*k,gm.scratch(),gm.stream());
        gm.f16_vendor_out16(x,gm.scratch(),y+r,rows,count,k,n);
    }
    return true;
}
bool bf16_proj16(Gemm& gm, const core::WeightRef* w, const uint16_t* x, uint16_t* y,
                 int64_t rows, const std::string& name, std::string& err) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) {
        err = "prefill native16: " + name + " is not a resident BF16 tensor"; return false;
    }
    gm.bf16_out16(x, static_cast<const uint16_t*>(w->data), y, rows,
                  w->ne1 > 0 ? w->ne1 : 1, w->ne0, true);
    return true;
}
bool native_proj16(Gemm& gm, const core::WeightRef* w, const uint16_t* x, uint16_t* y,
                   int64_t rows, const std::string& name, std::string& err) {
    if (!w->native_data || w->ne0 <= 0 || w->ne1 <= 0 ||
        !strata::kernels::iq_row_bytes(w->native_type, w->ne0) || gm.scratch_elems() < w->ne0) {
        err = "prefill native16: unsupported native weight " + name; return false;
    }
    const int64_t k = w->ne0, n = w->ne1, block = gm.scratch_elems() / k;
    const size_t row_bytes = strata::kernels::iq_row_bytes(w->native_type, k);
    for (int64_t r = 0; r < n; r += block) {
        const int64_t count = std::min(block, n - r);
        strata::kernels::iq_dequant_f16(w->native_type,
            static_cast<const uint8_t*>(w->native_data) + size_t(r) * row_bytes,
            count * k, gm.scratch(), gm.stream());
        gm.f16_out16(x, gm.scratch(), y + r, rows, count, k, true, n);
    }
    return true;
}
#endif

}  // namespace

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj"};
// Default-OFF host-only observation. No events, queue queries or device copies.
struct RoutedBlobPayload {
    uint64_t bytes = 0, calls = 0, direct = 0, staged = 0, reused = 0;
    void add(size_t nb, bool pinned, bool live) {
        bytes += (uint64_t) nb; ++calls;
        if (pinned) ++direct; else ++staged;
        if (live) ++reused;
    }
    void merge(const RoutedBlobPayload& p) {
        bytes += p.bytes; calls += p.calls; direct += p.direct;
        staged += p.staged; reused += p.reused;
    }
};
struct RoutedFp16Observation {
    bool requested = false, on = false;
    const char* decline = "not_admitted";
    // Allocated only after admission; one count per exact ne, including zero.
    std::vector<uint64_t> hist, layer_chunks;
    RoutedBlobPayload payload;
    uint64_t chunks = 0, tails = 0, layer_count = 0, active = 0, zero = 0;
    uint64_t gu_calls = 0, d_calls = 0, gu_rows = 0, d_rows = 0, resident_calls = 0;
    int64_t chunk_min = 0, chunk_max = 0, chunk_last = 0, max_ne = 0;
    int64_t tokens = 0, position = 0, configured_chunk = 0, capacity = 0;
    int64_t streamed0 = 0, dma0 = 0, resident0 = 0;
    double host0 = 0;
    void reject(const char* why) { on = false; decline = why; }
    void chunk(int64_t T) {
        if (!on) return;
        if (T <= 0 || T > capacity) { reject("actual_chunk_out_of_scope"); return; }
        if (!chunks) chunk_min = T;
        chunk_min = std::min(chunk_min, T); chunk_max = std::max(chunk_max, T);
        chunk_last = T; ++chunks; if (T < configured_chunk) ++tails;
    }
    void counts(int64_t l, int64_t T, const std::vector<int32_t>& cnt) {
        if (!on) return;
        // Validate the entire authoritative host count table before indexing.
        int64_t rows = 0;
        if (cnt.size() != 512 || l < 0 || (size_t) l >= layer_chunks.size()) {
            reject("count_table_out_of_scope"); return;
        }
        for (int32_t ne : cnt) {
            if (ne < 0 || ne > T || ne > capacity) { reject("expert_ne_exceeds_actual_chunk"); return; }
            rows += ne;
        }
        if (rows != T * K) { reject("route_row_sum_mismatch"); return; }
        ++layer_count; ++layer_chunks[(size_t) l];
        for (int32_t ne : cnt) {
            ++hist[(size_t) ne];
            if (ne) ++active; else ++zero;
            max_ne = std::max<int64_t>(max_ne, ne);
        }
    }
    void gu(int64_t ne, int slot) {
        if (!on) return;
        ++gu_calls; gu_rows += (uint64_t) ne;
        if (slot < 0) ++resident_calls;
    }
    void down(int64_t ne) { if (on) { ++d_calls; d_rows += (uint64_t) ne; } }
    void emit(bool compact, bool timing, const double* phases, double wall,
              int64_t streamed, int64_t dma, int64_t resident, double host) {
        if (!requested) return;
        if (on) {
            uint64_t hist_total = 0, hist_rows = 0;
            for (size_t ne = 0; ne < hist.size(); ++ne) {
                hist_total += hist[ne]; hist_rows += (uint64_t) ne * hist[ne];
            }
            if (!layer_count || hist_total != 512ull * layer_count || zero + active != hist_total ||
                hist[0] != zero || hist_total - hist[0] != active || gu_calls != active || d_calls != active ||
                hist_rows != gu_rows || hist_rows != d_rows)
                reject("histogram_or_call_accounting_mismatch");
        }
        // Bounds: <=8193 histogram pairs and <=512 format rows; <1 MiB.
        std::string line = "strata routed fp16 observation: {\"version\":2,\"run_return\":\"success\",\"effective\":";
        line += on ? "true" : "false";
        if (!on) {
            line += ",\"reason\":\""; line += decline; line += "\"}\n";
            std::fputs(line.c_str(), stderr); return;
        }
        auto num = [&](const char* key, uint64_t v) {
            line += ",\""; line += key; line += "\":"; line += std::to_string(v);
        };
        num("input_tokens", tokens); num("position0", position);
        num("configured_chunk", configured_chunk); num("hist_capacity_ne", capacity);
        num("compact_fp16", compact); num("routing_k", K); num("experts", 512);
        num("chunks", chunks); num("tail_chunks", tails);
        num("actual_chunk_min", chunk_min); num("actual_chunk_max", chunk_max); num("actual_chunk_last", chunk_last);
        num("layer_chunks", layer_count); num("zero_experts", zero); num("active_experts", active);
        num("max_ne", max_ne); num("gu_calls", gu_calls); num("down_calls", d_calls);
        num("gu_rows", gu_rows); num("down_rows", d_rows); num("resident_expert_calls", resident_calls);
        num("shape_gu_flops", gu_rows * 2ull * 1280 * N);
        num("shape_down_flops", d_rows * 2ull * N * 640);
        num("blob_h2d_requested_submission_payload_bytes", payload.bytes); num("blob_h2d_attempted_host_copy_calls", payload.calls);
        num("blob_h2d_attempted_direct_pinned_copy_calls", payload.direct); num("blob_h2d_attempted_stager_copy_calls", payload.staged);
        num("blob_h2d_attempts_reusing_live_slots", payload.reused);
        num("blob_h2d_attempted_copy_groups", payload.calls); // FP16: one blob per submission, no grouped gather.
        num("stats_experts_streamed_delta", streamed - streamed0);
        num("stats_experts_dma_delta", dma - dma0);
        num("stats_experts_resident_delta", resident - resident0);
        line += ",\"hist_ne_count\":[";
        bool first = true;
        for (size_t ne = 0; ne < hist.size(); ++ne) if (hist[ne]) {
            if (!first) line += ','; first = false;
            line += '[' + std::to_string(ne) + ',' + std::to_string(hist[ne]) + ']';
        }
        line += "],\"native_format_layer_chunks\":[";
        const auto& lay = strata::kernels::cpu::expert_layout();
        first = true;
        for (size_t l = 0; l < layer_chunks.size(); ++l) if (layer_chunks[l]) {
            if (!first) line += ','; first = false;
            const auto& f = lay.fmt[l];
            // Fields: layer,chunks,GU type,D type,GU matrix bytes,D matrix bytes,blob bytes,up offset,down offset.
            line += '[' + std::to_string(l) + ',' + std::to_string(layer_chunks[l]) + ',';
            line += std::to_string(f.gu_type) + ',' + std::to_string(f.d_type) + ',';
            line += std::to_string(2ull * f.n_ff * f.gu_row) + ',';
            line += std::to_string((uint64_t) f.n_embd * f.d_row) + ',';
            line += std::to_string(lay.blob_bytes((int64_t) l)) + ',';
            line += std::to_string(f.up_off) + ',' + std::to_string(f.down_off) + ']';
        }
        char b[160];
        std::snprintf(b, sizeof b, "],\"wall_ms\":%.3f,\"stats_host_staging_ms_delta\":%.3f,\"pf_timing_enabled\":%s",
                      wall, host - host0, timing ? "true" : "false");
        line += b;
        line += ",\"pf_timeline_ms_by_phase\":[";
        if (timing) for (int i = 0; i < kPfCount; ++i) {
            std::snprintf(b, sizeof b, "%s%.3f", i ? "," : "", phases[i]); line += b;
        }
        line += "],\"scope\":\"routed_fp16_only\",\"payload_semantics\":\"requested_copy_submission_bytes_not_successful_dma_or_link_traffic\","
                "\"timing_semantics\":\"existing_nonexclusive_event_mark_intervals\"}\n";
        if (line.size() > 1024 * 1024) {
            std::fputs("strata routed fp16 observation: {\"version\":2,\"run_return\":\"success\",\"effective\":false,"
                       "\"reason\":\"output_budget_exceeded\"}\n", stderr);
            return;
        }
        std::fputs(line.c_str(), stderr);
    }
};
struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, cudaStream_t s) {   // the peer device is current
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
        cudaSetDevice(prev);
    }
};
}  // namespace

#if defined(STRATA_ENABLE_SYCL)
#include "moe_window.inc"
#endif
#include "layer_major.inc"

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err,
                       FirstPleRead* first_ple) {
    err.clear();
    Impl& m = *impl_;
    if (!m.scratch_layout.ready()) {
        err = "prefill: scratch layout unavailable; reset and initialize again"; return false;
    }
#ifdef STRATA_ENABLE_SYCL
    if (!m.cache_scratch_entry(err)) return false;
#endif
    if (m.scratch_alias && (core::peer_portable() || m.pp ||
                            (!m.layer_major_active && (stage_lb_ != 0 || stage_le_ != m.g->n_layers)) ||
                            next_ || hand_in_ || m.copy != m.cs)) {
        err = "prefill scratch alias: topology changed after init"; return false;
    }
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    // A single in-order queue already orders device-ring copies and reads.
    // The threaded issuer receives slots after the consumer queues their last read;
    // the routed walk likewise queues a read before reusing its slot. Host staging
    // buffers still wait for their DMA completion in Stager.
    bool copy_events = true;
#if defined(STRATA_ENABLE_SYCL)
    static const bool same_queue = [] {
        const char* v = std::getenv("STRATA_SYCL_PREFILL_SAME_QUEUE");
        return v && std::atoi(v) != 0;
    }();
    copy_events = !same_queue || m.copy != m.cs;
#endif
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
#if defined(STRATA_ENABLE_SYCL)
    enum class PrefillKvReuse { reload, aligned, partial_page, dflash2_taps };
    static const PrefillKvReuse prefill_kv_reuse = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_KEEP_KV_STAGE");
        if (!value || std::strcmp(value, "0") == 0) return PrefillKvReuse::reload;
        if (std::strcmp(value, "1") == 0) return PrefillKvReuse::aligned;
        if (std::strcmp(value, "partial-page") == 0) return PrefillKvReuse::partial_page;
        if (std::strcmp(value, "dflash2-taps") == 0) return PrefillKvReuse::dflash2_taps;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_KEEP_KV_STAGE requires 0, 1, partial-page or dflash2-taps");
    }();
    static const bool prefill_pack_suffix = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PACK_KV_SUFFIX");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_PACK_KV_SUFFIX requires 0 or 1");
    }();
    // A single layer-major pass owns its staging pool until run_impl returns.
    const bool owns_layer_stage = (prefill_kv_reuse != PrefillKvReuse::reload || prefill_pack_suffix) &&
        m.layer_major_active && m.native16_active &&
        LE == LB + 1 && LE < g.n_layers && !m.pp && !next_ &&
        same_queue && m.copy == m.cs && stage_own();
    // The typed tap reads the BF16 residual on m.cs and writes its own tap
    // buffer. For captured layers require one full resident window, whose
    // attention pieces drain before FFN and the tap callback.
    const bool tapped_window = prefill_kv_reuse == PrefillKvReuse::dflash2_taps &&
        m.moe_window && m.moe_window->maximum_rows == n && m.layer_major_residual.gpu_rows == n;
    const bool aligned_dflash2 = prefill_kv_reuse == PrefillKvReuse::aligned ||
        prefill_kv_reuse == PrefillKvReuse::dflash2_taps;
    const bool dflash2_stage_safe = aligned_dflash2 && on_layer.target<Dflash2PrefillTaps::LayerTap>() &&
        (!Dflash2PrefillTaps::captures_layer(LB) || tapped_window);
    const bool keep_kv_stage = prefill_kv_reuse != PrefillKvReuse::reload && owns_layer_stage &&
        (!on_layer || dflash2_stage_safe);
    const bool keep_packed_kv = prefill_pack_suffix && owns_layer_stage && !on_layer;
    // No prefix is trusted on entry, including a resumed or cancelled request.
    int64_t kv_stage_end = -1;
    int64_t packed_kv_end = -1;
    const bool report_packed_kv = m.layer_major_active && std::getenv("STRATA_SYCL_PREFILL_PACK_KV_SUFFIX");
    uint64_t packed_pages_written = 0, packed_pages_reused = 0;
    static const char* const qsa_grouped_ids = std::getenv("STRATA_SYCL_PREFILL_QSA_GROUPED_IDS");
    static const bool use_qsa_grouped_ids = [] {
        if (!qsa_grouped_ids || std::strcmp(qsa_grouped_ids, "0") == 0) return false;
        if (std::strcmp(qsa_grouped_ids, "1") == 0) return true;
        throw std::invalid_argument("STRATA_SYCL_PREFILL_QSA_GROUPED_IDS requires 0 or 1");
    }();
    const bool report_qsa_ids = m.layer_major_active && qsa_grouped_ids;
    uint64_t qsa_grouped_chunks = 0, qsa_explicit_chunks = 0;
    // Expose actual reload/reuse counts in both arms of a clean comparison.
    // Each attention layer publishes once, after all its chunks have finished.
    const bool report_kv_stage = m.layer_major_active &&
        (std::getenv("STRATA_TRACE") || std::getenv("STRATA_SYCL_PREFILL_KEEP_KV_STAGE"));
    uint64_t kv_reloaded_pages = 0, kv_reused_pages = 0;
#endif
    // Observe the route only when an explicit layout comparison is requested.
    // These are host call/row counts; no device timers, waits or kernel changes.
    const bool observe_attn_dispatch = std::getenv("STRATA_PREFILL_ATTN_LAYOUT") != nullptr;
    uint64_t matrix_chunks = 0, matrix_queries = 0, fallback_chunks = 0,
             fallback_queries = 0, fallback_batches = 0;
    // the next stage reads chunk c on a thread while this one reads chunk c + 1 (declared first: an early return
    // waits for it before anything it reads goes away)
    std::string next_err;
    std::future<bool> next_run;
    int hand_buf = 0;
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    RoutedFp16Observation ro;
    const char* ro_flag = std::getenv("STRATA_PREFILL_ROUTED_FP16_OBSERVE");
    ro.requested = ro_flag && std::strcmp(ro_flag, "1") == 0;
    if (ro.requested) {
#if defined(STRATA_ENABLE_SYCL)
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* mmq = std::getenv("STRATA_PREFILL_MMQ");
        if (!mmq || std::strcmp(mmq, "0") != 0 || mmq_plan().any || !mmq_plan().fallback)
            ro.reject("requires_explicit_all_fp16_mmq_zero");
        else if (!m.src)
            ro.reject("requires_native_expert_source");
        else if (m.pp || core::peer_portable() || next_ || hand_in_ || LB != 0 || LE != g.n_layers)
            ro.reject("peer_or_split_stage_out_of_scope");
        else if (N != 2560 || K != 10 || g.n_embd != N || g.n_expert != 512 || ss.k != K ||
                 g.n_layers <= 0 || g.n_layers > 512 || n <= 0 || n > 262144 || pos0 < 0 ||
                 m.T <= 0 || m.T > 8192 || m.T_max < m.T || m.T_max > 8192)
            ro.reject("geometry_or_capacity_out_of_scope");
        else if (!lay.native || lay.n_expert != 512 || lay.fmt.size() != (size_t) g.n_layers ||
                 lay.bytes.size() != lay.fmt.size())
            ro.reject("requires_complete_native_layout");
        else {
            bool formats_ok = true;
            for (size_t l = 0; l < lay.fmt.size(); ++l) {
                const auto& f = lay.fmt[l];
                if (f.n_embd != N || f.n_ff != 640 || f.gu_type < 0 || f.d_type < 0 ||
                    !f.gu_row || !f.d_row || !lay.blob_bytes((int64_t) l) ||
                    lay.blob_bytes((int64_t) l) != f.bytes) formats_ok = false;
            }
            if (!formats_ok) ro.reject("native_format_out_of_scope");
            else {
                try {
                    ro.hist.resize((size_t) m.T_max + 1, 0);
                    ro.layer_chunks.resize((size_t) g.n_layers, 0);
                    ro.on = true;
                } catch (const std::bad_alloc&) { ro.reject("host_observation_allocation_failed"); }
            }
        }
#else
        ro.reject("requires_sycl_engine");
#endif
        ro.tokens = n; ro.position = pos0; ro.configured_chunk = m.T; ro.capacity = m.T_max;
        ro.streamed0 = stats_.experts_streamed; ro.dma0 = stats_.experts_dma;
        ro.resident0 = stats_.experts_resident; ro.host0 = stats_.ms_experts_host;
    }
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // Native PLE may have no canonical key. Evaluate ready() only after the
    // private active-layer key is composed, never against withdrawn ss.ple.w.
    auto prefill_ple = ss.ple;
    if (m.native_dense_overlay) {
        const auto it = m.native_dense_overlay->find("blk.1.ple_key.weight");
        if (it != m.native_dense_overlay->end()) {
            const auto& key = it->second;
            if(key.native_type>=0) {
                if (!key.native_data || !key.native_q8_1) {
                    err = "prefill dense bank: active PLE native key absent"; return false;
                }
                prefill_ple.w.key_native_data = key.native_data;
                prefill_ple.w.key_native_type = key.native_type;
                prefill_ple.w.key_native_q8_1 = key.native_q8_1;
            } else {
                // Combined overlays also contain a persistent canonical PLE
                // key (BF16 in the current pack). It is not a native override.
                if(!key.resident || !key.data) {err="prefill canonical PLE key absent";return false;}
                prefill_ple.w.key_native_data=nullptr;prefill_ple.w.key_native_q8_1=nullptr;prefill_ple.w.key_native_type=-1;
                prefill_ple.w.key_bf16=nullptr;prefill_ple.w.key_codes=nullptr;prefill_ple.w.key_scales=nullptr;
                if(!key.quantized()) prefill_ple.w.key_bf16=static_cast<const uint16_t*>(key.data);
                else {prefill_ple.w.key_codes=static_cast<const uint8_t*>(key.data);
                    prefill_ple.w.key_scales=reinterpret_cast<const float*>(prefill_ple.w.key_codes+key.codes_bytes);}
            }
        }
    }
    const bool ple_on = prefill_ple.ready() && LB <= 1 && 1 < LE;
#if defined(STRATA_ENABLE_SYCL)
    static const bool ple_wait_profile = [] {
        const char* value = std::getenv("STRATA_SYCL_PREFILL_PLE_WAIT_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool observe_ple_wait = ple_on && m.layer_major_active && ple_wait_profile;
    static const bool ple_record_audit = [] {
        const char* value = std::getenv("STRATA_PREFILL_PLE_RECORD_AUDIT");
        return value && std::strcmp(value, "1") == 0;
    }();
    const bool observe_ple_timeline = observe_ple_wait && ple_record_audit;
#else
    constexpr bool observe_ple_wait = false;
    constexpr bool observe_ple_timeline = false;
#endif
    size_t ple_wait_calls = 0;
    double ple_wait_ms = 0.0;
    const double ple_start_ms = observe_ple_wait ? stats_.ms_ple : 0.0;
    const auto& prefill_ple_weights = prefill_ple.w;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("STRATA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (prefill_ple_weights.key_bf16 != nullptr || prefill_ple_weights.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &prefill_ple, tokens, n, prev0](int64_t c0, int buf, std::string& e) {
        return m.gather_ple_chunk(*prefill_ple.table, prefill_ple.consts, tokens, n, c0, buf, prev0, e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
    const bool use_ple_record_window = first_ple && first_ple->record_window;
    if (use_ple_record_window && !ple_on) {
        err = "prefill PLE: record window has no layer-1 consumer";
        return false;
    }
#else
    constexpr bool use_ple_record_window = false;
#endif

#if defined(STRATA_ENABLE_SYCL)
    int64_t window_first = -1, window_end = -1, window_next = -1;
#endif
    for (int64_t c0 = 0; c0 < n; c0 += m.T) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        if (std::getenv("STRATA_TRACE")) { std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = std::min(m.T, n - c0), p0 = pos0 + c0;
        bool window_piece = false;
#if defined(STRATA_ENABLE_SYCL)
        detail::LayerMajorSpan attention_bank_span{};
        uint16_t* attention_bank = nullptr;
        const uint16_t* attention_residual = m.R16;
        bool direct_attention_bank = false;
        bool attention_bank_written = false;
        if (m.moe_window) {
            if (window_first >= 0) {
                if (c0 != window_next || c0 >= window_end) { err = "prefill MoE window: piece order"; return false; }
                window_piece = true;
            } else if (c0 + m.T < n) {
                const auto first = m.layer_major_residual.span(c0, T);
                const auto second = m.layer_major_residual.span(c0 + m.T, std::min(m.T, n - c0 - m.T));
                window_piece = first.device && second.device;
                if (window_piece) window_end = std::min({n, m.layer_major_residual.gpu_rows,
                                                         c0 + m.moe_window->maximum_rows});
            }
            if (window_piece) {
                if (!m.native16_active || LE != LB + 1 || !m.moe_window->bank) {
                    err = "prefill MoE window: invalid topology"; return false;
                }
                attention_bank_span = m.layer_major_residual.span(c0, T);
                const auto& span = attention_bank_span;
                if (!span.device || span.offset_bytes > m.moe_window->bank_bytes ||
                    span.bytes > m.moe_window->bank_bytes - span.offset_bytes) {
                    err = "prefill MoE window: attention bank span"; return false;
                }
                attention_bank = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(m.moe_window->bank) + span.offset_bytes);
                direct_attention_bank = m.moe_window->direct_attention_bank && !m.layer26_phase_audit &&
                    !m.layer_major_audit && m.layer_major_residual.dtype == detail::LayerMajorResidualDtype::bf16;
            }
        }
#endif
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
        if (!m.layer_major_active || LE == g.n_layers) ++stats_.chunks;
        ro.chunk(T);
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        const bool residual_input = m.layer_major_active
            ? m.layer_major_host_input != nullptr || m.layer_major_gpu_input != nullptr
            : hand_in_ != nullptr;
        if (residual_input) {
            if (m.layer_major_active) {
                const auto profile_input_start = m.layer_major_profile ? detail::LayerMajorCoarseProfile::Clock::now()
                    : detail::LayerMajorCoarseProfile::Clock::time_point{};
                const auto span = m.layer_major_residual.span(c0, T);
                auto copied_input_bytes = span.bytes;
                if (m.layer_major_profile) {
                    m.layer_major_profile->begin(detail::LayerMajorCoarseProfile::input, m.cs, span.device);
                }
                const auto* base = static_cast<const uint8_t*>(span.device
                    ? m.layer_major_gpu_input : m.layer_major_host_input);
                if (!base) { err = "prefill layer-major: missing residual input store"; return false; }
#if defined(STRATA_ENABLE_SYCL)
                sycl_backend::cpu_wait_profile::Host input_cpu_profile(span.device
                    ? sycl_backend::cpu_wait_profile::residual_input_device
                    : sycl_backend::cpu_wait_profile::residual_input_host);
                if (m.native16_active) {
                    if (m.layer_major_residual.dtype != detail::LayerMajorResidualDtype::bf16) {
                        err = "prefill native16: expected BF16 residual input"; return false;
                    }
                    // PLE restores, modifies and repacks its input in scratch at layer 1.
                    // Other eligible attention halves read the previous layer's bank on m.cs.
                    const bool bank_input = window_piece && span.device && LB > 0 && !(LB == 1 && ple_on) &&
                        !m.layer_major_audit && !m.layer26_phase_audit && m.copy == m.cs &&
                        m.layer_major_gpu_input == m.moe_window->bank;
                    if (bank_input && m.moe_window->read_attention_bank) {
                        auto& queue = sycl_backend::queue_for(m.cs);
                        if (!queue.is_in_order() ||
                            static_cast<const void*>(base + span.offset_bytes) != attention_bank) {
                            err = "prefill attention input: bank owner or queue differs"; return false;
                        }
                        sycl_backend::validate_device_span(attention_bank, size_t(span.bytes), queue);
                        sycl_backend::validate_spans({{m.R16, size_t(span.bytes)}},
                                                     {{attention_bank, size_t(span.bytes)}}, alignof(uint16_t));
                        attention_residual = attention_bank;
                        copied_input_bytes = 0;
                        ++m.moe_window->attention_borrowed_pieces;
                        m.moe_window->attention_borrowed_bytes += span.bytes;
                    } else if (cudaMemcpyAsync(m.R16, base + size_t(span.offset_bytes), size_t(span.bytes),
                               span.device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                        err = "prefill native16: BF16 residual input copy failed"; return false;
                    }
                    if (bank_input) {
                        ++m.moe_window->attention_input_pieces;
                        m.moe_window->attention_input_copy_bytes += copied_input_bytes;
                    }
                } else if (m.layer_major_residual.dtype == detail::LayerMajorResidualDtype::fp16) {
                    const uint16_t* packed = reinterpret_cast<const uint16_t*>(base + size_t(span.offset_bytes));
                    if (!span.device) {
                        if (!m.layer_major_fp16_stage || span.bytes > m.layer_major_residual.staging_bytes ||
                            cudaMemcpyAsync(m.layer_major_fp16_stage, packed, size_t(span.bytes),
                                            cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                            err = "prefill layer-major: FP16 residual staging upload failed"; return false;
                        }
                        packed = m.layer_major_fp16_stage;
                    }
                    // Same in-order queue as H2D and the unchanged FP32 model.
                    // Exactly one restoration, with no intermediate F32 store.
                    from_f16(packed, m.R, int64_t(span.bytes / 2), m.cs);
                } else
#endif
                if (cudaMemcpyAsync(m.R, base + size_t(span.offset_bytes), size_t(span.bytes),
                    span.device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill layer-major: residual input copy failed"; return false;
                }
#if defined(STRATA_ENABLE_SYCL)
                input_cpu_profile.finish();
#endif
                if (m.layer_major_profile) {
                    m.layer_major_profile->rows[LB].input_bytes[int(span.device)] += copied_input_bytes;
                    m.layer_major_profile->end(detail::LayerMajorCoarseProfile::input, m.cs);
                    m.layer_major_profile->add(span.device ? detail::LayerMajorCoarseProfile::input_submit_device : detail::LayerMajorCoarseProfile::input_submit_host, profile_input_start);
                }
                if (m.layer_major_audit && !m.layer_major_audit->input(LB, c0, T, m.R, span.device,
                                                                      m.layer_major_audit_copy)) {
                    err = "prefill boundary audit: input copy/drain failed"; return false;
                }
            } else if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4,
                                      cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = !residual_input && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (cudaMemcpyAsync(m.tok_dev, m.tok_host.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice,
                                m.cs) != cudaSuccess) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; !residual_input && !batched && t < T; ++t) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                if (cudaMemcpyAsync(m.emb + t * N, row, (size_t) N * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
            } else if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) {
                return false;
            }
        }
        if (!residual_input) {
#if defined(STRATA_ENABLE_SYCL)
            if (m.native16_active) native16::broadcast(m.emb, m.R16, T, m.cs);
            else
#endif
                gr_broadcast(m.emb, m.R, T, m.cs);
        }
        // Each later chunk's gather starts during the preceding chunk. The
        // first gather can arrive here already issued by layer-major prefill.
        const bool first_already_issued = c0 == 0 && first_ple && first_ple->result.valid();
        if (ple_on && !use_ple_record_window && !first_already_issued && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
            if (use_ple_record_window) {
                const auto offset = c0 - first_ple->record_window_start;
                if (!first_ple->record_window || offset < 0 || offset % m.T != 0) {
                    err = "prefill PLE: record window consumption order differs";
                    return false;
                }
                double worker_expand_ms = 0.0;
                if (!first_ple->record_window->wait_for_upload(offset / m.T, T, should_stop,
                        observe_ple_wait ? &worker_expand_ms : nullptr, err))
                    return false;
                if (observe_ple_wait) {
                    const auto wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp).count();
                    std::fprintf(stderr, "strata prefill PLE record consumer: offset=%lld tokens=%lld "
                                         "host_slot=%d wait_ms=%.3f worker_expand_ms=%.3f\n",
                                 static_cast<long long>(c0), static_cast<long long>(T),
                                 ple_buf, wait_ms, worker_expand_ms);
                }
            } else
#endif
            if (!(first_already_issued ? first_ple->result.get() : ple_next.get())) {
                err = first_already_issued ? first_ple->error : ple_next_err;
                return false;
            }
            if (observe_ple_wait) {
                const auto completed = Clock::now();
                ple_wait_ms += std::chrono::duration<double, std::milli>(completed - tp).count();
                ++ple_wait_calls;
                if (observe_ple_timeline && !use_ple_record_window && T >= 4096) {
                    auto ns = [](Clock::time_point time) {
                        return static_cast<long long>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count());
                    };
                    std::fprintf(stderr, "strata prefill PLE join timeline: offset=%lld tokens=%lld "
                                         "begin_ns=%lld end_ns=%lld\n",
                                 static_cast<long long>(c0), static_cast<long long>(T), ns(tp), ns(completed));
                }
            }
            if (first_already_issued)
                std::fprintf(stderr, "strata prefill PLE early read: rows=%lld issue_layer=0 consume_layer=1\n",
                             static_cast<long long>(T));
            if (cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
#if defined(__linux__) && defined(STRATA_ENABLE_SYCL)
            if (use_ple_record_window) {
                const auto next = c0 + m.T;
                if (next >= n) {
                    first_ple->record_window.reset();
                } else {
                    const int next_buf = ple_buf ^ 1;
                    if (cudaEventSynchronize(m.ple_copied[next_buf]) != cudaSuccess) {
                        err = "prefill PLE: previous host buffer upload did not retire";
                        return false;
                    }
                    const auto next_chunk = (next - first_ple->record_window_start) / m.T;
                    if (next_chunk == first_ple->record_window_chunks) {
                        first_ple->start_prefill_record_window(m, *prefill_ple.table, prefill_ple.consts,
                                                             tokens, n, next, next_buf, prev0);
                    } else if (!first_ple->record_window->allow_next_chunk(next_chunk, err)) {
                        return false;
                    }
                }
            } else
#endif
            if (c0 + m.T < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + m.T, b = ple_buf ^ 1] {
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        cudaMemcpyAsync(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount * 4,
                        cudaMemcpyHostToDevice, m.cs);

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = !m.layer_major_active && m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0);
                cudaMemcpyAsync(P.pstage[sl], en.blob, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(en.l),
                                cudaMemcpyHostToDevice, P.s_cp);
                cudaEventRecord(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](int64_t l, int32_t e_stop, cudaStream_t ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[(size_t) l + 1] && P.pseq[P.pk].e < e_stop) {
                cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign((size_t) g.n_layers + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
            }
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (copy_events && m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (ro.on) ro.payload.add(bytes, en.job < 0, m.stage_live[sl]);
                if (en.job < 0) {
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                if (copy_events) cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        const bool observe_issuer_payload = ro.on;
        RoutedBlobPayload issuer_payload;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        if (m.layer_major_census && threaded_issue) m.layer_major_census->reject("threaded_issuer_unsupported");
        size_t skipped_stream_entries = 0, skipped_after_group = 0;
        if (std::getenv("STRATA_TRACE")) {
            std::fprintf(stderr, "strata trace: prefill issuer threaded=%d stream_all=%d ring=%d "
                                 "chunk=%lld entries=%zu\n", threaded_issue, stream_all, m.ring,
                         (long long) T, seq.size());
            std::fflush(stderr);
        }
        if (threaded_issue) {
            issuer = std::thread([&] {
                const core::OnDevice od(m.device);
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (copy_events && m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                    if (observe_issuer_payload) issuer_payload.add(bytes, en.job < 0, m.stage_live[sl]);
                    if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    if (copy_events) cudaEventRecord(m.copied[sl], m.copy);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        if (ps_on) {
            int pd = 0;
            cudaGetDevice(&pd);
            cudaSetDevice(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            cudaSetDevice(pd);
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l, m.native_dense_overlay);
            if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
#if defined(STRATA_ENABLE_SYCL)
            // A single explicit bridge for the existing PLE block at layer 1.
            // HC and interlayer stores never unpack the BF16 residual.
            if (m.native16_active && l == 1 && ple_on)
                native16::restore(m.R16, m.R, T * D, m.cs);
#endif
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = prefill_ple_weights;
                constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2() ? 4 : 2) + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    uint16_t* e16_lo = bf16x2() ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, prefill_ple_weights, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            }
#if defined(STRATA_ENABLE_SYCL)
            if (m.native16_active && l == 1 && ple_on)
                native16::pack(m.R, m.R16, T * D, m.cs);
#endif
            // Window pieces run the SAME causal attention/PLE body below. The
            // shared FFN helper reads both completed bank pieces afterwards.
            for (int half = 0; half < (window_piece ? 1 : 2); ++half) {
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                pt.mark(kPfHc, cs);
#if defined(STRATA_ENABLE_SYCL)
                if (m.native16_active) {
                    native16::norm(attention_residual, static_cast<const float*>(wn->data), EPS, m.grs, m.xn16, T, m.cs);
                    if (!bf16_proj16(m.gemm, wd, m.xn16, m.lo_b16, T, sd, err)) return false;
                    native16::silu(m.lo_b16, m.lo16, T, m.cs);
                    if (!bf16_proj16(m.gemm, wu, m.lo16, m.gated_b16, T, su, err) ||
                        !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;
                    native16::mix(attention_residual, m.grs, static_cast<const float*>(wn->data), m.gated_b16,
                                   m.mixed_bf, m.mixed_h, T, m.cs);
                } else {
#endif
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo);
                normed = false;
                if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo)) return false;
                if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo)) return false;
                if (gr_unfused()) gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                else gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                              m.mixed_bf_lo);
#if defined(STRATA_ENABLE_SYCL)
                }
#endif

                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    if (m.layer26_phase_audit && !m.layer26_phase_audit->capture(
                            detail::Layer26PhaseAudit::gdn_input, l, c0, T, m.mixed_h, m.layer_major_audit_copy)) {
                        err = "prefill phase audit: GDN input copy/drain failed"; return false;
                    }
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    if (m.layer_major_profile) m.layer_major_profile->begin(detail::LayerMajorCoarseProfile::gdn, m.cs);
                    auto* gp = m.layer_major_profile && m.layer_major_profile->gdn_detail ? m.layer_major_profile : nullptr;
                    using GdnProfile = detail::LayerMajorCoarseProfile;
                    if (gp) gp->begin(GdnProfile::gdn_projections, m.cs);
                    pt.mark(kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
#if defined(STRATA_ENABLE_SYCL)
                    if(m.layer_major_active && m.native16_active && gdn_fp16_storage_requested()) {
                        auto& b=m.gdn_half;
                        if(!native_proj_vendor16(m.gemm,wqkv,m.mixed_h,b.qkv,T,v.name("attn_qkv.weight"),err) ||
                           !native_proj_vendor16(m.gemm,wg,m.mixed_h,b.z,T,v.name("attn_gate.weight"),err))return false;
                        if(!bf16_proj(m.gemm,wa,m.mixed_bf,b.ab,T,v.name("ssm_alpha.weight"),err,2*HV,m.mixed_bf_lo) ||
                           !bf16_proj(m.gemm,wb,m.mixed_bf,b.ab+HV,T,v.name("ssm_beta.weight"),err,2*HV,m.mixed_bf_lo))return false;
                        if (gp) { gp->end(GdnProfile::gdn_projections, m.cs); gp->begin(GdnProfile::gdn_conv_gates, m.cs); }
                        pt.mark(kPfGdnConv,m.cs);
                        gdn_gates(b.ab,static_cast<const float*>(wdt->data),static_cast<const float*>(wsa->data),
                                  b.gate,b.beta,T,m.cs);
                        gdn_conv_f16(conv,b.qkv,static_cast<const float*>(wc->data),b.h,T,EPS,m.cs);
                        if (gp) { gp->end(GdnProfile::gdn_conv_gates, m.cs); gp->begin(GdnProfile::gdn_recurrence, m.cs); }
                        pt.mark(kPfGdnRec,m.cs);
                        gdn_recurrence_barriers3_f16(state,b.h,b.gate,b.beta,b.z,
                            static_cast<const float*>(wnm->data),EPS,b.raw,b.output,T,m.cs);
                        if (gp) { gp->end(GdnProfile::gdn_recurrence, m.cs); gp->begin(GdnProfile::gdn_output, m.cs); }
                        pt.mark(kPfGdnOut,m.cs);
                        if(!native_proj16(m.gemm,wo,b.output,m.bo_b16,T,v.name("ssm_out.weight"),err))return false;
                    } else if(m.layer_major_active && m.native16_active && strata::gdn_chunk64::requested()) {
                        auto& b=m.gdn_chunk;
                        strata::gdn_chunk64::validate_run(state,b.normalized,b.gate,b.beta,b.z,
                            static_cast<const float*>(wnm->data),EPS,b.output,int(T),b.workspace,m.cs);
                        if(!native_proj16(m.gemm,wqkv,m.mixed_h,b.qkv,T,v.name("attn_qkv.weight"),err) ||
                           !native_proj16(m.gemm,wg,m.mixed_h,b.z,T,v.name("attn_gate.weight"),err))return false;
                        if(!bf16_proj(m.gemm,wa,m.mixed_bf,b.ab,T,v.name("ssm_alpha.weight"),err,2*HV) ||
                           !bf16_proj(m.gemm,wb,m.mixed_bf,b.ab+HV,T,v.name("ssm_beta.weight"),err,2*HV))return false;
                        if (gp) { gp->end(GdnProfile::gdn_projections, m.cs); gp->begin(GdnProfile::gdn_conv_gates, m.cs); }
                        pt.mark(kPfGdnConv,cs);
                        gdn_gates(b.ab,static_cast<const float*>(wdt->data),static_cast<const float*>(wsa->data),
                                  b.gate,b.beta,T,m.cs);
                        strata::gdn_chunk64::conv_bf16(conv,b.qkv,static_cast<const float*>(wc->data),
                                                      b.normalized,int(T),EPS,m.cs);
                        if (gp) { gp->end(GdnProfile::gdn_conv_gates, m.cs); gp->begin(GdnProfile::gdn_recurrence, m.cs); }
                        pt.mark(kPfGdnRec,cs);
                        strata::gdn_chunk64::run(state,b.normalized,b.gate,b.beta,b.z,
                            static_cast<const float*>(wnm->data),EPS,b.output,int(T),b.workspace,m.cs);
                        if (gp) { gp->end(GdnProfile::gdn_recurrence, m.cs); gp->begin(GdnProfile::gdn_output, m.cs); }
                        pt.mark(kPfGdnOut,cs);
                        if(!native_proj16(m.gemm,wo,b.output,m.bo_b16,T,v.name("ssm_out.weight"),err))return false;
                    } else {
#endif
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (gp) { gp->end(GdnProfile::gdn_projections, m.cs); gp->begin(GdnProfile::gdn_conv_gates, m.cs); }
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    if (gp) { gp->end(GdnProfile::gdn_conv_gates, m.cs); gp->begin(GdnProfile::gdn_recurrence, m.cs); }
                    pt.mark(kPfGdnRec, cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (m.layer_major_active && gdn_column_partitions()) {
                        if (gdn_three_barriers())
                            gdn_recurrence_barriers3(state, m.hbuf, m.gate, m.beta, m.z,
                                static_cast<const float*>(wnm->data), EPS, m.y, m.y_h, T, m.cs);
                        else
                            gdn_recurrence_partitioned(state, m.hbuf, m.gate, m.beta, m.z,
                                static_cast<const float*>(wnm->data), EPS, m.y, m.y_h, T,
                                gdn_column_partitions(), m.cs);
                    } else
#endif
                        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs);
                    if (gp) { gp->end(GdnProfile::gdn_recurrence, m.cs); gp->begin(GdnProfile::gdn_output, m.cs); }
                    pt.mark(kPfGdnOut, cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (m.native16_active) {
                        if (!native_proj16(m.gemm, wo, m.y_h, m.bo_b16, T, v.name("ssm_out.weight"), err)) return false;
                    } else
#endif
                        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
#if defined(STRATA_ENABLE_SYCL)
                    }
#endif
                    if (gp) gp->end(GdnProfile::gdn_output, m.cs);
                    if (m.layer_major_profile) m.layer_major_profile->end(detail::LayerMajorCoarseProfile::gdn, m.cs);
                    if (m.layer26_phase_audit && !m.layer26_phase_audit->capture(
                            detail::Layer26PhaseAudit::gdn_out, l, c0, T, m.bo, m.layer_major_audit_copy)) {
                        err = "prefill phase audit: GDN output copy/drain failed"; return false;
                    }
                    ++gdn_index;
                } else if (half == 0) {
                    // ======================= QSA =======================
                    if (m.layer_major_profile) m.layer_major_profile->begin(detail::LayerMajorCoarseProfile::qsa, m.cs);
                    // Seven bounded sections for this whole layer/chunk, never
                    // marks per selected batch/query. Host spans may include
                    // synchronous helper work; they are not CPU service time.
                    using QsaProfile = detail::LayerMajorQsaProfile;
                    auto* qp = m.layer_major_qsa_profile;
                    if (qp) qp->begin(QsaProfile::projections, m.cs);
                    const core::QsaState& st = ss.qsa_states[qsa_index];
#if defined(STRATA_ENABLE_SYCL)
                    const bool typed_qsa = m.native16_active && native16::qsa::requested();
#endif
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (typed_qsa) {
                        if (!native_proj16(m.gemm, wk, m.mixed_h, m.qsa_Kraw16, T, v.name("attn_k.weight"), err) ||
                            !native_proj16(m.gemm, wv, m.mixed_h, m.qsa_V16, T, v.name("attn_v.weight"), err) ||
                            !native_proj16(m.gemm, wq, m.mixed_h, m.qsa_Qfull16, T, v.name("attn_q.weight"), err)) return false;
                    } else {
#endif
                    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
#if defined(STRATA_ENABLE_SYCL)
                    }
#endif
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
#if defined(STRATA_ENABLE_SYCL)
                    if (typed_qsa) {
                        native16::qsa::norm_rope_split(m.qsa_Kraw16, static_cast<const float*>(wkn->data),
                            m.qsa_Krope16, T, 2, 256, 512, 512, p0, st.max_cells,
                            st.cos_tab, st.sin_tab, EPS, m.cs);
                    } else {
#endif
                    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), m.cs);
#if defined(STRATA_ENABLE_SYCL)
                    }
#endif
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    if (qp) qp->end(QsaProfile::projections, m.cs);
                    if (qp) qp->begin(QsaProfile::kv_stage, m.cs);
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        const int64_t pages = (p0 + s.page_size - 1) / s.page_size;
                        int64_t reused_pages = 0;
#if defined(STRATA_ENABLE_SYCL)
                        if (keep_kv_stage && typed_qsa && p0 == kv_stage_end &&
                            (prefill_kv_reuse == PrefillKvReuse::partial_page || p0 % s.page_size == 0))
                            reused_pages = p0 / s.page_size;
                        if (report_kv_stage) {
                            kv_reused_pages += reused_pages;
                            kv_reloaded_pages += pages - reused_pages;
                        }
                        if (reused_pages > 0 && reused_pages < pages) {
                            // Refresh the boundary page from the host mirror. Every block in
                            // [reused_pages, pages) maps to itself in a ring of size pages.
                            strata::kernels::kv_ring_restore(pools_of(m.stage, m.ident_table), st.host,
                                core::qsa_kv_format(st), reused_pages, pages, pages, s, m.cs);
                        }
#endif
                        if (reused_pages == 0)
                            strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), pages, s, m.cs);
                        pt.mark(kPfQsa, cs);
                    }
                    if (qp) qp->end(QsaProfile::kv_stage, m.cs);
                    if (qp) qp->begin(QsaProfile::kv_append_query, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (typed_qsa) {
                        const native16::qsa::Q8WritePools resident{
                            st.k_q,st.v_q,st.k_scale,st.v_scale,st.page_table};
                        if (staged) {
                            native16::qsa::append_q8_streamed(m.qsa_Krope16,m.qsa_V16,T,512,p0,
                                resident,{st.host.k_q,st.host.v_q,st.host.k_scale,st.host.v_scale},
                                {m.stage.k_q,m.stage.v_q,m.stage.k_scale,m.stage.v_scale},
                                s,{st.n_pages,st.n_slots},m.cs);
                            if (keep_kv_stage) kv_stage_end = p0 + T;
                        } else
                            native16::qsa::append_q8(m.qsa_Krope16,m.qsa_V16,T,512,p0,
                                resident,s,{st.n_pages,st.n_slots},m.cs);
                    } else {
#endif
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                                  staged ? &m.stage : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      nullptr, staged ? &m.stage : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          &st.host, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      &st.host, staged ? &m.stage : nullptr);
                    }
#if defined(STRATA_ENABLE_SYCL)
                    }
                    if (typed_qsa) {
                        native16::qsa::norm_rope_split(m.qsa_Qfull16, static_cast<const float*>(wqn->data),
                            m.qsa_q16, T, 24, 512, 12288, 6144, p0, st.max_cells,
                            st.cos_tab, st.sin_tab, EPS, m.cs);
                    } else {
#endif
                    split_q(m.Qf, m.q, T, m.cs);
                    rms_rows(m.q, (const float*) wqn->data, T * 24, 256, 256, EPS, m.cs);
                    rope(m.q, T, 24, 256, 6144, p0, strata::kernels::rope_scaling(), m.cs);
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * 24, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                    }
#endif
                    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                    rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    if (qp) qp->end(QsaProfile::kv_append_query, m.cs);
                    if (qp) qp->begin(QsaProfile::indexer_append, m.cs);
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    if (qp) qp->end(QsaProfile::indexer_append, m.cs);
                    if (qp) qp->begin(QsaProfile::selection, m.cs);
                    pt.mark(kPfQsaSel, cs);
                    static const bool selection_overlap = std::getenv("STRATA_SEL_OVERLAP") != nullptr;
                    static const bool selection_fp16_check = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr;
                    static const char* const selection_dump = std::getenv("STRATA_QSA_DUMP");
#if defined(STRATA_ENABLE_SYCL)
                    // Select the representation before the first slice overwrites the score buffer.
                    const bool grouped_ids = use_qsa_grouped_ids && typed_qsa && m.layer_major_active &&
                        staged && same_queue && m.copy == m.cs && !selection_overlap &&
                        !selection_fp16_check && !selection_dump &&
                        native16::qsa::attention_math() == native16::qsa::AttentionMath::bf16_prefix_ordered_exp &&
                        !strata::kernels::qsa_prefill_topk_early_enabled() &&
                        strata::kernels::prefill_qsa_grouped_selection_supported(m.cap, s);
#endif
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise); STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
#if defined(STRATA_ENABLE_SYCL)
                        if (m.layer_major_active && m.score_gemm.status)
                            qsa_score_gemm::scores(m.gemm, st.idx_pooled, st.idx_dead,
                                m.q_idx + t0 * 512, steps0, nb, m.max_blocks, s,
                                m.sel_scores, m.score_gemm, m.cs, active);
                        else
#endif
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active)) {
#if defined(STRATA_ENABLE_SYCL)
                            if (m.layer_major_active && !old_sel)
                                strata::kernels::qsa_block_scores_prefill(st.idx_pooled, st.idx_dead,
                                                              m.q_idx + t0 * 512, steps0, nb, m.max_blocks, s,
                                                              m.sel_scores, m.cs, active);
                            else
#endif
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        }
#if defined(STRATA_ENABLE_SYCL)
                        if (grouped_ids) {
                            const auto stride = strata::kernels::qsa_prefill_groups::row_words(uint32_t(m.cap));
                            strata::kernels::prefill_qsa_select_grouped_ids(m.sel_scores, steps0, nb,
                                m.max_blocks, m.cap, s, m.sel_ids + t0 * stride, m.cs, active);
                        } else if (m.layer_major_active) {
                            const auto topk = strata::kernels::qsa_prefill_topk_early_enabled()
                                ? strata::kernels::qsa_block_topk_prefill_early
                                : strata::kernels::qsa_block_topk_prefill;
                            topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                 m.sel_ids + t0 * m.cap, m.cs, active);
                        }
                        else
#endif
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (selection_overlap && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (selection_fp16_check) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                            if (m.layer_major_active) {
                                const auto topk = strata::kernels::qsa_prefill_topk_early_enabled()
                                    ? strata::kernels::qsa_block_topk_prefill_early
                                    : strata::kernels::qsa_block_topk_prefill;
                                topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                     ids16 + t0 * m.cap, m.cs, -1);
                            }
                            else
#endif
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question)
                    if (selection_dump) {
                        static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                        if (p0 + T > pos0 + n - last) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(selection_dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    if (qp) qp->end(QsaProfile::selection, m.cs);
                    if (qp) qp->begin(QsaProfile::attention, m.cs);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    bool matrix_used = false;
#if defined(STRATA_ENABLE_SYCL)
                    if (typed_qsa) {
                        const auto arithmetic = native16::qsa::attention_math();
                        const strata::kernels::QsaPromptBf16Bounds typed_bounds{
                            st.n_pages,staged ? st.n_pages : st.n_slots};
                        if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_cached_subgroup)
                            matrix_used = strata::kernels::qsa_bf16_prefix_cached_subgroup_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_subgroup)
                            matrix_used = strata::kernels::qsa_bf16_prefix_subgroup_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_tilepack)
                            matrix_used = strata::kernels::qsa_bf16_prefix_tilepack_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_ordered_exp) {
                            const bool retain_suffix = keep_packed_kv && staged;
                            const int64_t retained = retain_suffix && p0 == packed_kv_end ? p0 / s.page_size : 0;
                            if (grouped_ids) {
                                matrix_used = strata::kernels::prefill_qsa_attend_grouped_ids(
                                    m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                    typed_bounds, p0 + T, m.qsa_prefix, retained, m.cs);
                            } else if (retain_suffix) {
                                matrix_used = strata::kernels::prefill_qsa_bf16_ordered_exp_suffix(
                                    m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                    typed_bounds, p0 + T, m.qsa_prefix, retained, m.cs);
                            } else {
                                matrix_used = strata::kernels::qsa_bf16_prefix_ordered_exp_batch(
                                    m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                    typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                            }
                            if (retain_suffix) packed_kv_end = matrix_used ? p0 + T : -1;
                            if (matrix_used && staged && report_packed_kv) {
                                packed_pages_reused += retained;
                                packed_pages_written += (p0 + T + s.page_size - 1) / s.page_size - retained;
                            }
                        }
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_kvvec4)
                            matrix_used = strata::kernels::qsa_bf16_prefix_kvvec4_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_kvec4)
                            matrix_used = strata::kernels::qsa_bf16_prefix_kvec4_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_qcache)
                            matrix_used = strata::kernels::qsa_bf16_prefix_qcache_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix_optimized)
                            matrix_used = strata::kernels::qsa_bf16_prefix_optimized_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16_prefix)
                            matrix_used = strata::kernels::qsa_bf16_prefix_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, p0 + T, m.qsa_prefix, m.cs);
                        else if (arithmetic == native16::qsa::AttentionMath::bf16)
                            matrix_used = strata::kernels::qsa_bf16_attention_late_flags_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, m.cs);
                        else
                            matrix_used = strata::kernels::qsa_prompt_attn_bf16_batch(
                                m.qsa_q16, pools, m.sel_ids, m.steps_dev, m.cap, s, m.qsa_attn16, T,
                                typed_bounds, m.cs);
                        if (!matrix_used) {
                            err = "prefill QSA16: unsupported typed attention; no fallback submitted"; return false;
                        }
                        if (report_qsa_ids) {
                            if (grouped_ids) ++qsa_grouped_chunks;
                            else ++qsa_explicit_chunks;
                        }
                    } else
#endif
                        matrix_used = !old_attn && strata::kernels::qsa_prompt_attn_batch(
                            m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T, m.cs);
                    if (qp) qp->dispatch(matrix_used, staged, T, m.cap);
                    if (observe_attn_dispatch) {
                        if (matrix_used) { ++matrix_chunks; matrix_queries += (uint64_t) T; }
                        else { ++fallback_chunks; fallback_queries += (uint64_t) T; }
                    }
                    if (!matrix_used)
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            if (observe_attn_dispatch) ++fallback_batches;
#if defined(STRATA_ENABLE_SYCL)
                            if (prefill_fallback_attn_layout() == 1)
                                strata::kernels::qsa_decode_attn_batch_layout(
                                    m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                    m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                    s, m.attn_scratch, m.attn + t0 * ZV, nb, 1, m.cs);
                            else
#endif
                                strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                       m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                       s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * 24, m.cs);
                    pt.mark(kPfQsa, cs);
                    if (qp) qp->end(QsaProfile::attention, m.cs);
                    if (qp) qp->begin(QsaProfile::output_projection, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (typed_qsa)
                        native16::qsa::gate(m.qsa_attn16, m.qsa_Qfull16, m.attn_h,
                            T, 6144, 12288, 6144, m.cs);
                    else
#endif
                    gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                    if (m.native16_active) {
                        if (!native_proj16(m.gemm, wo, m.attn_h, m.bo_b16, T, v.name("attn_output.weight"), err)) return false;
                    } else
#endif
                        if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
                    if (qp) qp->end(QsaProfile::output_projection, m.cs);
                    ++qsa_index;
                    if (m.layer_major_profile) m.layer_major_profile->end(detail::LayerMajorCoarseProfile::qsa, m.cs);
                } else {
                    if (m.layer26_phase_audit) {
                        auto* a = m.layer26_phase_audit;
                        using A = detail::Layer26PhaseAudit;
                        if (!a->capture(A::ffn_input_h, l, c0, T, m.mixed_h, m.layer_major_audit_copy) ||
                            !a->capture(A::ffn_input_bf, l, c0, T, m.mixed_bf, m.layer_major_audit_copy) ||
                            (m.mixed_bf_lo && !a->capture(A::ffn_input_low, l, c0, T, m.mixed_bf_lo, m.layer_major_audit_copy))) {
                            err = "prefill phase audit: FFN mixed input copy/drain failed"; return false;
                        }
                    }
                    // ======================= MoE =======================
                    if (m.layer_major_profile) m.layer_major_profile->begin(detail::LayerMajorCoarseProfile::moe, m.cs);
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    if (m.layer26_phase_audit) {
                        auto* a = m.layer26_phase_audit;
                        using A = detail::Layer26PhaseAudit;
                        if (!a->capture(A::router_logits, l, c0, T, m.logits, m.layer_major_audit_copy) ||
                            !a->capture(A::router_ids, l, c0, T, m.ids, m.layer_major_audit_copy) ||
                            !a->capture(A::router_weights, l, c0, T, m.w, m.layer_major_audit_copy)) {
                            err = "prefill phase audit: router copy/drain failed"; return false;
                        }
                    }
                    // the shared expert and its scalar gate
#if defined(STRATA_ENABLE_SYCL)
                    if (m.native16_active) {
                        if (!native_proj16(m.gemm, wsg, m.mixed_h, m.sgate_b16, T, v.name("ffn_gate_shexp.weight"), err) ||
                            !native_proj16(m.gemm, wsu, m.mixed_h, m.sup_b16, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        native16::swiglu_pair(m.sgate_b16, m.sup_b16, m.sh_h, T, m.cs);
                        if (!native_proj16(m.gemm, wsd, m.sh_h, m.shared_b16, T, v.name("ffn_down_shexp.weight"), err)) return false;
                    } else {
#endif
                    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
#if defined(STRATA_ENABLE_SYCL)
                    }
#endif
                    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                    if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() sized the ring and the buffers for it
                    const bool no_peer = !core::peer_portable();
                    const bool fused_nat = use_mmq && stream_all && no_peer && lay.native && fused::native_supported(mmq_gt, mmq_dt);
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    if (fused_l) {
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts of which at most a
                        // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
                        // the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    b.blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    b.blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                if (copy_events) cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fused_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                      m.Dm, m.cs);
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            for (size_t kk = k0; kk < k; ++kk) {
                                if (copy_events) cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
#if defined(STRATA_ENABLE_SYCL)
                        // Includes retirement of all earlier queue work, not just
                        // ID movement. Report the wait overlap separately.
                        sycl_backend::cpu_wait_profile::Host route_cpu_profile(sycl_backend::cpu_wait_profile::route_exchange);
#endif
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
#if defined(STRATA_ENABLE_SYCL)
                        route_cpu_profile.finish();
#endif
                        pt.fold();
#if defined(STRATA_ENABLE_SYCL)
                        // A larger prompt chunk need not delay STOP until its last layer.
                        // Here all prior work on the single queue is complete and the
                        // routed stager has not started; borrowed slots can be refilled.
                        if (!stream_all && !m.pp && !next_ && m.copy == m.cs && should_stop && should_stop()) {
                            err = "cancelled"; return false;
                        }
#endif
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
                        }
#if defined(STRATA_ENABLE_SYCL)
                        sycl_backend::cpu_wait_profile::Host host_group_profile(sycl_backend::cpu_wait_profile::host_group);
#endif
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            if (m.compact_moe_fp16 && m.cnt[(size_t) e] >= T) {
                                err = "prefill: compact FP16 expert rows exceed chunk bound"; return false;
                            }
                            ++m.cnt[(size_t) e];
                        }
                        ro.counts(l, T, m.cnt);
                        if (m.layer_major_census) m.layer_major_census->counts(l, T, m.cnt.data(), m.cnt.size());
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
                        const bool pre_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                        std::vector<char> on_peer;
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (m.pp && pre_mmq) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (on_peer.empty() || !on_peer[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                        }
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            cudaMemcpyAsync(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                            cudaMemcpyAsync(m.src_dev, m.src_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2))
                                (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        n_order = order.size();
#if defined(STRATA_ENABLE_SYCL)
                        host_group_profile.finish();
#endif
                        if (m.layer26_phase_audit && !m.layer26_phase_audit->capture_grouping(
                                l, c0, T, ids_h, slot_h, src_h, m.cnt, m.off, order)) {
                            err = "prefill phase audit: grouping capture failed"; return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, 1280, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, 640) : 0;
                        pt.mark(kPfGather, cs);
                        if (use_mmq) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`
                            mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                                                cudaMemcpyHostToDevice, m.cs);
                            }
                        } else if (!m.compact_moe_fp16) {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                        }
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        peer_now = use_mmq && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            cudaEventRecord(P.ev_in, m.cs);
                            int prevd = 0;
                            cudaGetDevice(&prevd);
                            cudaSetDevice(P.dev);
                            const cudaStream_t ps = P.s;
                            cudaStreamWaitEvent(ps, P.ev_in, 0);
                            if (P.out_pending) { cudaStreamWaitEvent(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            cudaMemcpyPeerAsync(P.mixed, P.dev, m.mixed, prevd, (size_t) T * N * 4, ps);
                            cudaMemcpyAsync(P.src, src_h + rows_local,   // multi-GPU: the mapped table when on
                                             (size_t) rows_peer * 4, cudaMemcpyHostToDevice, ps);
                            const size_t n = order_peer.size();
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                cudaMemcpyAsync(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, cudaMemcpyHostToDevice, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(l, e, ps);
                                            if (P.pk >= P.pseq_start[(size_t) l + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                cudaSetDevice(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (lay.native)
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        else
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        if (psl >= 0) {   // the slot is free once gathered
                                            cudaEventRecord(P.pused[(size_t) psl], ps);
                                            ++P.pk;
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) continue;
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                    gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = 1280;
                                    P.ctx->run(gu, ps);
                                    mmq::swiglu(P.GU_g, P.H_g, nr, 640, !lay.native, ps);
                                    mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, 640, 640, nr, ps);
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) cudaStreamWaitEvent(ps, P.ev_dm[b], 0);   // its last rows have left
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                    dn.ld_dst = N;
                                    P.ctx->run(dn, ps);
                                    cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                        (size_t) nr * N * 4, P.s_out);
                                    cudaEventRecord(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                cudaMemcpyAsync(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, cudaMemcpyHostToDevice, ps);
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = 1280;
                                    P.ctx->run(gu, ps);
                                    mmq::swiglu(P.GU + r0 * 1280, P.H + r0 * 640, nr, 640, !lay.native, ps);
                                    mmq::quantize(P.H + r0 * 640, nullptr, P.Hq, mmq_dt, 640, 640, nr, ps);
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        cudaEventRecord(P.ev_grp[g2], ps);
                                        cudaStreamWaitEvent(P.s_out, P.ev_grp[g2], 0);
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.out_pipe) {
                                cudaEventRecord(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                cudaMemcpyPeerAsync(m.Dm + (size_t) rows_local * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                cudaEventRecord(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            cudaSetDevice(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            cudaGetDevice(&pd);
                            cudaSetDevice(m.pp->dev);
                            p_release_to(l, (int32_t) m.g->n_expert, m.pp->s);
                            cudaSetDevice(pd);
                        }
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all && !m.layer_major_active) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all || m.layer_major_active ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            if (m.layer_major_active) {
                                err = "prefill layer-major: temporary residency map is incomplete"; return false;
                            }
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % STAGE;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (ro.on) ro.payload.add((size_t) lay.blob_bytes(l), pinned, m.stage_live[sl]);
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (copy_events && m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (copy_events && m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            if (copy_events) cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && use_mmq && lay.native &&
                                                  MMQ_GROUP <= mmq::kGatherGroupMax;
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        auto flush = [&]() {
                            if (gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                if (copy_events) cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
                                pt.mark(kPfDequant, cs);
                            }
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                if (copy_events) cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                            const int32_t e = order[j];
                            pt.mark(kPfDequant, cs);
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                if (group_gather) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    flush();
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                }
                                if (slot >= 0 && !group_gather) {
                                    if (copy_events) cudaEventRecord(m.used[slot], m.cs);
                                    m.used_of[slot] = slot;
                                }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                // the zeroed tail after the group's last expert (see MMQ_TAIL)
                                cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
                                cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.host_bounds = m.bounds_host.data() + j0;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 1280;
                                gu.scratch_weights = true;   // freshly gathered, used once
                                m.mmq_ctx->run(gu, m.cs);
                                mmq::swiglu(m.GU + r0 * 1280, m.H + r0 * 640, nr, 640, !lay.native, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * 640, nullptr, m.Hq, mmq_dt, 640, 640, nr, m.cs);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.host_bounds = m.bounds_host.data() + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.scratch_weights = true;
                                m.mmq_ctx->run(dn, m.cs);
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) {
                                if (copy_events) cudaEventRecord(m.used[slot], m.cs);
                                m.used_of[slot] = slot;
                            }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            if (m.compact_moe_fp16) {
                                if (T <= 0 || T > m.T || ne <= 0 || ne > T || o0 < 0 || o0 > T * K - ne) {
                                    err = "prefill: compact FP16 expert bounds exceed workspace"; return false;
                                }
                                pt.mark(kPfGather, cs);
                                gather_rows16(m.mixed_h, m.src_dev + o0, m.Xs, ne, N, m.cs);
                            }
                            const int64_t scratch_row = m.compact_moe_fp16 ? 0 : o0;
                            pt.mark(kPfGemmGU, cs);
                            ro.gu(ne, slot);
                            if (m.layer_major_census) m.layer_major_census->issue(true, l, ne, e,
                                m.host_res ? m.host_res[size_t(l * NE + e)] : -1, slot);
#if defined(STRATA_ENABLE_SYCL)
                            if (m.native16_active) {
                                m.gemm.f16_out16(m.Xs + scratch_row * N, m.dq_gu[q],
                                    m.GU_b16 + scratch_row * 1280, ne, 1280, N, true);
                                native16::swiglu(m.GU_b16 + scratch_row * 1280, m.Hh + scratch_row * 640, ne, m.cs);
                            } else {
#endif
                            m.gemm.f16(m.Xs + scratch_row * N, m.dq_gu[q], m.GU + scratch_row * 1280, ne, 1280, N);
                            swiglu_interleaved(m.GU + scratch_row * 1280, m.Hh + scratch_row * 640, ne, m.cs);
#if defined(STRATA_ENABLE_SYCL)
                            }
#endif
                            pt.mark(kPfGemmD, cs);
                            ro.down(ne);
                            if (m.layer_major_census) m.layer_major_census->issue(false, l, ne, e,
                                m.host_res ? m.host_res[size_t(l * NE + e)] : -1, slot);
#if defined(STRATA_ENABLE_SYCL)
                            if (m.native16_active)
                                m.gemm.f16_out16(m.Hh + scratch_row * 640, m.dq_d[q], m.Dm_b16 + o0 * N, ne, N, 640, true);
                            else
#endif
                                m.gemm.f16(m.Hh + scratch_row * 640, m.dq_d[q], m.Dm + o0 * N, ne, N, 640);
                            return true;
                        };
                        if (!stream_all) {
                            size_t staged = 0;
                            const size_t lookahead = STAGE - 1;
                            for (size_t j = 0; j < order.size(); ++j) {
                                while (staged < order.size() && staged <= j + lookahead) {
                                    if (!stage_one(staged)) return false;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                } else {
                                    pt.mark(kPfWaitCopy, cs);
                                    if (copy_events) cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j])) return false;
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    ++skipped_stream_entries;
                                    if (gg_nslots > 0) ++skipped_after_group;
                                    if (gg_nslots > 0) flush();   // the open group's slots get their event first
                                    // Publish the flushed prefix before waiting, so an issuer at its capacity
                                    // limit can advance. Its release of entry k then orders the previous slot-map
                                    // read before this skip rewrites the map, even when the device queues alias.
                                    if (threaded_issue) give_back(consumed);
                                    wait_issued(k);
                                    const int sl = (int) (k % (size_t) m.ring);
                                    if (copy_events) cudaEventRecord(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        if (copy_events) cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    }
                                    if (!compute(j, m.stage_dev[sl], sl)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    if (peer_now) cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);   // multi-GPU: the peer's rows are in Dm
#if defined(STRATA_ENABLE_SYCL)
                    if (m.native16_active)
                        native16::combine(m.Dm_b16, m.slot_dev, m.w, m.shared_b16, m.sg, m.bo_b16, T, T * K, m.cs);
                    else
#endif
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                    if (m.layer26_phase_audit && !m.layer26_phase_audit->capture(
                            detail::Layer26PhaseAudit::moe_out, l, c0, T, m.bo, m.layer_major_audit_copy)) {
                        err = "prefill phase audit: MoE output copy/drain failed"; return false;
                    }
                    if (m.layer_major_profile) m.layer_major_profile->end(detail::LayerMajorCoarseProfile::moe, m.cs);
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        const int64_t bgu = fused_l ? 0 : bad(m.GU, T * K * 1280), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N);
                        const int64_t bh = m.H && !fused_l ? bad(m.H, T * K * 640) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                }
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool fuse =
#if defined(STRATA_ENABLE_SYCL)
                                  !m.native16_active &&
#endif
                                  !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                                  !(half == 1 && strata::kernels::cvec().covers(l));
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl, m.native_dense_overlay);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
#if defined(STRATA_ENABLE_SYCL)
                if (m.native16_active) {
                    if (direct_attention_bank || attention_residual != m.R16) {
                        if (stream_all || issuer.joinable()) {
                            err = "prefill MoE window: invalid attention bank topology"; return false;
                        }
                        auto* target = direct_attention_bank ? attention_bank : m.R16;
                        if (attention_residual != m.R16)
                            native16::write_prefill_attention_from_bank(target, attention_residual, m.bo_b16, m.inj, T, m.cs);
                        else
                            native16::write_prefill_attention_bank(target, attention_residual, m.bo_b16, m.inj, T, m.cs);
                        attention_bank_written = direct_attention_bank;
                    } else {
                        native16::write(m.R16, m.bo_b16, m.inj, T, m.cs);
                    }
                    normed = false;
                } else
#endif
                if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (half == 1 && strata::kernels::cvec().covers(l))   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                if (half == 1 && on_layer && !on_layer(l, p0, T,
#if defined(STRATA_ENABLE_SYCL)
                        m.native16_active ? nullptr : m.R, m.native16_active ? m.R16 : nullptr,
#else
                        m.R, nullptr,
#endif
                        m.cs, err)) return false;
                if (m.layer26_phase_audit && !m.layer26_phase_audit->capture(
                        half == 0 ? detail::Layer26PhaseAudit::attn_R : detail::Layer26PhaseAudit::final_R,
                        l, c0, T, m.R, m.layer_major_audit_copy)) {
                    err = "prefill phase audit: residual write copy/drain failed"; return false;
                }
            }
        }
#if defined(STRATA_ENABLE_SYCL)
        if (window_piece) {
            if (stream_all || issuer.joinable()) { err = "prefill MoE window: invalid topology"; return false; }
            if (attention_bank_written != direct_attention_bank) {
                err = "prefill MoE window: missing direct attention store"; return false;
            }
            if (!attention_bank_written) {
                const auto bytes = size_t(attention_bank_span.bytes);
                sycl_backend::validate_device_span(attention_bank, bytes, sycl_backend::queue_for(m.cs));
                if (cudaMemcpyAsync(attention_bank, m.R16, bytes, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                    err = "prefill MoE window: attention store/drain"; return false;
                }
            }
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = "prefill MoE window: attention store/drain"; return false;
            }
            ++m.moe_window->attention_bank_pieces;
            if (attention_bank_written) ++m.moe_window->attention_direct_pieces;
            else m.moe_window->attention_copy_bytes += attention_bank_span.bytes;
            // Retire host token/step/PLE inputs before the next piece reuses them.
            // Keep existing event pairs reusable and never report FFN completion.
            if (m.layer_major_profile) m.layer_major_profile->chunk_retired();
            if (m.layer_major_qsa_profile) m.layer_major_qsa_profile->chunk_retired();
            if (window_first < 0) window_first = c0;
            window_next = c0 + T;
            const auto prefix_router = m.moe_window->prefix_router;
            if ((prefix_router == PrefillMoePrefixRouter::early && c0 == window_first) ||
                (prefix_router == PrefillMoePrefixRouter::late && window_next == window_end)) {
                if (window_first != 0 || window_end != n || !run_prefill_moe_prefix_router(LB, n, err)) {
                    if (err.empty()) err = "prefill MoE prefix router: expected one full request window";
                    return false;
                }
            }
            if (window_next < window_end) continue;
            if (window_next != window_end) { err = "prefill MoE window: incomplete final piece"; return false; }
            const int64_t first = window_first, count = c0 + T - first;
            using ColdWindow = detail::ColdHostPhases::WindowBoundary;
            detail::ColdHostPhases::mark_window(LB, first, count, ColdWindow::begin);
            const bool ok = m.moe_window->accumulation ? run_moe_accum_window(LB, first, count, err)
                                                      : run_moe_window(LB, first, count, err);
            if (!ok) return false;
            detail::ColdHostPhases::mark_window(LB, first, count, ColdWindow::after_moe);
            if (m.layer_major_profile) m.layer_major_profile->chunk_retired();
            if (LE == g.n_layers) stats_.tokens += count;
            // All window writes are checked before MTP may reuse m.region/emb.
            for (int64_t row = first; row < first + count; row += m.T) {
                const int64_t size = std::min(m.T, first + count - row);
                if (on_stage_chunk && !on_stage_chunk(pos0 + row + size, err)) return false;
                if (!m.moe_window->complete_piece || !m.moe_window->complete_piece(row, size, err)) return false;
            }
            detail::ColdHostPhases::mark_window(LB, first, count, ColdWindow::end);
            window_first = window_end = window_next = -1;
            continue;
        }
#endif
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (ro.on) ro.payload.merge(issuer_payload);
        }
        if (std::getenv("STRATA_TRACE")) {
            std::fprintf(stderr, "strata trace: prefill skip releases=%zu after-open-group=%zu\n",
                         skipped_stream_entries, skipped_after_group);
            std::fflush(stderr);
        }
        if (!m.layer_major_active || LE == g.n_layers) stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            // the rows to the host buffer the next stage read two chunks ago (it has finished: waited below)
            float* h = m.hand[hand_buf];
            if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // this stage's state is at the chunk's end now (synced) and moves on with the next chunk below
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run.valid() && !next_run.get()) { err = next_err; return false; }
            next_->hand_in_ = h;
            next_run = std::async(std::launch::async, [this, tokens, c0, T, p0, &next_err] {
                return next_->run(tokens + c0, T, p0, next_err);
            });
            hand_buf ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        const char* dump = std::getenv("STRATA_PREFILL_DUMP_R");
        if (dump && (!m.layer_major_active || LE == g.n_layers)) {   // final model residuals, every 64th position
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = "prefill: residual diagnostic stream drain failed"; return false;
            }
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    if (cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        std::fclose(f);
                        err = "prefill: residual diagnostic readback failed"; return false;
                    }
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk
#if defined(STRATA_ENABLE_SYCL)
            || m.on_chunk16
#endif
            ) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (m.layer_major_profile) {
                m.layer_major_profile->add(detail::LayerMajorCoarseProfile::chunk_drain, toc);
                // Existing checked callback drain above covers all marks.
                m.layer_major_profile->chunk_retired();
                if (m.layer_major_qsa_profile) m.layer_major_qsa_profile->chunk_retired();
            }
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
#if defined(STRATA_ENABLE_SYCL)
            if (m.native16_active) {
                if (!m.on_chunk16 || !m.on_chunk16(m.R16, T, p0, err)) return false;
            } else
#endif
                if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    if (next_run.valid() && !next_run.get()) { err = next_err; return false; }
#if defined(STRATA_ENABLE_SYCL)
    if (report_kv_stage && (kv_reloaded_pages || kv_reused_pages))
        std::fprintf(stderr, "strata prefill KV stage: layer=%lld reloaded_pages=%llu reused_pages=%llu\n",
                     (long long) LB, (unsigned long long) kv_reloaded_pages, (unsigned long long) kv_reused_pages);
    if (packed_pages_written)
        std::fprintf(stderr, "strata prefill packed KV: layer=%lld packed_pages=%llu reused_pages=%llu\n",
                     (long long) LB, (unsigned long long) packed_pages_written, (unsigned long long) packed_pages_reused);
    if (qsa_grouped_chunks || qsa_explicit_chunks)
        std::fprintf(stderr, "strata prefill QSA IDs: layer=%lld grouped_chunks=%llu explicit_chunks=%llu\n",
                     (long long) LB, (unsigned long long) qsa_grouped_chunks, (unsigned long long) qsa_explicit_chunks);
#endif
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % m.T;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (observe_ple_wait) {
        const char* mode = ss.ple.table->mode() == strata::kernels::PleIo::Direct ? "direct" : "mmap";
        std::fprintf(stderr, "strata prefill PLE wait: position=%lld rows=%lld mode=%s gathers=%zu "
                     "future_get_ms=%.3f host_ple_ms=%.3f\n",
                     (long long)pos0, (long long)n, mode, ple_wait_calls, ple_wait_ms,
                     stats_.ms_ple - ple_start_ms);
    }
    if (!m.layer_major_active) stats_.ms_total += ms_since(t_start);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    if (ro.requested)
        ro.emit(m.compact_moe_fp16, pt.on, pt.ms, ms_since(t_start), stats_.experts_streamed,
                stats_.experts_dma, stats_.experts_resident, stats_.ms_experts_host);
    if (observe_attn_dispatch) {
        std::fprintf(stderr, "strata prefill qsa dispatch: layout=%d matrix_chunks=%llu matrix_queries=%llu "
                             "fallback_chunks=%llu fallback_queries=%llu fallback_batches=%llu; "
                             "host route counts, no device timing\n",
                     prefill_fallback_attn_layout(), (unsigned long long) matrix_chunks,
                     (unsigned long long) matrix_queries, (unsigned long long) fallback_chunks,
                     (unsigned long long) fallback_queries, (unsigned long long) fallback_batches);
        std::fflush(stderr);
    }
    return true;
}

}  // namespace strata::prefill
