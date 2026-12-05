#pragma once
// Authored for Strata; repository LICENSE (MIT) applies.
// Host-only diagnostic. No SYCL objects, allocations, or synchronization.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <exception>
#include <cmath>
#include "strata/sycl/decode_service_profile.hpp"
#if defined(__linux__)
#include <time.h>
#endif

namespace strata::sycl_backend::cpu_wait_profile {
enum HostKind { source_copy, host_group, gemm_submit, route_exchange,
    upload_submit, residual_input_host, residual_input_device,
    residual_store_host, residual_store_device,
    moe_map_upload, moe_job_weights, moe_dequant_gu, moe_dequant_down,
    moe_gather, moe_swiglu, moe_accumulate, moe_status, host_kinds };
enum class GemmPath : unsigned {
    one_mkl, joint_matrix, xe_fp16_compact, xe_fp16_wide,
    xe_bf16_compact, xe_bf16_wide, xe_fused_gu, xe_fused_down, count
};
struct GemmClock {
    double cpu = 0, wall = 0, wait_cpu = 0, wait_wall = 0;
    unsigned long long calls = 0, throws = 0;
};
enum Kind { compute_queue, transfer_queue, event, compat_queue, direct_queue, kinds };
enum StatusKind { status_tag, status_precheck, status_queue, status_enqueue,
    status_observer, status_drain, status_postcheck, status_after_drain,
    status_branch, status_kinds };
struct Stamp { double wall = 0, cpu = 0; bool valid = false; };
inline Stamp stamp() noexcept {
    const int saved_errno = errno;
    Stamp s;
    s.wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#if defined(__linux__)
    timespec t{};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0) {
        s.cpu = double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
        s.valid = true;
    }
#endif
    errno = saved_errno;
    return s;
}
inline bool duration(double x) noexcept { return std::isfinite(x) && x >= 0; }
struct State {
    double cpu[kinds]{}, wall[kinds]{};
    unsigned long long count[kinds]{}, throws[kinds]{};
    double host_cpu[host_kinds]{}, host_wall[host_kinds]{};
    double host_wait_cpu[host_kinds]{}, host_wait_wall[host_kinds]{};
    unsigned long long host_count[host_kinds]{}, host_throws[host_kinds]{};
    GemmClock gemm[static_cast<unsigned>(GemmPath::count)]{};
    unsigned host_depth = 0;
    unsigned depth = 0;
    double status_cpu[status_kinds]{}, status_wall[status_kinds]{};
    double status_wait_cpu[status_kinds]{}, status_wait_wall[status_kinds]{};
    unsigned long long status_calls[status_kinds]{}, status_throws[status_kinds]{};
    double status_scope_cpu = 0, status_scope_wall = 0;
    unsigned long long status_scopes = 0, status_completed = 0;
    unsigned status_depth = 0, status_part_depth = 0;
    bool invalid = false;
};
inline thread_local State* active = nullptr;
// A separate nested partition of the existing MoE status region. It does not
// add another Host region, submit SYCL work or change the checked drain.
class StatusScope {
    State* s_ = active;
    Stamp begin_;
    bool measured_ = false, complete_ = false;
public:
    StatusScope() noexcept {
        if (!s_) return;
        if (s_->status_depth++ || s_->depth || s_->status_part_depth) {
            s_->invalid = true; return;
        }
        ++s_->status_scopes;
        begin_ = stamp(); measured_ = true;
    }
    void complete() noexcept { complete_ = true; }
    ~StatusScope() noexcept {
        if (!s_) return;
        --s_->status_depth;
        if (!measured_) return;
        const auto end = stamp();
        if (!begin_.valid || !end.valid || s_->status_part_depth || s_->depth ||
            !duration(end.cpu - begin_.cpu) || !duration(end.wall - begin_.wall)) {
            s_->invalid = true; return;
        }
        s_->status_scope_cpu += end.cpu - begin_.cpu;
        s_->status_scope_wall += end.wall - begin_.wall;
        if (complete_) ++s_->status_completed;
    }
    StatusScope(const StatusScope&) = delete;
    StatusScope& operator=(const StatusScope&) = delete;
};
class StatusPart {
    State* s_ = active;
    StatusKind kind_;
    Stamp begin_;
    double wc_ = 0, ww_ = 0;
    int exceptions_ = 0;
    bool measured_ = false;
public:
    explicit StatusPart(StatusKind kind) noexcept : kind_(kind) {
        if (!s_ || !s_->status_depth) { s_ = nullptr; return; }
        if (s_->status_part_depth++ || s_->depth || s_->status_depth != 1) {
            s_->invalid = true; return;
        }
        ++s_->status_calls[kind_];
        for (int i = 0; i < kinds; ++i) { wc_ += s_->cpu[i]; ww_ += s_->wall[i]; }
        exceptions_ = std::uncaught_exceptions();
        begin_ = stamp(); measured_ = true;
    }
    ~StatusPart() noexcept {
        if (!s_) return;
        --s_->status_part_depth;
        if (!measured_) return;
        const auto end = stamp();
        double wc = 0, ww = 0;
        for (int i = 0; i < kinds; ++i) { wc += s_->cpu[i]; ww += s_->wall[i]; }
        wc -= wc_; ww -= ww_;
        const double cpu = end.cpu - begin_.cpu, wall = end.wall - begin_.wall;
        if (!begin_.valid || !end.valid || s_->status_part_depth || s_->depth ||
            !duration(cpu) || !duration(wall) || !duration(wc) || !duration(ww) ||
            !duration(cpu - wc) || !duration(wall - ww)) { s_->invalid = true; return; }
        s_->status_cpu[kind_] += cpu; s_->status_wall[kind_] += wall;
        s_->status_wait_cpu[kind_] += wc; s_->status_wait_wall[kind_] += ww;
        if (std::uncaught_exceptions() > exceptions_) ++s_->status_throws[kind_];
    }
    StatusPart(const StatusPart&) = delete;
    StatusPart& operator=(const StatusPart&) = delete;
};
class Wait {
    State* s_ = active;
    Kind kind_;
    Stamp begin_;
    int exceptions_ = 0;
    bool outer_ = false;
public:
    explicit Wait(Kind k) noexcept : kind_(k) {
        if (!s_) return;
        outer_ = s_->depth++ == 0;
        if (!outer_) return;
        ++s_->count[kind_];
        exceptions_ = std::uncaught_exceptions();
        begin_ = stamp();
    }
    ~Wait() noexcept {
        if (!s_) return;
        --s_->depth;
        if (!outer_) return;
        const auto end = stamp();
        if (std::uncaught_exceptions() > exceptions_) ++s_->throws[kind_];
        if (!begin_.valid || !end.valid || !duration(end.cpu - begin_.cpu) || !duration(end.wall - begin_.wall)) {
            s_->invalid = true;
            return;
        }
        s_->cpu[kind_] += end.cpu - begin_.cpu;
        s_->wall[kind_] += end.wall - begin_.wall;
    }
    Wait(const Wait&) = delete;
    Wait& operator=(const Wait&) = delete;
};
// Wrap exactly the blocking call, not argument lookup, submission or error check.
template<class F> inline void blocking(Kind k, F&& f) {
    Wait observation(k);
    decode_service_profile::NativeWait decode_observation;
    f();
}
// Regions must not overlap or begin inside an explicit wait. Invalid nesting
// poisons the enclosing scope instead of reporting a double-counted partition.
class Host {
    State* s_ = active;
    HostKind kind_;
    GemmClock* gemm_ = nullptr;
    Stamp begin_;
    double wc_ = 0, ww_ = 0;
    int exceptions_ = 0;
    bool open_ = false, measured_ = false;
    Host(HostKind k, GemmPath path) noexcept : kind_(k) {
        if (!s_) return;
        open_ = true;
        ++s_->host_count[kind_];
        if (path != GemmPath::count) {
            gemm_ = &s_->gemm[static_cast<unsigned>(path)];
            ++gemm_->calls;
        }
        if (s_->host_depth++ || s_->depth) { s_->invalid = true; return; }
        measured_ = true;
        for (int i = 0; i < kinds; ++i) { wc_ += s_->cpu[i]; ww_ += s_->wall[i]; }
        exceptions_ = std::uncaught_exceptions();
        begin_ = stamp();
    }
public:
    explicit Host(HostKind k) noexcept : Host(k, GemmPath::count) {}
    explicit Host(GemmPath path) noexcept : Host(gemm_submit, path) {}
    void finish() noexcept {
        if (!open_) return;
        open_ = false;
        --s_->host_depth;
        if (!measured_) return;
        const auto end = stamp();
        const bool threw = std::uncaught_exceptions() > exceptions_;
        if (threw) ++s_->host_throws[kind_];
        double wc = 0, ww = 0;
        for (int i = 0; i < kinds; ++i) { wc += s_->cpu[i]; ww += s_->wall[i]; }
        const double cpu = end.cpu - begin_.cpu, wall = end.wall - begin_.wall;
        wc -= wc_; ww -= ww_;
        if (!begin_.valid || !end.valid || s_->depth || s_->host_depth ||
            !duration(cpu) || !duration(wall) || !duration(wc) || !duration(ww) ||
            !duration(cpu - wc) || !duration(wall - ww)) { s_->invalid = true; return; }
        s_->host_cpu[kind_] += cpu; s_->host_wall[kind_] += wall;
        s_->host_wait_cpu[kind_] += wc; s_->host_wait_wall[kind_] += ww;
        if (gemm_) {
            gemm_->cpu += cpu; gemm_->wall += wall;
            gemm_->wait_cpu += wc; gemm_->wait_wall += ww;
            if (threw) ++gemm_->throws;
        }
    }
    ~Host() noexcept { finish(); }
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
};
class Scope {
    State state_;
    State* previous_ = nullptr;
    Stamp begin_;
    bool enabled_ = false, nested_ = false, complete_ = false;
public:
    explicit Scope(bool enabled) noexcept : enabled_(enabled) {
        if (!enabled_) return;
        previous_ = active;
        nested_ = previous_ != nullptr;
        if (nested_) { previous_->invalid = true; return; }
        begin_ = stamp();
        active = &state_;
    }
    void complete(bool value) noexcept { complete_ = value; }
    ~Scope() noexcept {
        if (!enabled_) return;
        if (nested_) {
            std::fputs("strata prefill cpu wait: version=4 available=0 complete=0 nested_scope=1\n", stderr);
            return;
        }
        const auto end = stamp();
        active = previous_; // retire TLS before formatting/output
        double wc = 0, ww = 0;
        unsigned long long count = 0, errors = 0;
        for (int k = 0; k < kinds; ++k) {
            wc += state_.cpu[k]; ww += state_.wall[k];
            count += state_.count[k]; errors += state_.throws[k];
        }
        const double cpu = end.cpu - begin_.cpu, wall = end.wall - begin_.wall;
        double hc = 0, hw = 0;
        bool host_valid = !state_.host_depth;
        for (int k = 0; k < host_kinds; ++k) {
            const double c = state_.host_cpu[k] - state_.host_wait_cpu[k];
            const double w = state_.host_wall[k] - state_.host_wait_wall[k];
            host_valid = host_valid && duration(state_.host_cpu[k]) && duration(state_.host_wall[k]) &&
                duration(state_.host_wait_cpu[k]) && duration(state_.host_wait_wall[k]) && duration(c) && duration(w);
            hc += c; hw += w;
        }
        double sc = 0, sw = 0;
        for (int k = 0; k < status_kinds; ++k) {
            sc += state_.status_cpu[k]; sw += state_.status_wall[k];
        }
        const bool status_valid = !state_.status_depth && !state_.status_part_depth &&
            duration(state_.status_scope_cpu - sc) && duration(state_.status_scope_wall - sw);
        const bool available = begin_.valid && end.valid && !state_.invalid && status_valid &&
            !state_.depth && host_valid && duration(cpu) && duration(wall) &&
            duration(wc) && duration(ww) && duration(cpu - wc - hc) && duration(wall - ww - hw);
        std::fprintf(stderr, "strata prefill cpu wait: version=4 available=%d complete=%d "
            "clock_or_accounting_error=%d open_waits=%u wait_throws=%llu wall_s=%.9f main_cpu_s=%.9f "
            "wait_cpu_s=%.9f wait_wall_s=%.9f outside_wait_cpu_s=%.9f wait_count=%llu "
            "compute_count=%llu transfer_count=%llu event_count=%llu compat_count=%llu direct_count=%llu "
            "compute_cpu_s=%.9f transfer_cpu_s=%.9f event_cpu_s=%.9f compat_cpu_s=%.9f direct_cpu_s=%.9f "
            "compute_wall_s=%.9f transfer_wall_s=%.9f event_wall_s=%.9f compat_wall_s=%.9f direct_wall_s=%.9f\n",
            int(available), int(complete_), int(!available), state_.depth, errors,
            available ? wall : -1., available ? cpu : -1., available ? wc : -1., available ? ww : -1.,
            available ? cpu - wc : -1., count,
            state_.count[0], state_.count[1], state_.count[2], state_.count[3], state_.count[4],
            available ? state_.cpu[0] : -1., available ? state_.cpu[1] : -1., available ? state_.cpu[2] : -1.,
            available ? state_.cpu[3] : -1., available ? state_.cpu[4] : -1.,
            available ? state_.wall[0] : -1., available ? state_.wall[1] : -1., available ? state_.wall[2] : -1.,
            available ? state_.wall[3] : -1., available ? state_.wall[4] : -1.);
        // One bounded extra line; no per-call output or dynamic allocation.
        std::fprintf(stderr, "strata prefill cpu host: version=4 available=%d open_regions=%u "
            "unclassified_cpu_s=%.9f unclassified_wall_s=%.9f",
            int(available), state_.host_depth, available ? cpu - wc - hc : -1., available ? wall - ww - hw : -1.);
        const char* names[host_kinds] = {"source_copy", "host_group", "gemm_submit", "route_exchange",
            "upload_submit", "residual_input_host", "residual_input_device",
            "residual_store_host", "residual_store_device",
            "moe_map_upload", "moe_job_weights", "moe_dequant_gu", "moe_dequant_down",
            "moe_gather", "moe_swiglu", "moe_accumulate", "moe_status"};
        for (int k = 0; k < host_kinds; ++k)
            std::fprintf(stderr, " %s_count=%llu %s_throws=%llu %s_cpu_s=%.9f %s_wall_s=%.9f "
                "%s_outside_wait_cpu_s=%.9f %s_outside_wait_wall_s=%.9f",
                names[k], state_.host_count[k], names[k], state_.host_throws[k],
                names[k], available ? state_.host_cpu[k] : -1., names[k], available ? state_.host_wall[k] : -1.,
                names[k], available ? state_.host_cpu[k] - state_.host_wait_cpu[k] : -1.,
                names[k], available ? state_.host_wall[k] - state_.host_wait_wall[k] : -1.);
        std::fputc('\n', stderr);
        // These rows partition gemm_submit. They share its timestamps and are
        // never added to the enclosing host total a second time.
        GemmClock covered;
        for (const auto& g : state_.gemm) {
            covered.calls += g.calls; covered.throws += g.throws;
            covered.cpu += g.cpu; covered.wall += g.wall;
            covered.wait_cpu += g.wait_cpu; covered.wait_wall += g.wait_wall;
        }
        const auto same_seconds = [](double a, double b) noexcept {
            // Allow different floating-point summation order across paths.
            return std::abs(a - b) <= 1e-7;
        };
        const bool gemm_available = available
            && covered.calls == state_.host_count[gemm_submit]
            && covered.throws == state_.host_throws[gemm_submit]
            && same_seconds(covered.cpu, state_.host_cpu[gemm_submit])
            && same_seconds(covered.wall, state_.host_wall[gemm_submit])
            && same_seconds(covered.wait_cpu, state_.host_wait_cpu[gemm_submit])
            && same_seconds(covered.wait_wall, state_.host_wait_wall[gemm_submit]);
        std::fprintf(stderr, "strata prefill gemm submit: version=1 available=%d complete=%d",
                     int(gemm_available), int(complete_));
        const char* gemm_names[] = {"one_mkl", "joint_matrix", "xe_fp16_compact", "xe_fp16_wide",
            "xe_bf16_compact", "xe_bf16_wide", "xe_fused_gu", "xe_fused_down"};
        static_assert(sizeof(gemm_names) / sizeof(gemm_names[0]) == static_cast<unsigned>(GemmPath::count));
        for (unsigned i = 0; i < static_cast<unsigned>(GemmPath::count); ++i) {
            const auto& g = state_.gemm[i];
            const char* name = gemm_names[i];
            std::fprintf(stderr, " %s_count=%llu %s_throws=%llu %s_cpu_s=%.9f %s_wall_s=%.9f "
                "%s_outside_wait_cpu_s=%.9f %s_outside_wait_wall_s=%.9f",
                name, g.calls, name, g.throws, name, gemm_available ? g.cpu : -1.,
                name, gemm_available ? g.wall : -1., name, gemm_available ? g.cpu - g.wait_cpu : -1.,
                name, gemm_available ? g.wall - g.wait_wall : -1.);
        }
        std::fputc('\n', stderr);
        std::fprintf(stderr, "strata prefill status: version=1 available=%d complete=%d "
            "scopes=%llu completed=%llu open_scopes=%u open_parts=%u cpu_s=%.9f wall_s=%.9f "
            "unclassified_cpu_s=%.9f unclassified_wall_s=%.9f",
            int(available), int(complete_ && state_.status_scopes == state_.status_completed),
            state_.status_scopes, state_.status_completed, state_.status_depth, state_.status_part_depth,
            available ? state_.status_scope_cpu : -1., available ? state_.status_scope_wall : -1.,
            available ? state_.status_scope_cpu - sc : -1., available ? state_.status_scope_wall - sw : -1.);
        const char* status_names[status_kinds] = {"tag", "precheck", "queue_context", "enqueue",
            "observer", "drain", "postcheck", "after_drain", "branch"};
        for (int k = 0; k < status_kinds; ++k)
            std::fprintf(stderr, " %s_count=%llu %s_throws=%llu %s_cpu_s=%.9f %s_wall_s=%.9f "
                "%s_wait_cpu_s=%.9f %s_wait_wall_s=%.9f",
                status_names[k], state_.status_calls[k], status_names[k], state_.status_throws[k],
                status_names[k], available ? state_.status_cpu[k] : -1.,
                status_names[k], available ? state_.status_wall[k] : -1.,
                status_names[k], available ? state_.status_wait_cpu[k] : -1.,
                status_names[k], available ? state_.status_wait_wall[k] : -1.);
        std::fputc('\n', stderr);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
} // namespace strata::sycl_backend::cpu_wait_profile
