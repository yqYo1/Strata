// Owned fixture using the production math from prefill_sycl_copy_math.cpp at e5cd35836.
#include "rolling_copy_queue.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/expert_bank_plan.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_window_routes.hpp"
#include "strata/prefill/native16.hpp"
#include "strata/sycl/compat/cuda_runtime.h"
#include "strata/sycl/launch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace {
namespace sb = strata::sycl_backend;
namespace ops = strata::prefill::native16;
using strata::prefill::detail::ExpertBankSlots;
using Routes = strata::prefill::detail::MoeWindowRoutes;
using strata::bench::rolling_copy::CopyQueue;
using strata::bench::rolling_copy::drain;
using strata::bench::rolling_copy::require;

constexpr std::size_t width = 2560, ff = 640, experts = 512, guard = 256;
// Layer 2 of the pinned GSQ-RCO IQ3_S manifest (IQ2_S gate/up, IQ4_NL down).
constexpr std::array<std::size_t, 3> tensor_offsets{3491172096, 3763417856, 3018391296};
constexpr std::array<std::size_t, 3> tensor_bytes{524800, 524800, 921600};
constexpr std::size_t payload = tensor_bytes[0] + tensor_bytes[1] + tensor_bytes[2];
using Clock = std::chrono::steady_clock;

class LayerWeights {
public:
    explicit LayerWeights(const char* path) : layer_(std::make_unique_for_overwrite<std::uint8_t[]>(experts * payload)) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "cannot open pinned GGUF shard");
        std::vector<std::uint8_t> role(experts * tensor_bytes.back());
        std::size_t offset = 0;
        for (std::size_t i = 0; i < tensor_offsets.size(); ++i) {
            const auto size = tensor_bytes[i];
            file.seekg(tensor_offsets[i]);
            require(bool(file.read(reinterpret_cast<char*>(role.data()), experts * size)), "short source tensor");
            for (std::size_t e = 0; e < experts; ++e)
                std::memcpy(layer_.get() + e * payload + offset, role.data() + e * size, size);
            offset += size;
        }
    }

    const std::uint8_t* expert(std::size_t index) const { return layer_.get() + index * payload; }

private:
    std::unique_ptr<std::uint8_t[]> layer_;
};

template<class T> struct Buffer {
    sb::Allocation allocation;
    std::size_t count;
    Buffer(const std::shared_ptr<sb::Runtime>& runtime, std::size_t n)
        : allocation(runtime, (n * sizeof(T)) + 2 * guard, sb::MemoryKind::Device), count(n) {}
    std::size_t bytes() const { return count * sizeof(T) + 2 * guard; }
    T* data() { return allocation.as<T>() + guard / sizeof(T); }
};

struct Dispatch {
    std::size_t uploads = 0, fused_gu = 0, fused_down = 0;
    bool operator==(const Dispatch&) const = default;
};

struct Replay {
    Dispatch dispatch;
    std::size_t group_copies = 0;
    std::size_t final_piece_copies = 0;
    std::size_t copies_before_current_readers = 0;
};

struct ReadyMarkers {
    sycl::event before, after;
};

std::uint64_t ready_interval_ns(const ReadyMarkers& markers) {
    using namespace sycl::info::event_profiling;
    const auto begin = markers.before.get_profiling_info<command_end>();
    const auto end = markers.after.get_profiling_info<command_start>();
    require(begin > 0 && end >= begin, "invalid ready interval on the compute queue");
    return end - begin;
}

enum class Schedule { stock, after_dequant, final_piece, alternate_slots, group_compute, group_serial, group_lookahead };
constexpr std::size_t group_slots = 16;

void run(Schedule schedule, std::size_t rows, const char* path, std::size_t count,
         bool paired_backing, bool trace) {
    const bool pipeline = schedule == Schedule::group_lookahead;
    const bool grouped = schedule == Schedule::group_compute || schedule == Schedule::group_serial || pipeline;
    const bool ahead = schedule != Schedule::stock && schedule != Schedule::group_compute;
    const bool observe_ready = (paired_backing || grouped) && trace;
    const std::size_t backing_slots = grouped ? 2 * group_slots : (paired_backing ? 2 : 1);
    require(count >= backing_slots && count <= experts && (schedule != Schedule::alternate_slots || paired_backing),
            "invalid packed bank or expert count");
    const LayerWeights weights(path);
    // The production compatibility upload checks the shared runtime context.
    const auto runtime = sb::runtime_for();
    auto& queue = runtime->compute();
    require(queue.is_in_order(), "packed readers and readiness markers require an ordered compute queue");
    const auto setup_begin = Clock::now();
    std::optional<CopyQueue> copy;
    if (ahead) copy.emplace(*runtime);
    else sb::native_copy::copy_config(queue, 0);
    const double setup_s = std::chrono::duration<double>(Clock::now() - setup_begin).count();
    require(sycl::get_pointer_type(weights.expert(0), runtime->context()) == sycl::usm::alloc::unknown,
            "expected an ordinary host source");

    const auto primary_rows = rows / 2;
    const auto tail_rows = rows - primary_rows;
    Buffer<std::uint8_t> bank(runtime, backing_slots * payload);
    Buffer<std::uint16_t> x(runtime, rows * width), gu_weights(runtime, 2 * ff * width),
        down_weights(runtime, width * ff), gu(runtime, rows * 2 * ff), hidden(runtime, rows * ff), down(runtime, rows * width);
    Buffer<float> primary(runtime, primary_rows * width), tail(runtime, tail_rows * width), job_weights(runtime, rows * 10);
    Buffer<std::int32_t> source(runtime, rows * 10), original(runtime, rows * 10);
    Buffer<std::uint32_t> status(runtime, 1);
    sb::Allocation host(runtime, std::max({bank.bytes(), gu_weights.bytes(), rows * width * sizeof(float) + 2 * guard}),
                        sb::MemoryKind::Host);
    std::vector<float> golden(rows * width);
    std::array<sycl::event, experts> uploads, release_events;
    std::optional<std::array<ReadyMarkers, experts>> ready_markers;
    if (observe_ready) {
        require(queue.has_property<sycl::property::queue::enable_profiling>(), "ready markers need profiling");
        ready_markers.emplace();
    }
    sycl::event initialized;
    strata::prefill::Gemm gemm;
    std::vector<std::int32_t> ids(rows * 10);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = std::int32_t(i % 10);
    const auto routes = Routes::build_split_accum(rows, ids.data(), ids.size());
    const std::size_t max_piece = Routes::max_job_rows;
    const std::size_t pieces = (rows + max_piece - 1) / max_piece;
    require(routes->jobs().size() == 10 * pieces, "unexpected fixture job count");
    for (std::size_t expert = 0; expert < 2; ++expert) {
        for (std::size_t piece = 0; piece < pieces; ++piece) {
            const std::size_t offset = piece * max_piece;
            const auto& job = routes->jobs()[expert * pieces + piece];
            require(job.expert == int32_t(expert) && job.expert_row == int32_t(offset) &&
                    job.rows == int32_t(std::min(rows - offset, max_piece)),
                    "unexpected fixture piece geometry");
        }
    }
    const auto wait = [&] {
        if (copy) drain(*runtime, *copy);
        else runtime->wait();
    };
    // Retire submitted work before releasing buffers or borrowed dependency events.
    struct Lease {
        const decltype(wait)& finish;
        ~Lease() noexcept {
            sb::checked_cleanup(finish, [] {}, "rolling MoE fixture lifetime");
        }
    } lease{wait};
    std::string error;
    if (!gemm.init_external(&queue, gu_weights.data(), 2 * ff * width, nullptr, 0, error))
        throw std::runtime_error(error);

    const auto initialize = [&](auto& b) { queue.memset(b.allocation.data(), 0xa5, b.bytes()); };
    initialize(bank); initialize(x); initialize(gu_weights); initialize(down_weights);
    initialize(gu); initialize(hidden); initialize(down); initialize(primary); initialize(tail);
    initialize(job_weights); initialize(source); initialize(original); initialize(status);
    for (std::size_t i = 0; i < rows * width; ++i) {
        const sycl::half value(float(int((i * 13 + i / width) % 17) - 8) / 64);
        std::memcpy(host.as<std::uint16_t>() + i, &value, sizeof(value));
    }
    runtime->wait(queue.memcpy(x.data(), host.data(), rows * width * sizeof(std::uint16_t)));

    runtime->wait(queue.memcpy(source.data(), routes->source_rows().data(), rows * 10 * sizeof(std::int32_t)));
    runtime->wait(queue.memcpy(original.data(), routes->original_slots().data(), rows * 10 * sizeof(std::int32_t)));
    for (std::size_t i = 0; i < rows * 10; ++i) host.as<float>()[i] = i < rows ? .125f : .1875f;
    runtime->wait(queue.memcpy(job_weights.data(), host.data(), rows * 10 * sizeof(float)));

    const auto reset = [&] {
        queue.memset(primary.data(), 0, primary_rows * width * sizeof(float));
        queue.memset(tail.data(), 0, tail_rows * width * sizeof(float));
        runtime->wait(queue.memset(status.data(), 0, sizeof(std::uint32_t)));
        initialized = queue.ext_oneapi_submit_barrier();
    };
    const auto marker = [&] { return queue.single_task([] {}); };
    const auto dequantize = [&](const std::uint8_t* blob) {
        strata::kernels::iq_dequant_gu_f16(22, blob, blob + tensor_bytes[0], ff, width, gu_weights.data(), &queue);
        strata::kernels::iq_dequant_f16(20, blob + 2 * tensor_bytes[0], width * ff, down_weights.data(), &queue);
    };
    const auto project = [&](std::size_t expert, std::size_t piece, Dispatch& dispatch) {
        const std::size_t index = (expert % 2) * pieces + piece;
        const auto& job = routes->jobs()[index];
        const auto* input = x.data() + std::size_t(job.expert_row) * width;
        if (gemm.try_gu_swiglu16(input, gu_weights.data(), hidden.data(), job.rows)) ++dispatch.fused_gu;
        else {
            gemm.f16_out16(input, gu_weights.data(), gu.data(), job.rows, 2 * ff, width, true);
            ops::swiglu(gu.data(), hidden.data(), job.rows, &queue);
        }
        if (gemm.try_down_scatter16_split(*routes, index, hidden.data(), down_weights.data(), source.data(),
                original.data(), job_weights.data(), primary.data(), tail.data(), primary_rows, status.data())) ++dispatch.fused_down;
        else {
            gemm.f16_out16(hidden.data(), down_weights.data(), down.data(), job.rows, width, ff, true);
            ops::moe_accumulate_split(*routes, index, down.data(), source.data(), original.data(),
                job_weights.data(), primary.data(), tail.data(), primary_rows, status.data(), &queue);
        }
    };
    const auto batch = [&]<bool Observe>(Schedule policy) {
        const bool overlap = policy != Schedule::stock;
        const bool alternating = policy == Schedule::alternate_slots;
        const std::size_t issue_piece = policy == Schedule::final_piece ? pieces - 1 : 0;
        Replay replay;
        auto& issued = replay.dispatch;
        ExpertBankSlots slots(1);
        const auto packed = [&](std::size_t expert) {
            return bank.data() + (alternating ? expert % 2 : 0) * payload;
        };
        const auto upload = [&](std::size_t expert, const sycl::event* after_reader) {
            require(expert < experts, "expert source offset");
            auto* destination = packed(expert);
            sb::validate_device_span(destination, payload, queue);
            sb::validate_spans({{destination, payload}}, {{weights.expert(0), experts * payload}}, 1);
            // Both schedules charge the same accepted-ticket checks. The
            // fixture chooses each ticket's destination with packed().
            const auto ticket = slots.begin(static_cast<std::int32_t>(expert));
            require(ticket.upload && !ticket.permanent && ticket.slot == 0, "unexpected rolling ticket");
            if (after_reader) {
                runtime->check();
                uploads[expert] = copy->upload(destination, weights.expert(expert), payload, *after_reader);
            } else {
                require(cudaMemcpyAsync(destination, weights.expert(expert), payload,
                                        cudaMemcpyHostToDevice, &queue) == cudaSuccess, "stock expert upload");
            }
            slots.queued(ticket);
            ++issued.uploads;
        };
        if (overlap) {
            upload(0, &initialized);
            queue.ext_oneapi_submit_barrier({uploads[0]});
        }
        for (std::size_t e = 0; e < count; ++e) {
            if (!overlap) {
                if constexpr (Observe) {
                    if (e != 0) (*ready_markers)[e].before = marker();
                }
                upload(e, nullptr);
                if constexpr (Observe) {
                    if (e != 0) (*ready_markers)[e].after = marker();
                }
            }
            const bool prefetch = overlap && e + 1 < count;
            if (prefetch && alternating) {
                // Expert e + 1 uses the other slot. Its previous reader
                // belongs to e - 1, or the slot is still unoccupied for e=0.
                upload(e + 1, e ? &release_events[e - 1] : &initialized);
                ++replay.copies_before_current_readers;
            }
            dequantize(packed(e));
            for (std::size_t piece = 0; piece < pieces; ++piece) {
                if (prefetch && piece == issue_piece) {
                    // The early marker follows both packed readers. The late
                    // marker also follows the projections of earlier pieces.
                    release_events[e] = queue.ext_oneapi_submit_barrier();
                    if (!alternating) upload(e + 1, &release_events[e]);
                    replay.final_piece_copies += piece != 0;
                }
                project(e, piece, issued);
            }
            if (prefetch) {
                if constexpr (Observe) (*ready_markers)[e + 1].before = marker();
                queue.ext_oneapi_submit_barrier({uploads[e + 1]});
                if constexpr (Observe) (*ready_markers)[e + 1].after = marker();
            }
        }
        wait();
        return replay;
    };
    const auto groups = [&]<bool Observe>() {
        Replay replay;
        std::array<sycl::event, 2> retired{initialized, initialized};
        const auto packed = [&](std::size_t expert) {
            return bank.data() + expert % backing_slots * payload;
        };
        const auto upload = [&](std::size_t first) {
            const std::size_t bytes = std::min(group_slots, count - first) * payload;
            auto* destination = packed(first);
            sb::validate_device_span(destination, bytes, queue);
            sb::validate_spans({{destination, bytes}}, {{weights.expert(0), experts * payload}}, 1);
            if (ahead) {
                runtime->check();
                const auto dependency = pipeline ? retired[first / group_slots % retired.size()] :
                    queue.ext_oneapi_submit_barrier();
                uploads[first] = copy->upload(destination, weights.expert(first), bytes, dependency);
            } else {
                require(cudaMemcpyAsync(destination, weights.expert(first), bytes, cudaMemcpyHostToDevice,
                                        &queue) == cudaSuccess, "serial group upload");
            }
            replay.dispatch.uploads += bytes / payload;
            ++replay.group_copies;
        };
        if (pipeline) upload(0);
        for (std::size_t first = 0; first < count; first += group_slots) {
            if constexpr (Observe) {
                if (first) (*ready_markers)[first].before = marker();
            }
            if (!pipeline) upload(first);
            if (ahead) queue.ext_oneapi_submit_barrier({uploads[first]});
            if constexpr (Observe) {
                if (first) (*ready_markers)[first].after = marker();
            }
            const auto end = std::min(count, first + group_slots);
            if (pipeline && end < count) {
                // The other group is unoccupied or its final packed reader has retired.
                upload(end);
                ++replay.copies_before_current_readers;
            }
            for (std::size_t e = first; e < end; ++e) {
                dequantize(packed(e));
                if (pipeline && e + 1 == end && end + group_slots < count)
                    retired[first / group_slots % retired.size()] = queue.ext_oneapi_submit_barrier();
                for (std::size_t piece = 0; piece < pieces; ++piece) project(e, piece, replay.dispatch);
            }
        }
        wait();
        return replay;
    };
    const auto read_accumulator = [&](float* dst) {
        queue.memcpy(dst, primary.data(), primary_rows * width * sizeof(float));
        runtime->wait(queue.memcpy(dst + primary_rows * width, tail.data(), tail_rows * width * sizeof(float)));
    };

    reset();
    const auto reference = batch.template operator()<false>(Schedule::stock);
    read_accumulator(golden.data());
    reset();
    std::uint64_t empty_gate_ns = 0;
    if (observe_ready) {
        const ReadyMarkers empty{marker(), marker()};
        runtime->wait(empty.after);
        empty_gate_ns = ready_interval_ns(empty);
    }
    const auto begin = Clock::now();
    const auto measured = grouped ?
        (observe_ready ? groups.template operator()<true>() : groups.template operator()<false>()) :
        (observe_ready ? batch.template operator()<true>(schedule) : batch.template operator()<false>(schedule));
    const double wall = std::chrono::duration<double>(Clock::now() - begin).count();
    const auto& issued = measured.dispatch;
    require(issued == reference.dispatch && issued.uploads == count, "paired dispatch differs");
    const std::size_t used_slots = (grouped || schedule == Schedule::alternate_slots) ? backing_slots : 1;
    const std::size_t window_slots = grouped ? group_slots : 1;
    const std::size_t successors = (count - 1) / window_slots;
    if (grouped) require(measured.group_copies == successors + 1, "actual copy count differs");
    const auto expected_before_readers = (schedule == Schedule::alternate_slots || schedule == Schedule::group_lookahead)
        ? successors : 0;
    require(measured.copies_before_current_readers == expected_before_readers, "actual ahead issue count differs");
    if (pieces > 1) {
        require(issued.fused_gu == count && issued.fused_down == count,
                "split case needs one wide fused piece and one short fallback per expert");
        const auto expected_late_copies = schedule == Schedule::final_piece ? count - 1 : 0;
        require(measured.final_piece_copies == expected_late_copies, "actual split copy placement differs");
    }
    read_accumulator(host.as<float>());
    require(std::memcmp(host.data(), golden.data(), rows * width * sizeof(float)) == 0 &&
            std::all_of(golden.begin(), golden.end(), [](float v) { return std::isfinite(v); }),
            "paired output differs or is nonfinite");
    runtime->wait(queue.memcpy(host.data(), status.data(), sizeof(std::uint32_t)));
    require(*host.as<std::uint32_t>() == 0, "route status differs");
    const auto guards = [&](const auto& b) {
        runtime->wait(queue.memcpy(host.data(), b.allocation.data(), b.bytes()));
        const auto* bytes = host.as<std::uint8_t>();
        require(std::all_of(bytes, bytes + guard, [](std::uint8_t v) { return v == 0xa5; }) &&
                std::all_of(bytes + b.bytes() - guard, bytes + b.bytes(), [](std::uint8_t v) { return v == 0xa5; }),
                "device guard changed");
    };
    guards(bank); guards(x); guards(gu_weights); guards(down_weights); guards(gu); guards(hidden); guards(down);
    guards(primary); guards(tail); guards(job_weights); guards(source); guards(original); guards(status);
    for (std::size_t slot = 0; slot < used_slots; ++slot) {
        const std::size_t expert = slot + (count - 1 - slot) / used_slots * used_slots;
        runtime->wait(queue.memcpy(host.data(), bank.data() + slot * payload, payload));
        require(std::memcmp(host.data(), weights.expert(expert), payload) == 0, "final packed slot differs");
    }
    if (paired_backing && used_slots == 1) {
        runtime->wait(queue.memcpy(host.data(), bank.data() + payload, payload));
        const auto* unused = host.as<std::uint8_t>();
        require(std::all_of(unused, unused + payload, [](std::uint8_t v) { return v == 0xa5; }),
                "one-slot arm changed the second slot");
    }
    if (observe_ready) {
        using namespace sycl::info::event_profiling;
        std::uint64_t ready_ns = 0, copy_ns = 0;
        for (std::size_t e = window_slots; e < count; e += window_slots) {
            ready_ns += ready_interval_ns((*ready_markers)[e]);
            if (ahead) {
                const auto start = uploads[e].get_profiling_info<command_start>();
                const auto end = uploads[e].get_profiling_info<command_end>();
                require(start > 0 && end > start, "invalid service interval on the copy queue");
                copy_ns += end - start;
            }
        }
        std::cerr << "rolling MoE ready: windows=" << successors << " marker_only_ns=" << empty_gate_ns
                  << " gate_ns=" << ready_ns << " copy_service_ns=";
        if (ahead) std::cerr << copy_ns;
        else std::cerr << "unobserved";
        std::cerr << '\n';
    }
    const auto group = copy ? copy->config().ordinal : 0;
    const auto retire_begin = Clock::now();
    copy.reset(); // Both checked drains completed and the slot has been verified.
    const double retire_s = std::chrono::duration<double>(Clock::now() - retire_begin).count();
    std::cout.precision(17);
    std::cout << "rolling MoE PASS rows=" << rows << " lookahead=" << ahead << " uploads=" << issued.uploads
              << " bytes=" << payload * issued.uploads << " fused_gu=" << issued.fused_gu
              << " fused_down=" << issued.fused_down << " copy_group=" << group
              << " wall_s=" << wall << " setup_s=" << setup_s << " retire_s=" << retire_s;
    if (pieces > 1)
        std::cout << " pieces=" << pieces << " final_piece_copies=" << measured.final_piece_copies;
    std::cout << '\n';
    if (paired_backing)
        std::cerr << "rolling MoE slots: backing=" << backing_slots << " used=" << used_slots
                  << " before_current_readers=" << measured.copies_before_current_readers << '\n';
    if (grouped)
        std::cerr << "rolling MoE groups: backing=" << backing_slots << " copy_commands=" << measured.group_copies
                  << " before_current_readers=" << measured.copies_before_current_readers << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 5, "usage: prefill_rolling_moe stock|overlap|final-piece|stock-paired|one-slot|two-slot|"
                       "group-compute|group-serial|group-lookahead "
                       "211|6640|8403 GGUF_SHARD traced|clean");
    const std::string_view arm(argv[1]), rows(argv[2]);
    const bool paired_backing = arm == "stock-paired" || arm == "one-slot" || arm == "two-slot";
    const bool stock = arm == "stock" || arm == "stock-paired";
    const bool grouped = arm == "group-compute" || arm == "group-serial" || arm == "group-lookahead";
    require(stock || arm == "overlap" || arm == "final-piece" || paired_backing || grouped, "unexpected comparison arm");
    require(rows == "211" || rows == "6640" || rows == "8403", "unexpected fixture row count");
    require(arm != "final-piece" || rows == "8403", "final-piece issue requires split work");
    const std::string_view mode(argv[4]);
    require(mode == "traced" || mode == "clean", "unexpected measurement mode");
    auto policy = Schedule::after_dequant;
    if (stock) policy = Schedule::stock;
    else if (arm == "final-piece") policy = Schedule::final_piece;
    else if (arm == "two-slot") policy = Schedule::alternate_slots;
    else if (arm == "group-compute") policy = Schedule::group_compute;
    else if (arm == "group-serial") policy = Schedule::group_serial;
    else if (arm == "group-lookahead") policy = Schedule::group_lookahead;
    const std::size_t row_count = rows == "211" ? 211 : rows == "6640" ? 6640 : 8403;
    const bool trace = mode == "traced";
    run(policy, row_count, argv[3], trace ? (grouped ? 2 * group_slots + 3 : 8) : experts, paired_backing, trace);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "rolling MoE FAIL: " << e.what() << '\n';
    return 1;
}
