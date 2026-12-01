// Main-authored test using Strata's production Runtime under the repository LICENSE.
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/native_copy_list.hpp"
#include "strata/sycl/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace backend = strata::sycl_backend;
namespace native = backend::native_copy;
constexpr std::size_t guard_words = 32;
constexpr std::uint32_t guard = 0xa5a5a5a5;
constexpr std::uint32_t scratch_mask = 0x82dad53a;
constexpr std::size_t experts = 3;
constexpr std::size_t tail_words = 257;

enum class Schedule { serial, overlap, cancel };

Schedule schedule_for(std::string_view name) {
    if (name == "serial") return Schedule::serial;
    if (name == "overlap") return Schedule::overlap;
    if (name == "cancel") return Schedule::cancel;
    throw std::invalid_argument("expected serial, overlap or cancel");
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct CopyListOwner {
    ze_command_list_handle_t list{};
    ~CopyListOwner() noexcept {
        if (list) backend::checked_cleanup([] {}, [this] {
            native::check_ze(zeCommandListDestroy(list), "destroy copy list");
        }, "copy list retirement");
    }
};

class CopyQueue {
public:
    explicit CopyQueue(backend::Runtime& runtime) {
        auto config = native::copy_config(runtime.compute(), 1);
        config.flags |= ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
        const auto context = sycl::get_native<native::backend>(runtime.context());
        const auto device = sycl::get_native<native::backend>(runtime.device());
        native::check_ze(zeCommandListCreateImmediate(context, device, &config, &owner_.list),
                         "create copy-only list");
        require(owner_.list != nullptr, "missing copy-only list");
        const sycl::backend_input_t<native::backend, sycl::queue> input{
            owner_.list, runtime.device(), sycl::ext::oneapi::level_zero::ownership::keep,
            {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
        queue_.emplace(sycl::make_queue<native::backend>(input, runtime.context(), [this](sycl::exception_list errors) {
            std::lock_guard lock(mutex_);
            if (!error_ && errors.size() != 0) error_ = *errors.begin();
        }));
        require(queue_->get_context() == runtime.context() && queue_->get_device() == runtime.device() &&
                native::immediate_list(*queue_) == owner_.list &&
                queue_->has_property<sycl::property::queue::enable_profiling>(), "wrapped copy queue identity differs");
        actual_ = native::list_config(owner_.list, context, device, config.ordinal);
        require(actual_.flags & ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY, "wrapped list needs explicit copy-only selection");
    }

    CopyQueue(const CopyQueue&) = delete;
    CopyQueue& operator=(const CopyQueue&) = delete;

    sycl::event upload(void* destination, const void* source, std::size_t bytes, const sycl::event& ready) {
        return queue_->memcpy(destination, source, bytes, ready);
    }

    void wait() {
        queue_->wait_and_throw();
        std::lock_guard lock(mutex_);
        if (error_) std::rethrow_exception(error_);
    }

    const ze_command_queue_desc_t& config() const { return actual_; }

private:
    CopyListOwner owner_; // The borrowed SYCL queue is destroyed before the list.
    std::mutex mutex_;
    std::exception_ptr error_;
    ze_command_queue_desc_t actual_{};
    std::optional<sycl::queue> queue_;
};

void drain(backend::Runtime& runtime, CopyQueue& copy) {
    std::exception_ptr error;
    try { runtime.wait(); } catch (...) { error = std::current_exception(); }
    copy.wait();
    if (error) std::rethrow_exception(error);
}

void queue_metadata() {
    backend::Runtime runtime;
    const auto compute_config = native::copy_config(runtime.compute(), 0);
    const auto stock_list = native::immediate_list(runtime.transfer());
    std::uint32_t stock_ordinal{}, stock_index{};
    native::check_ze(zeCommandListGetOrdinal(stock_list, &stock_ordinal), "stock transfer group");
    native::check_ze(zeCommandListImmediateGetIndex(stock_list, &stock_index), "stock transfer index");
    const CopyQueue copy(runtime);
    const auto& actual = copy.config();
    std::cout << "rolling slot metadata PASS compute_group=" << compute_config.ordinal
              << " compute_index=" << compute_config.index << " stock_group=" << stock_ordinal
              << " stock_index=" << stock_index << " explicit_copy_group=" << actual.ordinal
              << " explicit_copy_index=" << actual.index << " application_enqueues=0\n";
}

std::uint32_t source_word(std::size_t expert, std::size_t word) {
    return (std::uint32_t(word) * 0x9e3779b9u) ^ (std::uint32_t(expert + 1) * 0x4cf5ad43u);
}

struct Interval {
    std::uint64_t begin, end;
};

Interval device_interval(const sycl::event& event) {
    using namespace sycl::info::event_profiling;
    require(event.get_backend() == native::backend, "unexpected clock backend");
    const Interval time{event.get_profiling_info<command_start>(), event.get_profiling_info<command_end>()};
    require(time.begin > 0 && time.end > time.begin, "invalid device action interval");
    return time;
}

std::uint64_t intersect(Interval a, Interval b) {
    const auto begin = std::max(a.begin, b.begin);
    const auto end = std::min(a.end, b.end);
    return end > begin ? end - begin : 0;
}

struct PipelineEvents {
    sycl::event upload, first_reader, last_reader, main_consumer, tail_consumer;
};

void report_profile(const std::array<PipelineEvents, experts>& events, Schedule schedule, std::uint64_t tick) {
    require(tick > 0 && tick <= 1000, "unexpected profiling timer resolution");
    const auto ordered = [tick](Interval a, Interval b) { return a.end <= b.begin || a.end - b.begin <= tick; };
    for (std::size_t expert = 0; expert + 1 < experts; ++expert) {
        const auto copied = device_interval(events[expert].upload);
        const auto first_read = device_interval(events[expert].first_reader);
        const auto last_read = device_interval(events[expert].last_reader);
        const auto main = device_interval(events[expert].main_consumer);
        const auto tail = device_interval(events[expert].tail_consumer);
        const auto next_copy = device_interval(events[expert + 1].upload);
        const auto next_reader = device_interval(events[expert + 1].first_reader);
        require(ordered(copied, first_read) && ordered(first_read, last_read) &&
                ordered(last_read, next_copy) && ordered(last_read, main) && ordered(main, tail) &&
                ordered(next_copy, next_reader), "device intervals violate pipeline dependencies");
        if (schedule == Schedule::serial) require(ordered(next_copy, main), "serialized copy crossed the compute gate");
        const Interval tail_only{std::max(main.end, tail.begin), tail.end};
        require(tail_only.end > tail_only.begin, "tail interval has no independent extent");
        const auto overlap = intersect(next_copy, main) + intersect(next_copy, tail_only);
        std::cout << "rolling slot interval expert=" << expert << " tick_ns=" << tick
                  << " copy_ns=" << next_copy.end - next_copy.begin
                  << " consumer_ns=" << main.end - main.begin + tail_only.end - tail_only.begin
                  << " overlap_ns=" << overlap << '\n';
    }
}

std::size_t run(Schedule schedule, std::size_t words, bool profile) {
    const auto runtime = std::make_shared<backend::Runtime>();
    auto& compute = runtime->compute();
    CopyQueue copy(*runtime);
    constexpr auto storage = backend::MemoryKind::Device;
    const auto payload_bytes = words * sizeof(std::uint32_t);
    const auto guarded_bytes = payload_bytes + 2 * guard_words * sizeof(std::uint32_t);
    const auto output_words = experts * (words + tail_words) + 2 * guard_words;
    const auto output_bytes = output_words * sizeof(std::uint32_t);

    std::array<std::vector<std::uint32_t>, experts> sources;
    for (std::size_t expert = 0; expert < experts; ++expert) {
        auto& source = sources[expert];
        source.resize(words);
        for (std::size_t i = 0; i < words; ++i) source[i] = source_word(expert, i);
        require(sycl::get_pointer_type(source.data(), runtime->context()) == sycl::usm::alloc::unknown,
                "expected an ordinary host source outside USM");
    }

    backend::Allocation bank(runtime, guarded_bytes, storage);
    backend::Allocation dequant(runtime, guarded_bytes, storage);
    backend::Allocation output(runtime, output_bytes, storage);
    std::vector<std::uint32_t> bank_host(words + 2 * guard_words);
    std::vector<std::uint32_t> dequant_host(bank_host.size());
    std::vector<std::uint32_t> output_host(output_words);
    std::array<PipelineEvents, experts> events;
    sycl::event bank_initialized;
    // On unwind, drain before releasing DMA endpoints and dependency events.
    struct QueueLease {
        backend::Runtime& runtime;
        CopyQueue& copy;
        ~QueueLease() noexcept {
            backend::checked_cleanup([this] { drain(runtime, copy); }, [] {}, "rolling-slot fixture retirement");
        }
    } lease{*runtime, copy};

    auto* packed = bank.as<std::uint32_t>() + guard_words;
    auto* scratch = dequant.as<std::uint32_t>() + guard_words;
    auto* result = output.as<std::uint32_t>() + guard_words;
    compute.memset(bank.data(), 0xa5, guarded_bytes);
    compute.memset(dequant.data(), 0xa5, guarded_bytes);
    compute.memset(output.data(), 0xa5, output_bytes);
    bank_initialized = compute.ext_oneapi_submit_barrier();
    events[0].upload = copy.upload(packed, sources.front().data(), payload_bytes, bank_initialized);
    compute.ext_oneapi_submit_barrier({events[0].upload});

    const auto half = words / 2;
    std::size_t completed = 0;
    for (std::size_t expert = 0; expert < experts; ++expert) {
        auto& current = events[expert];
        current.first_reader = compute.parallel_for(sycl::range<1>(half), [=](sycl::id<1> row) {
            scratch[row[0]] = packed[row[0]] ^ scratch_mask;
        });
        current.last_reader = compute.parallel_for(sycl::range<1>(half), [=](sycl::id<1> row) {
            const auto i = half + row[0];
            scratch[i] = packed[i] ^ scratch_mask;
        });

        const bool has_next = expert + 1 < experts;
        if (has_next) {
            events[expert + 1].upload = copy.upload(packed, sources[expert + 1].data(), payload_bytes, current.last_reader);
            if (schedule == Schedule::cancel) break;
            if (schedule == Schedule::serial) compute.ext_oneapi_submit_barrier({events[expert + 1].upload});
        }

        // More use of this expert's scratch is valid once the packed slot is free.
        auto* full = result + expert * (words + tail_words);
        auto* tail = full + words;
        current.main_consumer = compute.parallel_for(sycl::range<1>(words), [=](sycl::id<1> row) {
            full[row[0]] = scratch[row[0]] ^ scratch_mask;
        });
        current.tail_consumer = compute.parallel_for(sycl::range<1>(tail_words), [=](sycl::id<1> row) {
            tail[row[0]] = scratch[words - tail_words + row[0]] + 1u;
        });
        if (has_next && schedule == Schedule::overlap) compute.ext_oneapi_submit_barrier({events[expert + 1].upload});
        ++completed;
    }

    drain(*runtime, copy);
    compute.memcpy(bank_host.data(), bank.data(), guarded_bytes);
    compute.memcpy(dequant_host.data(), dequant.data(), guarded_bytes);
    compute.memcpy(output_host.data(), output.data(), output_bytes);
    runtime->wait();

    const bool cancelled = schedule == Schedule::cancel;
    const auto last_upload = cancelled ? std::size_t{1} : experts - 1;
    const auto last_read = cancelled ? std::size_t{0} : experts - 1;
    for (std::size_t i = 0; i < words; ++i) {
        require(bank_host[guard_words + i] == source_word(last_upload, i), "packed copy differs");
        require(dequant_host[guard_words + i] == (source_word(last_read, i) ^ scratch_mask),
                "packed overwrite escaped the last reader");
    }
    for (std::size_t i = 0; i < guard_words; ++i) {
        require(bank_host[i] == guard && bank_host[bank_host.size() - i - 1] == guard, "bank guard differs");
        require(dequant_host[i] == guard && dequant_host[dequant_host.size() - i - 1] == guard,
                "dequantized scratch guard differs");
        require(output_host[i] == guard && output_host[output_words - i - 1] == guard, "output guard differs");
    }
    for (std::size_t expert = 0; expert < experts; ++expert) {
        const auto* full = output_host.data() + guard_words + expert * (words + tail_words);
        const auto* tail = full + words;
        for (std::size_t i = 0; i < words; ++i) {
            require(sources[expert][i] == source_word(expert, i), "read-only host source changed");
            require(full[i] == (expert < completed ? source_word(expert, i) : guard), "stale dequant reader or unexpected output");
        }
        for (std::size_t i = 0; i < tail_words; ++i) {
            const auto expected = expert < completed ? (source_word(expert, words - tail_words + i) ^ scratch_mask) + 1u : guard;
            require(tail[i] == expected, "repeated tail reader differs");
        }
    }
    require(completed == (cancelled ? 0 : experts), "unexpected completed expert count");
    if (profile) report_profile(events, schedule, runtime->device().get_info<sycl::info::device::profiling_timer_resolution>());
    return completed;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "metadata") {
        queue_metadata();
        return 0;
    }
    require(argc == 3 || argc == 4, "usage: prefill_rolling_slot metadata or serial|overlap|cancel small|large [profile]");
    const auto schedule = schedule_for(argv[1]);
    const std::string_view shape(argv[2]);
    require(shape == "small" || shape == "large", "expected small or large expert payload");
    const std::size_t bytes = shape == "small" ? 1510400 : 2662400;
    const bool profile = argc == 4;
    require(!profile || (std::string_view(argv[3]) == "profile" && schedule != Schedule::cancel), "invalid profile case");
    const auto completed = run(schedule, bytes / sizeof(std::uint32_t), profile);
    std::cout << "rolling slot safety PASS schedule=" << argv[1] << " bytes=" << bytes
              << " copies=" << (schedule == Schedule::cancel ? 2 : experts)
              << " completed=" << completed << " copy_group=1 copy_index=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "rolling slot safety FAIL: " << e.what() << '\n';
    return 1;
}
