#pragma once

// Main-authored fixture code from tests/sycl/prefill_rolling_slot.cpp at a4cb6d4d3.
#include "strata/sycl/native_copy_list.hpp"
#include "strata/sycl/runtime.hpp"

#include <exception>
#include <mutex>
#include <optional>

namespace strata::bench::rolling_copy {
namespace backend = strata::sycl_backend;
namespace native = backend::native_copy;

inline void require(bool ok, const char* message) {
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

inline void drain(backend::Runtime& runtime, CopyQueue& copy) {
    std::exception_ptr error;
    try { runtime.wait(); } catch (...) { error = std::current_exception(); }
    copy.wait();
    if (error) std::rethrow_exception(error);
}

} // namespace strata::bench::rolling_copy
