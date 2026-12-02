#pragma once

// Strata-owned transport based on the copy-only split MoE fixture.
#include "strata/prefill/expert_bank_upload.hpp"
#include "strata/sycl/native_copy_list.hpp"

#include <exception>
#include <mutex>
#include <optional>

namespace strata::prefill::detail {

// The outer layer-major lease retains the slab, private bank and compute
// queue until both queues have drained, including ambiguous submission failures.
class PrefillRollingUpload {
public:
    explicit PrefillRollingUpload(sycl::queue& compute) : compute_(compute) {
        using namespace sycl_backend::native_copy;
        auto config = copy_config(compute, 1);
        config.flags |= ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
        const auto context = compute.get_context();
        const auto device = compute.get_device();
        check_ze(zeCommandListCreateImmediate(sycl::get_native<backend>(context),
            sycl::get_native<backend>(device), &config, &list_.handle), "create prefill rolling copy-only list");
        if (!list_.handle) throw std::runtime_error("prefill rolling copy-only list is missing");
        const sycl::backend_input_t<backend, sycl::queue> input{list_.handle, device,
            sycl::ext::oneapi::level_zero::ownership::keep,
            {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
        copy_.emplace(sycl::make_queue<backend>(input, context, [this](sycl::exception_list errors) {
            std::lock_guard lock(error_mutex_);
            if (!error_ && errors.size() != 0) error_ = *errors.begin();
        }));
        const auto actual = list_config(list_.handle, sycl::get_native<backend>(context),
            sycl::get_native<backend>(device), config.ordinal);
        if (copy_->get_context() != context || copy_->get_device() != device ||
            immediate_list(*copy_) != list_.handle ||
            !copy_->has_property<sycl::property::queue::enable_profiling>() ||
            !(actual.flags & ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY))
            throw std::runtime_error("prefill rolling copy-only queue identity differs");
    }

    PrefillRollingUpload(const PrefillRollingUpload&) = delete;
    PrefillRollingUpload& operator=(const PrefillRollingUpload&) = delete;

    bool pending() const noexcept { return ready_.has_value(); }

    void enqueue(ExpertBankSlots& slots, const PrivateExpertBank& bank, const uint8_t* slab,
                 uint64_t slab_bytes, uint64_t blob_bytes, int32_t next, void* stream,
                 uint64_t source_stride, int32_t retired_slot) {
        if (pending() || &sycl_backend::queue_for(stream) != &compute_ ||
            slots.full_fit() || slots.permanent_used() != slots.slots() - 1 ||
            retired_slot != slots.slots() - 1)
            throw std::logic_error("prefill rolling copy has no available rolling slot");
        ticket_ = stage_private_expert_bank_enqueue(slots, bank, slab, slab_bytes, blob_bytes, next,
            stream, source_stride, [&](void* destination, const void* source, size_t bytes, void*) {
                if (destination != bank.device_slot(retired_slot))
                    throw std::logic_error("prefill rolling copy would overwrite a permanent slot");
                const auto readers_done = compute_.ext_oneapi_submit_barrier();
                // Arm before submission. An exception can leave accepted work
                // behind even if the event or ticket was never returned.
                copy_may_be_pending_ = true;
                ready_.emplace(copy_->memcpy(destination, source, bytes, readers_done));
                return true;
            });
        if (!ticket_.upload || ticket_.permanent || !pending())
            throw std::logic_error("prefill rolling copy ticket differs");
    }

    ExpertBankSlots::Ticket consume(int32_t next) {
        if (!pending() || ticket_.expert != next)
            throw std::logic_error("prefill rolling copy has a different first reader");
        compute_.ext_oneapi_submit_barrier({*ready_});
        ready_.reset();
        return ticket_;
    }

    void wait() {
        if (!copy_may_be_pending_) return;
        copy_->wait_and_throw();
        std::lock_guard lock(error_mutex_);
        if (error_) std::rethrow_exception(error_);
        copy_may_be_pending_ = false;
    }

private:
    struct ListOwner {
        ze_command_list_handle_t handle{};
        ~ListOwner() noexcept {
            if (handle) sycl_backend::checked_cleanup([] {}, [&] {
                sycl_backend::native_copy::check_ze(zeCommandListDestroy(handle), "destroy prefill rolling list");
            }, "prefill rolling list retirement");
        }
    };

    sycl::queue& compute_;
    ListOwner list_; // Destroy the wrapped queue before its borrowed native list.
    std::mutex error_mutex_;
    std::exception_ptr error_;
    std::optional<sycl::queue> copy_;
    std::optional<sycl::event> ready_;
    ExpertBankSlots::Ticket ticket_;
    bool copy_may_be_pending_ = false;
};

} // namespace strata::prefill::detail
